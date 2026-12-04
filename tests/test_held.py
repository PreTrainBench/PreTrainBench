"""Held machines: the run's machines are kept for its whole time and every job runs on them.
The gateway side with a fake backend and hand-written machine reports, and the machine side
(multinode._Node) against a small local stand-in for the gateway."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from pretrainbench.gateway.api import create_app
from pretrainbench.gateway.backend import FakeBackend
from pretrainbench.gateway.models import ExecRequest, NodeReport
from pretrainbench.gateway.service import HOLD_RELEASE_GRACE_S, Gateway
from pretrainbench.gateway.store import MemoryStore

TOKEN = "agent-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ADMIN = {"X-Admin-Token": "admin"}
RUN = {"run_id": "r1", "token_sha256": hashlib.sha256(TOKEN.encode()).hexdigest(), "gpu_type": "H100!",
       "budget_gpu_hours": 380, "max_gpus": 16, "wallclock_hours": 23.75, "volume_name": "workspace-r1",
       "gpu_hour_budget": False, "held_nodes": 2, "held_gpus_per_node": 8}


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


class Held:
    """A gateway with an open held run, and the two machines' reports written by hand."""

    def __init__(self, client, gateway, backend, clock) -> None:
        self.client, self.gateway, self.backend, self.clock = client, gateway, backend, clock
        self.attempt = {0: "a0", 1: "a1"}

    def report(self, node: int, token: str | None = None, **body) -> dict:
        r = self.client.post("/v1/node/r1", headers={"X-Node-Token": token or self.backend.holds["hold-1"].token},
                             json={"node": node, "attempt": self.attempt[node], "ips": ["10.0.0.1", "10.0.0.2"]} | body)
        assert r.status_code == 200, r.text
        return r.json()

    def submit(self, **kw):
        return self.client.post("/v1/jobs", headers=AUTH,
                                json={"gpus": 1, "timeout_s": 3600, "command": ["python", "train.py"]} | kw)

    def job(self, job_id: int) -> dict:
        return self.client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()

    def record(self, job_id: int) -> dict:
        return self.gateway.store.runs["r1"]["jobs"][str(job_id)]

    def start(self, job_id: int, node: int, **workspace) -> dict:
        """The machine starts the job's command; /workspace was refreshed unless said otherwise."""
        return self.report(node, started={str(job_id): {"refreshed": True, "as_of": self.clock.t} | workspace})

    def events(self, kind: str) -> list[dict]:
        return [e for e in self.gateway.store._events["r1"].values() if e["kind"] == kind]


@pytest.fixture
def held():
    clock, backend, store = Clock(), FakeBackend(), MemoryStore()
    gateway = Gateway(store, backend, clock)
    with TestClient(create_app(gateway, admin_token="admin", housekeeping_interval_s=None)) as client:
        assert client.post("/admin/runs", headers=ADMIN, json=RUN).status_code == 200
        client.post("/v1/start", headers=AUTH)
        yield Held(client, gateway, backend, clock)


def test_machines_are_asked_for_when_the_run_opens_and_report_with_their_token(held):
    spec = held.backend.holds["hold-1"]
    assert (spec.app_name, spec.nodes, spec.report_url) == ("jobs-r1", 2, "http://gateway.test/v1/node/r1")
    run = held.gateway.store.runs["r1"]
    assert run["hold_id"] == "hold-1" and run["nodes"] == {}
    assert spec.token not in json.dumps(run)  # only its hash is kept
    held.report(0)
    held.report(1)
    assert sorted(held.gateway.store.runs["r1"]["nodes"]) == ["0", "1"]
    r = held.client.post("/v1/node/r1", headers={"X-Node-Token": "wrong"}, json={"node": 0, "attempt": "a0"})
    assert r.status_code == 403
    r = held.client.post("/v1/node/r1", headers={"X-Node-Token": spec.token}, json={"node": 2, "attempt": "a0"})
    assert r.status_code == 400


def test_job_runs_on_gpus_of_its_own_and_no_machine_is_created(held):
    assert held.submit().json()["job"]["status"] == "PENDING"
    assert held.backend.sandboxes == {}  # nothing per job
    orders = held.report(0)
    (job,) = orders["jobs"]
    assert job["job_id"] == 1001 and job["gpus"] == [0] and job["nodes"] == [0]
    assert job["command"][:2] == ["bash", "-c"] and job["command"][2].endswith("exec python train.py")
    assert held.report(1)["jobs"] == []
    assert held.job(1001)["status"] == "PENDING"  # until its machine says it started the command
    held.start(1001, 0)
    assert held.job(1001)["status"] == "RUNNING" and "note" not in held.job(1001)
    held.clock.t += 600
    assert held.report(0, exited={"1001": 0})["jobs"] == []  # no longer listed: the machine forgets it
    job = held.job(1001)
    assert job["status"] == "COMPLETED" and job["returncode"] == 0 and job["elapsed_s"] == 600


def test_an_idle_machine_comes_first_and_a_job_beside_another_is_told_what_it_cannot_see(held):
    for _ in range(3):
        assert held.submit().status_code == 200
    placed = [held.record(j)["placement"] for j in (1001, 1002, 1003)]
    assert placed == [{"0": [0]}, {"1": [0]}, {"0": [1]}]  # the third has no idle machine left
    held.start(1001, 0)
    held.start(1002, 1)
    refreshed_at = held.clock.t - 3600
    held.start(1003, 0, refreshed=False, as_of=refreshed_at, jobs=[1001])
    note = held.job(1003)["note"]
    assert "job 1001 is already running on this job's machine, so this job sees" in note
    assert time.strftime("%H:%M:%S UTC", time.gmtime(refreshed_at)) in note
    assert "note" not in held.job(1001) and "note" not in held.job(1002)
    # A refresh that failed for another reason is passed on as the machine gave it.
    held.submit()
    held.start(1004, 0, refreshed=False, as_of=refreshed_at, reason="there are open files preventing the operation")
    assert "(there are open files preventing the operation)" in held.job(1004)["note"]


def test_a_job_that_does_not_fit_on_one_machine_is_refused_with_what_is_free(held):
    held.submit(gpus=5)
    held.submit(gpus=5)
    r = held.submit(gpus=4)
    assert r.status_code == 409
    assert r.json()["error"] == "requested 4 GPUs on one machine, but machine 0 has 3 free and machine 1 has 3 free"
    assert held.submit(gpus=3).status_code == 200
    for job_id in (1001, 1002, 1003):
        held.client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH)
    held.submit(gpus=7)
    r = held.submit(gpus=2, nodes=2)
    assert r.json()["error"] == "requested 2 GPUs on each of 2 machines, but machine 0 has 1 free and machine 1 has 8 free"
    assert held.submit(gpus=1, nodes=3).json()["error"] == "at most 2 machines per job"
    assert "default image" in held.submit(image={"base": "ubuntu:24.04"}).json()["error"]
    assert held.submit(gpus=2, nodes=2, command=None).json()["error"] == "multi-node jobs need a command"


def test_packages_are_installed_before_the_command(held):
    held.submit(image={"pip": ["wandb"], "apt": ["htop"]})
    script = held.report(0)["jobs"][0]["command"][2]
    assert "apt-get install -y -qq htop && uv pip install --python /opt/venv/bin/python wandb && exec python" in script


def test_job_on_both_machines_takes_any_gpus_per_machine(held):
    assert held.submit(gpus=4, nodes=2).json()["job"]["gpus"] == 8
    assert held.record(1001)["placement"] == {"0": [0, 1, 2, 3], "1": [0, 1, 2, 3]}
    for node in (0, 1):
        assert held.report(node)["jobs"][0]["nodes"] == [0, 1]
    held.start(1001, 0)
    assert held.job(1001)["status"] == "PENDING"  # running once both have started it
    held.start(1001, 1)
    assert held.job(1001)["status"] == "RUNNING"
    assert held.submit(gpus=4).status_code == 200  # the other half of a machine is still free
    held.report(0, exited={"1001": 0})
    assert held.job(1001)["status"] == "RUNNING"
    held.report(1, exited={"1001": 0})
    assert held.job(1001)["status"] == "COMPLETED"


def test_job_that_fails_on_one_machine_is_stopped_on_the_other(held):
    held.submit(gpus=8, nodes=2)
    held.start(1001, 0)
    held.start(1001, 1)
    held.report(1, exited={"1001": 3})
    job = held.job(1001)
    assert job["status"] == "FAILED" and job["returncode"] == 3
    assert held.report(0)["jobs"] == []  # machine 0 stops its part
    assert held.submit(gpus=8, nodes=2).status_code == 200  # its GPUs are free again


def test_cancel_before_and_after_the_machine_started_it(held):
    held.submit()
    held.client.post("/v1/jobs/1001/cancel", headers=AUTH)
    assert held.job(1001)["status"] == "CANCELLED"  # no machine had it: settled at once
    assert held.report(0)["jobs"] == []
    held.submit()
    held.start(1002, 0)
    held.client.post("/v1/jobs/1002/cancel", headers=AUTH)
    assert held.job(1002)["status"] == "RUNNING"  # until its machine says it has stopped
    assert held.report(0)["jobs"] == []
    held.report(0, exited={"1002": 143})
    assert held.job(1002)["status"] == "CANCELLED"


def test_time_limit_and_deadline(held):
    held.submit(timeout_s=600)
    held.start(1001, 0)
    held.clock.t += 600
    held.report(0, exited={"1001": 124})  # the machine stops it at its limit
    assert held.job(1001)["status"] == "TIMEOUT"
    held.submit(timeout_s=10 ** 6)
    held.start(1002, 0)
    held.clock.t += 24 * 3600
    assert held.client.post("/admin/housekeeping", headers=ADMIN).status_code == 200
    assert held.report(0)["jobs"] == []
    held.report(0, exited={"1002": 143})
    assert held.job(1002)["status"] == "DEADLINE"


def test_machines_replaced_by_modal_fail_the_jobs_they_were_running(held):
    held.submit(name="running")
    held.start(1001, 0)
    held.submit(gpus=8, name="waiting")  # on machine 1, which has not started it
    held.attempt = {0: "b0", 1: "b1"}  # both machines come back under new ids
    orders = held.report(0)
    job = held.job(1001)
    assert job["status"] == "FAILED" and job["returncode"] is None
    assert "machines_restarted" in held.record(1001)["flags"]
    assert orders["jobs"] == [] and len(held.events("node_restarted")) == 1
    assert [j["job_id"] for j in held.report(1)["jobs"]] == [1002]  # never started: it starts now
    held.start(1002, 1)
    assert held.job(1002)["status"] == "RUNNING"


def test_reports_survive_being_sent_twice_or_out_of_order(held):
    held.submit()
    held.start(1001, 0)
    held.start(1001, 0, refreshed=False, jobs=[7])  # a repeat does not rewrite what was recorded
    assert "note" not in held.job(1001)
    held.report(0, exited={"1001": 0, "999": 1})  # an exit for a job that is not there is ignored
    held.report(0, exited={"1001": 5})
    assert held.job(1001)["returncode"] == 0
    held.submit()
    held.report(1, exited={"1002": 0})  # an exit for a job this machine does not have, or never started
    held.report(0, exited={"1002": 0})
    assert held.job(1002)["status"] == "PENDING"


def test_machines_are_released_when_the_agent_has_finished(held):
    held.submit()
    held.start(1001, 0)
    assert held.client.post("/admin/runs/r1/finish", headers=ADMIN).status_code == 200
    held.client.post("/admin/housekeeping", headers=ADMIN)
    assert held.backend.released == []  # its job is still stopping
    held.report(0, exited={"1001": 143})
    held.client.post("/admin/housekeeping", headers=ADMIN)
    assert held.backend.released == ["hold-1"] and held.job(1001)["status"] == "CANCELLED"
    held.client.post("/admin/housekeeping", headers=ADMIN)
    held.client.post("/admin/runs/r1/close", headers=ADMIN)
    assert held.backend.released == ["hold-1"]  # once


def test_machines_are_released_after_a_grace_if_a_job_never_stops(held):
    held.submit()
    held.start(1001, 0)
    held.client.post("/admin/runs/r1/finish", headers=ADMIN)
    held.clock.t += HOLD_RELEASE_GRACE_S + 1
    held.client.post("/admin/housekeeping", headers=ADMIN)
    assert held.backend.released == ["hold-1"]


def test_close_releases_the_machines_and_settles_what_is_left(held):
    held.submit()
    held.start(1001, 0)
    report = held.client.post("/admin/runs/r1/close", headers=ADMIN).json()
    assert held.backend.released == ["hold-1"]
    assert report["jobs"][0]["status"] == "CANCELLED" and report["run"]["hold_released_at"] is not None


def test_machine_metrics_mark_each_gpu_with_its_job(held):
    held.submit(gpus=2)
    held.start(1001, 0)
    smi = "".join(f"{i}, 90, 40, 70000, 81559, 60, 300.0, NVIDIA H100 80GB HBM3, 570.86, 1980\n" for i in range(4))
    held.report(0, metrics={"node": 0, "nvidia_smi": smi, "loadavg": "0.0 0.0 0.0", "meminfo": "MemTotal: 100 kB\n"})
    rows = held.client.get("/admin/runs/r1/gpu_metrics", headers=ADMIN).json()["samples"]
    assert [(r["gpu"], r["job_id"], r["node"]) for r in rows] == [(0, 1001, 0), (1, 1001, 0), (2, 0, 0), (3, 0, 0)]


def test_exec_is_relayed_through_the_machine():
    async def scenario() -> list[dict]:
        clock, backend = Clock(), FakeBackend()
        gateway = Gateway(MemoryStore(), backend, clock)
        from pretrainbench.gateway.models import JobCreate, RunOpen

        await gateway.open_run(RunOpen(**RUN))
        token = backend.holds["hold-1"].token

        async def report(**body) -> dict:
            return await gateway.node_report("r1", token, NodeReport(node=0, attempt="a0", **body))

        await gateway.submit("r1", JobCreate(gpus=2, timeout_s=3600))  # an idle job, as `gpu start` makes
        await report(started={"1001": {"refreshed": True, "as_of": clock.t}})
        stream = await gateway.exec("r1", "1001", ExecRequest(command="nvidia-smi"))
        out: list[dict] = []
        reader = asyncio.create_task(_collect(stream, out))
        await asyncio.sleep(0)
        orders = await report()
        (spec,) = orders["execs"]
        assert spec["command"] == "nvidia-smi" and spec["gpus"] == [0, 1] and spec["job_id"] == 1001
        assert (await report(exec_ids=[spec["id"]]))["execs"] == []  # the machine has it: not sent again
        await report(exec_ids=[spec["id"]], exec=[{"id": spec["id"], "stream": "stdout", "data": "GPU 0\n"}])
        await report(exec=[{"id": spec["id"], "returncode": 0}, {"id": "unknown", "returncode": 1}])
        await reader
        assert (await report())["exec_ids"] == []
        return out

    assert asyncio.run(scenario()) == [{"stream": "stdout", "data": "GPU 0\n"}, {"returncode": 0}]


async def _collect(stream, out: list[dict]) -> None:
    async for item in stream:
        out.append(item)


def test_runs_without_held_machines_are_unchanged():
    clock, backend = Clock(), FakeBackend()
    gateway = Gateway(MemoryStore(), backend, clock)
    with TestClient(create_app(gateway, admin_token="admin", housekeeping_interval_s=None)) as client:
        client.post("/admin/runs", headers=ADMIN, json=RUN | {"held_nodes": 0, "held_gpus_per_node": 0})
        r = client.post("/v1/jobs", headers=AUTH, json={"gpus": 1, "timeout_s": 3600, "command": ["true"]})
        assert r.status_code == 200 and backend.holds == {}
        assert client.get("/v1/jobs/1001", headers=AUTH).json()["status"] == "RUNNING" and len(backend.sandboxes) == 1
        assert gateway.store.runs["r1"]["jobs"]["1001"]["placement"] == {}
        assert client.post("/v1/node/r1", headers={"X-Node-Token": ""}, json={"node": 0, "attempt": "a"}).status_code == 403


# ------------------------------------------------------------------ the machine's side


class FakeGateway:
    """Answers a machine's reports with the orders set on it, and keeps what was reported."""

    def __init__(self) -> None:
        import http.server

        self.orders = {"jobs": [], "execs": [], "exec_ids": []}
        self.reports: list[dict] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                outer.reports.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                assert self.headers["X-Node-Token"] == "tok"
                body = json.dumps(outer.orders).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/node/r1"


@pytest.fixture
def machine(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_APP", "jobs-test")
    monkeypatch.setenv("JOBS_IMAGE_ID", "im-test")
    from pretrainbench.gateway import multinode

    monkeypatch.setattr(multinode, "WORKSPACE", str(tmp_path))
    gateway = FakeGateway()
    reloads: list[float] = []
    node = multinode._Node(gateway.url, "tok", 0, ["10.0.0.1", "10.0.0.2"], reload=lambda: reloads.append(time.time()))
    node.KILL_GRACE_S = 0.5
    yield node, gateway, reloads, tmp_path
    for entry in node.procs.values():
        if entry["proc"] is not None:
            multinode._signal_group(entry["proc"], 9)
    gateway.server.shutdown()


def _job(tmp_path, job_id: int, command: list[str] | None, **kw) -> dict:
    return {"job_id": job_id, "gpus": [2, 3], "timeout_s": 60, "command": command, "env": {"MY": "x"},
            "workdir": str(tmp_path), "log_path": str(tmp_path / f"job-{job_id}.log"), "nodes": [0]} | kw


def _until(node, done, seconds: float = 10) -> None:
    end = time.time() + seconds
    while not done() and time.time() < end:
        node.step()
        time.sleep(0.05)
    assert done()


def test_machine_runs_its_job_on_its_gpus_and_reports_the_exit(machine):
    node, gateway, reloads, tmp_path = machine
    gateway.orders["jobs"] = [_job(tmp_path, 1001, ["bash", "-c", 'echo "gpus=$CUDA_VISIBLE_DEVICES my=$MY id=$JOB_ID"; exit 7'])]
    _until(node, lambda: node.exited.get(1001) == 7)
    assert "gpus=2,3 my=x id=1001" in (tmp_path / "job-1001.log").read_text()
    assert len(reloads) == 1 and node.started[1001]["refreshed"]  # nothing else was running
    node.step()
    assert gateway.reports[-1]["exited"] == {"1001": 7} and gateway.reports[-1]["started"]["1001"]["refreshed"]
    gateway.orders["jobs"] = []  # the gateway has the exit code
    node.step()
    assert node.exited == {} and node.started == {}
    node.step()
    assert node.procs == {}  # and it is not started again


def test_machine_refreshes_only_while_nothing_runs_on_it(machine):
    node, gateway, reloads, tmp_path = machine
    gateway.orders["jobs"] = [_job(tmp_path, 1001, ["sleep", "30"])]
    node.step()
    first = node.refreshed_at
    gateway.orders["jobs"].append(_job(tmp_path, 1002, ["true"], gpus=[4]))
    node.step()
    assert len(reloads) == 1  # not refreshed for the second job
    assert node.started[1002] == {"refreshed": False, "as_of": first, "reason": "", "jobs": [1001]}
    gateway.orders["jobs"] = []  # both stopped or done
    _until(node, lambda: not node.procs)
    gateway.orders["jobs"] = [_job(tmp_path, 1003, ["sleep", "30"]), _job(tmp_path, 1004, ["sleep", "30"], gpus=[6])]
    node.step()
    assert len(reloads) == 2 and node.refreshed_at > first
    assert node.started[1003]["refreshed"] and node.started[1004]["refreshed"]  # started together: one refresh for both


def test_machine_says_why_when_the_refresh_fails(machine):
    node, gateway, _, tmp_path = machine

    def busy():
        raise RuntimeError("there are open files preventing the operation: path x is open")

    node.reload = busy
    gateway.orders["jobs"] = [_job(tmp_path, 1001, ["true"])]
    node.step()
    w = node.started[1001]
    assert not w["refreshed"] and w["reason"].startswith("there are open files") and w["jobs"] == []


def test_machine_stops_a_job_at_its_time_limit_and_one_no_longer_listed(machine):
    node, gateway, _, tmp_path = machine
    gateway.orders["jobs"] = [_job(tmp_path, 1001, ["sleep", "30"], timeout_s=0.3),
                              _job(tmp_path, 1002, ["bash", "-c", "trap '' TERM; sleep 30"], gpus=[5])]
    _until(node, lambda: node.exited.get(1001) == 124)
    gateway.orders["jobs"] = []
    _until(node, lambda: 1002 not in node.procs)  # ignores TERM: killed after the grace


def test_machine_kills_what_a_job_left_running(machine):
    node, gateway, _, tmp_path = machine
    pidfile = tmp_path / "pid"
    script = f"setsid sleep 60 </dev/null >/dev/null 2>&1 & echo $! > {pidfile}; exit 0"
    gateway.orders["jobs"] = [_job(tmp_path, 1001, ["bash", "-c", script])]
    _until(node, lambda: 1001 in node.exited)
    pid = int(pidfile.read_text())
    if sys.platform.startswith("linux"):  # finds them by /proc/<pid>/environ
        time.sleep(0.2)
        with pytest.raises(ProcessLookupError):
            import os

            os.kill(pid, 0)


def test_machine_idle_job_and_exec(machine):
    node, gateway, reloads, tmp_path = machine
    gateway.orders["jobs"] = [_job(tmp_path, 1001, None)]
    node.step()
    assert node.procs[1001]["proc"] is None and 1001 in node.started and node.busy() == []
    gateway.orders |= {"exec_ids": ["e1"], "execs": [{"id": "e1", "job_id": 1001, "gpus": [2, 3], "timeout_s": 30,
                       "workdir": str(tmp_path), "command": "echo out-$CUDA_VISIBLE_DEVICES; echo err >&2; exit 4"}]}
    node.step()
    gateway.orders["execs"] = []
    _until(node, lambda: any(i.get("returncode") == 4 for r in gateway.reports for i in r["exec"]))
    sent = [i for r in gateway.reports for i in r["exec"]]
    assert {"id": "e1", "stream": "stdout", "data": "out-2,3\n"} in sent and {"id": "e1", "stream": "stderr", "data": "err\n"} in sent
    assert len(reloads) == 2  # before the idle job and before the exec: nothing was running
    gateway.orders = {"jobs": [], "execs": [], "exec_ids": []}
    node.step()
    node.step()
    assert gateway.reports[-1]["exited"] == {"1001": 137}  # an idle job ends when it is stopped


def test_machine_part_of_a_job_on_two_machines(machine):
    node, gateway, _, tmp_path = machine
    node.rank = 1
    cmd = ["bash", "-c", 'echo "$NNODES $NODE_RANK $MASTER_ADDR $NODE_IPS $GPUS_PER_NODE $MASTER_PORT"']
    gateway.orders["jobs"] = [_job(tmp_path, 1001, cmd, nodes=[0, 1])]
    _until(node, lambda: 1001 in node.exited)
    assert (tmp_path / "job-1001.log.node1").read_text().strip() == "2 1 10.0.0.1 10.0.0.1,10.0.0.2 2 29501"


def test_machine_keeps_going_when_the_gateway_cannot_be_reached(machine):
    node, gateway, _, tmp_path = machine
    gateway.orders["jobs"] = [_job(tmp_path, 1001, ["sleep", "30"])]
    node.step()
    good, node.url = node.url, "http://127.0.0.1:9/nothing"
    node.outbox.append({"id": "e", "stream": "stdout", "data": "kept"})
    node.step()
    assert 1001 in node.procs and node.outbox == [{"id": "e", "stream": "stdout", "data": "kept"}]
    node.url = good
    node.step()
    assert gateway.reports[-1]["exec"] == [{"id": "e", "stream": "stdout", "data": "kept"}]


def test_held_functions_are_defined_only_for_a_held_run(monkeypatch):
    import importlib

    monkeypatch.setenv("JOBS_APP", "jobs-test")
    monkeypatch.setenv("JOBS_IMAGE_ID", "im-test")
    from pretrainbench.gateway import multinode

    assert not hasattr(multinode, "hold_n2") and multinode.volume is None
    for name, value in {"JOBS_HOLD_NODES": "2", "JOBS_VOLUME": "workspace-x", "JOBS_HOLD_GPU": "H100!:8",
                        "JOBS_HOLD_CPU": "32", "JOBS_HOLD_MEMORY_MB": "212992", "JOBS_MAX_NODES": "1"}.items():
        monkeypatch.setenv(name, value)
    try:
        held = importlib.reload(multinode)
        assert hasattr(held, "hold_n2") and not hasattr(held, "hold_n1") and held.volume is not None
    finally:
        for name in ("JOBS_HOLD_NODES", "JOBS_VOLUME", "JOBS_HOLD_GPU", "JOBS_HOLD_CPU", "JOBS_HOLD_MEMORY_MB",
                     "JOBS_MAX_NODES"):
            monkeypatch.delenv(name)
        importlib.reload(multinode)


# ------------------------------------------------------------------ the launcher


def test_main_prompt_holds_its_machines_and_says_how_jobs_share_them(tmp_path, monkeypatch):
    from pretrainbench import launch

    if not (launch.EVAL_DATA / "manifest.json").exists():
        pytest.skip("eval data not built")
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    assert launch.main(["--harness", "oracle", "--run-id", "t", "--dry-run"]) == 0
    task = tmp_path / "t" / "task"
    instruction = (task / "instruction.md").read_text()
    assert "or with `--nodes 2` on 2 machines with `--gpus` GPUs on each." in instruction
    assert "Every machine has 32 CPU cores, 208 GB of RAM and `/workspace` mounted." in instruction
    assert "* A job that starts on an idle machine sees everything written to `/workspace` before it started, but" in instruction and "[[" not in instruction
    assert "whole machines" not in instruction
    assert json.loads((tmp_path / "t" / "manifest.json").read_text())["settings"]["hold"] is True
    with pytest.raises(SystemExit, match="at most 2"):
        launch.main(["--harness", "oracle", "--max-gpus", "24", "--run-id", "big", "--dry-run"])


def test_launcher_settings_of_the_held_machines():
    import argparse

    from pretrainbench import launch

    env = launch.hold_env(argparse.Namespace(max_gpus=16, gpu_type="H100!"), "workspace-x")
    assert env == {"JOBS_HOLD_NODES": "2", "JOBS_VOLUME": "workspace-x", "JOBS_HOLD_GPU": "H100!:8",
                   "JOBS_HOLD_CPU": "32", "JOBS_HOLD_MEMORY_MB": str(208 * 1024)}
    env = launch.hold_env(argparse.Namespace(max_gpus=1, gpu_type="L4"), "workspace-x")
    assert (env["JOBS_HOLD_NODES"], env["JOBS_HOLD_GPU"], env["JOBS_HOLD_MEMORY_MB"]) == ("1", "L4:1", str(40 * 1024))
    assert launch.hold_env(argparse.Namespace(max_gpus=2, gpu_type="cpu"), "v")["JOBS_HOLD_GPU"] == ""


def test_launcher_waits_for_every_machine_and_gives_up(monkeypatch, capsys):
    from pretrainbench import launch

    answers = iter([{}, {"0": {}}, {"0": {}, "1": {}}])
    monkeypatch.setattr(launch, "admin_call", lambda method, path: {"run": {"nodes": next(answers)}})
    waited = launch.wait_for_machines("r1", 2, give_up_s=60, poll_s=0.01)
    assert waited["ready_at"] >= waited["requested_at"] and "all 2 machine(s) up" in capsys.readouterr().out
    monkeypatch.setattr(launch, "admin_call", lambda method, path: {"run": {"nodes": {"0": {}}}})
    with pytest.raises(SystemExit, match=r"not all up after .* \(1 of 2\); the run was not started"):
        launch.wait_for_machines("r1", 2, give_up_s=0.05, poll_s=0.01)


def test_gpu_tool_on_held_machines(monkeypatch, capsys):
    from cluster import gpu

    text = gpu.parser().format_help()
    assert "on N machines" in text and "Several jobs can share a machine," in text and "only if nothing else is running there" in text and "whole machines" not in text
    from pretrainbench.gateway.multinode import _Node

    # What a held machine does at a job's time limit or on cancel, with the wait it really uses.
    assert ("or when cancelled. At its time limit or when cancelled it gets a stop\nsignal (SIGTERM) and is "
            f"killed {_Node.KILL_GRACE_S:g} seconds later. JOB is a job id or name.") in text
    with pytest.raises(SystemExit):
        gpu.parser().parse_args(["run", "--image", "x", "--", "true"])
    assert "--image" in capsys.readouterr().err
