import asyncio
import hashlib
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pretrainbench.config import GPU_TYPES
from pretrainbench.gateway import accounting
from pretrainbench.gateway.api import create_app
from pretrainbench.gateway.backend import FakeBackend, entry_script
from pretrainbench.gateway.models import RunRecord
from pretrainbench.gateway.service import Gateway
from pretrainbench.gateway.store import MemoryStore

TOKEN = "agent-token"
ADMIN = {"X-Admin-Token": "admin"}
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def env():
    clock, backend, store = Clock(), FakeBackend(), MemoryStore()
    gateway = Gateway(store, backend, clock)
    with TestClient(create_app(gateway, admin_token="admin", housekeeping_interval_s=None)) as client:
        yield from _setup(client, gateway, backend, clock)


def _setup(client, gateway, backend, clock, **run):
    r = client.post("/admin/runs", headers=ADMIN, json={
        "run_id": "r1", "token_sha256": hashlib.sha256(TOKEN.encode()).hexdigest(),
        "gpu_type": "H100!", "budget_gpu_hours": 20, "max_gpus": 16, "wallclock_hours": 10,
        "volume_name": "workspace-r1",
    } | run)
    assert r.status_code == 200, r.text
    client.post("/v1/start", headers=AUTH)
    yield client, gateway, backend, clock


def sid_of(gateway, job_id):
    return gateway.store.runs["r1"]["jobs"][str(job_id)]["sandbox_id"]


def housekeeping(client):
    assert client.post("/admin/housekeeping", headers=ADMIN).status_code == 200


def submit(client, **kw):
    body = {"gpus": 1, "timeout_s": 3600, "command": ["python", "train.py"]} | kw
    return client.post("/v1/jobs", headers=AUTH, json=body)


def sandbox_of(client, job_id):
    return client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()


def test_rejects_request_larger_than_budget(env):
    client, *_ = env
    r = submit(client, gpus=8, timeout_s=4 * 3600)  # 32 GPU-h > 20
    assert r.status_code == 409
    msg = r.json()["error"]
    assert "32.00 GPU-hours" in msg and "20.00 GPU-hours are available" in msg
    assert "longest" not in msg


def test_reservations_count_against_budget_and_refund(env):
    client, gateway, backend, clock = env
    a = submit(client, gpus=8, timeout_s=2 * 3600).json()["job"]  # reserves 16
    assert a["status"] in ("PENDING", "RUNNING")
    assert submit(client, gpus=5, timeout_s=3600).status_code == 409  # 5 > 20 - 16
    clock.t += 1800  # job used 8 x 0.5 = 4 GPU-h
    sid = sid_of(gateway, a["job_id"])
    backend.finish(sid, 0)
    job = sandbox_of(client, a["job_id"])
    assert job["status"] == "COMPLETED" and job["gpu_hours"] == pytest.approx(4.0)
    u = client.get("/v1/usage", headers=AUTH).json()
    assert u["available_gpu_hours"] == pytest.approx(16.0)
    assert submit(client, gpus=4, timeout_s=3600).status_code == 200


def test_time_limit_clipped_to_deadline_and_concurrency_cap(env):
    client, _, _, clock = env
    clock.t += 9.5 * 3600  # 30 min of wall-clock left
    r = submit(client, gpus=1, timeout_s=4 * 3600)
    assert r.status_code == 200
    assert r.json()["job"]["timeout_s"] == 1800
    assert r.json()["note"] == "time limit shortened to 0:30:00, the time left"
    for _ in range(15):  # 16 GPUs in use now
        assert submit(client, gpus=1, timeout_s=600).status_code == 200
    r = submit(client, gpus=1, timeout_s=600)
    assert r.status_code == 409 and "concurrency" in r.json()["error"]


def test_machine_size_is_a_base_plus_a_share_per_gpu(env):
    client, gateway, backend, _ = env
    one = submit(client, gpus=1).json()["job"]
    eight = submit(client, gpus=8).json()["job"]
    sandbox_of(client, eight["job_id"])  # lets the background launches run
    specs = [backend.sandboxes[sid_of(gateway, j["job_id"])].spec for j in (one, eight)]
    assert [(s.cpu, s.memory_mb) for s in specs] == [(4, 40 * 1024), (32, 208 * 1024)]


def test_job_killed_by_a_signal_is_recorded_not_explained(env):
    """The agent sees the exit code only; Modal's result record is kept for researchers."""
    client, gateway, backend, clock = env
    job = submit(client, gpus=1).json()["job"]
    spec_of(client, gateway, backend, job["job_id"])
    sid = sid_of(gateway, job["job_id"])
    clock.t += 40
    backend.end_details[sid] = {"status": "GENERIC_STATUS_TERMINATED", "exitcode": 0, "exception": "",
                                "propagation_reason": ""}
    backend.finish(sid, 137)
    info = sandbox_of(client, job["job_id"])
    assert info["status"] == "FAILED" and info["returncode"] == 137 and info["error"] is None
    assert "end_detail" not in info and "restarts" not in info and "node_attempts" not in info
    record = gateway.store.runs["r1"]["jobs"][str(job["job_id"])]
    assert record["end_detail"]["status"] == "GENERIC_STATUS_TERMINATED" and "killed_externally" in record["flags"]
    ended = [e for e in gateway.store._events["r1"].values() if e.get("kind") == "ended"]
    assert ended[-1]["end_detail"]["status"] == "GENERIC_STATUS_TERMINATED"


def _starter(client, spec):
    def start(node, attempt):
        return client.post(spec.start_url.removeprefix("http://gateway.test"), params={"node": node, "attempt": attempt},
                           headers={"X-Start-Token": spec.start_token})
    return start


def test_multinode_restart_by_modal_is_blocked_and_recorded(env):
    """Modal starts a multi-node job over on new machines when one is killed, even with
    retries=0; restarted machines report in under new attempt ids. They are told not to run,
    the job is stopped and ends FAILED like any failed job, and the restart is recorded."""
    client, gateway, backend, clock = env
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]
    start = _starter(client, spec_of(client, gateway, backend, job["job_id"]))
    assert start(1, "b0").json() == {"run": True}  # machines report in any order
    for _ in range(20):  # a machine retrying the same report (its answers lost) is not a restart
        assert start(1, "b0").json() == {"run": True}
    assert start(0, "a0").json() == {"run": True}
    record = lambda: gateway.store.runs["r1"]["jobs"][str(job["job_id"])]  # noqa: E731
    assert record()["restarts"] == [] and record()["node_attempts"] == {"1": "b0", "0": "a0"}
    clock.t += 600
    assert start(0, "a1").json() == {"run": False} and start(0, "a1").json() == {"run": False}
    assert start(1, "b1").json() == {"run": False}
    assert [(r["node"], r["attempt"]) for r in record()["restarts"]] == [(0, "a1"), (1, "b1")]
    assert "restarted_by_platform" in record()["flags"]
    events = [e for e in gateway.store._events["r1"].values() if e.get("kind") == "restarted"]
    assert [(e["node"], e["attempt"]) for e in events] == [(0, "a1"), (1, "b1")]
    housekeeping(client)  # stops the job's machines
    sid = sid_of(gateway, job["job_id"])
    assert backend.sandboxes[sid].returncode == 137
    info = sandbox_of(client, job["job_id"])
    assert info["status"] == "FAILED" and info["error"] is None and info["returncode"] == 137
    assert info["gpu_hours"] == pytest.approx(16 * 600 / 3600, abs=0.01)  # charged until stopped


def test_refused_restart_settles_failed_when_the_machines_raise(env):
    """What the real 2 x 8 H100 check did: the refused machines raise, so the call fails with
    the runner's error before any stop by the gateway; the job still ends FAILED, with the
    error kept for researchers."""
    client, gateway, backend, clock = env
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]
    start = _starter(client, spec_of(client, gateway, backend, job["job_id"]))
    assert start(0, "a0").json() == {"run": True} and start(1, "b0").json() == {"run": True}
    clock.t += 300
    assert start(1, "b1").json() == {"run": False}
    sid = sid_of(gateway, job["job_id"])
    backend.end_details[sid] = {"type": "RuntimeError", "message": "job was cancelled before it started"}
    backend.finish(sid, 137)  # _call_result maps that error to 137 (its text says "cancel")
    info = sandbox_of(client, job["job_id"])
    assert info["status"] == "FAILED" and info["error"] is None
    assert gateway.store.runs["r1"]["jobs"][str(job["job_id"])]["end_detail"]["type"] == "RuntimeError"


def test_restart_records_and_events_are_bounded(env):
    from pretrainbench.gateway.service import MAX_RESTARTS_RECORDED

    client, gateway, backend, clock = env
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]
    start = _starter(client, spec_of(client, gateway, backend, job["job_id"]))
    assert start(0, "a0").json() == {"run": True}
    for i in range(MAX_RESTARTS_RECORDED + 20):
        assert start(0, f"{i + 1:x}").json() == {"run": False}
    assert len(gateway.store.runs["r1"]["jobs"][str(job["job_id"])]["restarts"]) == MAX_RESTARTS_RECORDED
    events = [e for e in gateway.store._events["r1"].values() if e.get("kind") == "restarted"]
    assert len(events) == MAX_RESTARTS_RECORDED


def test_restart_after_a_cancel_stays_cancelled(env):
    client, gateway, backend, clock = env
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]
    start = _starter(client, spec_of(client, gateway, backend, job["job_id"]))
    assert start(0, "a0").json() == {"run": True} and start(1, "b0").json() == {"run": True}
    client.post(f"/v1/jobs/{job['job_id']}/cancel", headers=AUTH)
    assert start(0, "a1").json() == {"run": False}
    assert sandbox_of(client, job["job_id"])["status"] == "CANCELLED"


def test_start_reports_are_validated(env):
    client, gateway, backend, _ = env
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]
    start = _starter(client, spec_of(client, gateway, backend, job["job_id"]))
    assert start(2, "a").status_code == 400  # no machine 2 in a 2-machine job
    assert start(-1, "a").status_code == 400
    assert start(0, "x" * 10).status_code == 400 and start(0, "a" * 65).status_code == 400
    assert start(0, "").json() == {"run": True}  # a runner from before attempt ids


def test_cancel_that_fails_is_retried_and_machines_are_told_not_to_run(env):
    client, gateway, backend, clock = env
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]
    spec = spec_of(client, gateway, backend, job["job_id"])
    start = _starter(client, spec)
    assert start(0, "a0").json() == {"run": True}
    backend.fail_terminate = 1
    client.post(f"/v1/jobs/{job['job_id']}/cancel", headers=AUTH)
    sid = sid_of(gateway, job["job_id"])
    assert backend.sandboxes[sid].returncode is None  # the terminate failed: still running
    assert start(1, "b0").json() == {"run": False}  # a machine starting now is told not to run
    housekeeping(client)  # retried
    assert backend.sandboxes[sid].returncode == 137
    assert sandbox_of(client, job["job_id"])["status"] == "CANCELLED"


def test_sandbox_result_record_is_read_best_effort(monkeypatch):
    """The sandbox result is a private attribute of Modal's client: read when present, and
    nothing recorded (no error) when it is missing or not what is expected."""
    from modal._utils.async_utils import synchronizer
    from modal_proto import api_pb2

    from pretrainbench.gateway.backend import ModalBackend

    backend = ModalBackend()
    result = api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_TERMINATED,
                                   exception="Sandbox terminated by user request")
    for impl, expected in [
        (type("I", (), {"_result": result})(), {"status": "GENERIC_STATUS_TERMINATED", "exitcode": 0,
                                                 "exception": "Sandbox terminated by user request",
                                                 "propagation_reason": ""}),
        (type("I", (), {})(), None),  # attribute gone
        (type("I", (), {"_result": object()})(), None),  # changed shape
    ]:
        monkeypatch.setattr(synchronizer, "_translate_in", lambda sb, i=impl: i)
        sb = type("S", (), {"object_id": "sb-1"})()
        backend._end_details.clear()
        backend._note_sandbox_end(sb)
        assert backend.end_detail("sb-1") == expected


def test_cancel_wait_exec_logs(env):
    client, gateway, backend, clock = env
    job = submit(client, name="train").json()["job"]
    r = client.post("/v1/jobs/train/exec", headers=AUTH, json={"command": "nvidia-smi"})
    assert '"returncode": 0' in r.text
    sid = sid_of(gateway, job["job_id"])
    backend.files[("workspace-r1", job["log_path"])] = b"step 1 loss 4.2\n"
    logs = client.get("/v1/jobs/train/logs", headers=AUTH).json()
    assert logs["data"] == "step 1 loss 4.2\n" and logs["next_offset"] == 16
    clock.t += 600
    r = client.post("/v1/jobs/train/cancel", headers=AUTH).json()
    assert r["status"] == "CANCELLED" and backend.sandboxes[sid].returncode == 137
    assert r["gpu_hours"] == pytest.approx(600 / 3600, abs=1e-3)
    assert client.post("/v1/jobs/train/wait", headers=AUTH).json()["status"] == "CANCELLED"


def test_deadline_kills_everything_and_blocks_new_jobs(env):
    client, gateway, backend, clock = env
    job = submit(client, timeout_s=3600).json()["job"]
    clock.t += 10 * 3600 + 1
    housekeeping(client)
    assert sandbox_of(client, job["job_id"])["status"] == "DEADLINE"
    r = submit(client)
    assert r.status_code == 409 and r.json()["error"] == "no time left: the time limit has been reached"


def test_orphans_killed_and_create_errors_refunded(env):
    client, gateway, backend, clock = env
    from pretrainbench.gateway.backend import SandboxSpec
    from pretrainbench.gateway.models import ImageSpec

    spec = SandboxSpec("jobs-r1", {"run": "r1"}, ImageSpec(), None, "H100!:8", 8, 1, 60, "v", "/workspace", {}, "/workspace/x")
    rogue = asyncio.run(backend.create(spec))
    backend.fail_create = "no capacity"
    bad = submit(client, gpus=8, timeout_s=3600).json()["job"]
    housekeeping(client)
    assert backend.sandboxes[rogue].returncode == 137
    j = sandbox_of(client, bad["job_id"])
    assert j["status"] == "ERROR" and "no capacity" in j["error"]
    assert client.get("/v1/usage", headers=AUTH).json()["available_gpu_hours"] == pytest.approx(20.0)


def test_auth_admin_close_and_idempotency(env):
    client, gateway, backend, clock = env
    assert client.get("/v1/usage", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/admin/runs/r1", headers={"X-Admin-Token": "x"}).status_code == 403
    a = submit(client, request_id="abc").json()["job"]
    b = submit(client, request_id="abc").json()["job"]
    assert a["job_id"] == b["job_id"]
    assert submit(client, workdir="/etc").status_code == 422
    assert submit(client, gpus=9).status_code == 422
    clock.t += 3600
    report = client.post("/admin/runs/r1/close", headers=ADMIN).json()
    assert report["jobs"][0]["status"] == "CANCELLED"
    assert report["usage"]["used_gpu_hours"] == pytest.approx(1.0)
    assert submit(client).status_code == 409
    kinds = [e["kind"] for e in client.get("/admin/runs/r1/events", headers=ADMIN).json()["events"]]
    assert kinds[:2] == ["open", "start"] and "close" in kinds


def test_accounting_invariant_random():
    import random

    rng = random.Random(0)
    run = RunRecord(run_id="x", token_sha256="0" * 64, gpu_type="H100!", budget_gpu_hours=50,
                    max_gpus=32, wallclock_hours=24, volume_name="v", app_name="a", created_at=0,
                    started_at=0, deadline=24 * 3600)
    from pretrainbench.gateway.models import ImageSpec, JobRecord

    t = 0.0
    for i in range(500):
        t += rng.uniform(0, 600)
        d = accounting.admit(run, rng.randint(1, 8), rng.randint(60, 8 * 3600), t)
        if d.ok:
            run.jobs[str(i)] = JobRecord(job_id=i, name="j", gpus=1, timeout_s=d.timeout_s,
                                         requested_timeout_s=d.timeout_s, command=None, image=ImageSpec(),
                                         env={}, workdir="/workspace", log_path="/workspace/l",
                                         submitted_at=t, started_at=t, status="RUNNING",
                                         reserved_gpu_hours=d.reserve_gpu_hours)
        for j in run.jobs.values():
            if j.active and rng.random() < 0.3:
                j.status, j.charged_gpu_hours = "COMPLETED", accounting.charge_for(j, t)
        total = accounting.settled_gpu_hours(run) + accounting.reserved_gpu_hours(run)
        assert total <= run.budget_gpu_hours + 1e-6


def test_entry_script_preserves_exit_code(tmp_path):
    import subprocess

    log = tmp_path / "out.log"
    script = entry_script(["bash", "-c", "echo hi; exit 3"], str(log))
    rc = subprocess.run(["bash", "-c", script]).returncode
    assert rc == 3 and log.read_text() == "hi\n"


def test_new_job_not_killed_as_orphan_by_stale_listing(env):
    """Review #6: a job admitted while housekeeping is listing sandboxes must survive."""
    client, gateway, backend, clock = env
    real_list = backend.list_sandboxes

    async def slow_list(app_name):
        listed = await real_list(app_name)
        # a job is admitted and its sandbox created after the listing was taken
        await gateway.submit("r1", __import__("pretrainbench.gateway.models", fromlist=["JobCreate"]).JobCreate(
            gpus=1, timeout_s=600, command=["x"]))
        await asyncio.sleep(0.01)
        return listed + await real_list(app_name)

    backend.list_sandboxes = slow_list
    housekeeping(client)
    backend.list_sandboxes = real_list
    jobs = client.get("/v1/jobs", headers=AUTH).json()["jobs"]
    assert jobs and all(j["status"] == "RUNNING" for j in jobs)


def test_sandbox_adopted_after_lost_create(env):
    """Review #7: after a restart the create() result is lost; the tagged sandbox is adopted."""
    client, gateway, backend, clock = env
    job = submit(client).json()["job"]
    client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH)  # let the launch task finish
    run = gateway.store.runs["r1"]
    sid = run["jobs"][str(job["job_id"])]["sandbox_id"]
    run["jobs"][str(job["job_id"])].update(sandbox_id=None, status="PENDING", started_at=None)
    gateway._inflight.clear()
    clock.t += 1800  # adopted half an hour after it was submitted
    housekeeping(client)
    j = client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()
    assert j["status"] == "RUNNING" and backend.sandboxes[sid].returncode is None
    assert "adopted" in gateway.store.runs["r1"]["jobs"][str(job["job_id"])]["flags"]
    # Charged from submission, not from adoption: the time before it was found is not refunded.
    backend.finish(sid)
    housekeeping(client)
    j = client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()
    assert j["status"] == "COMPLETED" and abs(j["gpu_hours"] - 0.5) < 1e-3, j


def test_finish_stops_jobs_and_refuses_new_ones(env):
    client, gateway, backend, clock = env
    job = submit(client).json()["job"]
    clock.t += 60
    u = client.post("/admin/runs/r1/finish", headers=ADMIN).json()
    assert u["gpus_in_use"] == 0
    assert client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()["status"] == "CANCELLED"
    r = submit(client)
    assert r.status_code == 409 and r.json()["error"] == "no time left: new jobs cannot start"


def test_log_path_validation_and_tail(env):
    client, gateway, backend, clock = env
    r = submit(client, log_path="/tmp/x.out")
    assert r.status_code == 422 and "inside /workspace" in r.json()["error"]
    job = submit(client, log_path="logs/%x-%j.txt", name="t").json()["job"]
    assert job["log_path"] == f"/workspace/logs/t-{job['job_id']}.txt"
    backend.files[("workspace-r1", job["log_path"])] = b"0123456789"
    tail = client.get(f"/v1/jobs/{job['job_id']}/logs", headers=AUTH, params={"offset": -4}).json()
    assert tail["data"] == "6789" and tail["offset"] == 6 and tail["size"] == 10


def test_log_read_stops_at_unwritten_bytes_while_running(env):
    """A running job's log can read as NUL bytes where the volume has reserved but not yet written
    space (seen in smoke-claude-vm-1); those bytes must not be passed on and skipped over."""
    client, gateway, backend, clock = env
    job = submit(client, log_path="logs/t.txt").json()["job"]
    backend.files[("workspace-r1", job["log_path"])] = b"step 200\n" + b"\0" * 26 + b"step 400\n"
    first = client.get(f"/v1/jobs/{job['job_id']}/logs", headers=AUTH, params={"offset": 0}).json()
    assert first["data"] == "step 200\n" and first["next_offset"] == 9
    backend.files[("workspace-r1", job["log_path"])] = b"step 200\nstep 300 5.83\nstep 400\n"
    second = client.get(f"/v1/jobs/{job['job_id']}/logs", headers=AUTH, params={"offset": 9}).json()
    assert second["data"] == "step 300 5.83\nstep 400\n"


def test_storage_limit_refuses_new_jobs_but_keeps_running_ones(env):
    client, gateway, backend, clock = env
    gateway.store.runs["r1"]["storage_limit_bytes"] = 1_000
    backend.volume_size = 500
    job = submit(client).json()["job"]
    backend.volume_size = 2_000  # the agent wrote past the limit
    clock.t += 120
    housekeeping(client)
    assert client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()["status"] == "RUNNING"
    r = submit(client)
    assert r.status_code == 409 and "storage limit exceeded" in r.json()["error"]
    u = client.get("/v1/usage", headers=AUTH).json()
    assert u["storage_exceeded"] and u["storage_used_bytes"] == 2_000
    backend.volume_size = 800  # files deleted
    clock.t += 120
    housekeeping(client)
    assert submit(client).status_code == 200


def report_start(client, spec, token=None):
    """What each machine of a multi-node job does before running the command."""
    path = spec.start_url.removeprefix("http://gateway.test")
    return client.post(path, headers={"X-Start-Token": spec.start_token if token is None else token})


def test_multinode_jobs_use_whole_machines_and_count_all_gpus(env):
    client, gateway, backend, clock = env
    r = submit(client, gpus=4, nodes=2)
    assert r.status_code == 409 and "whole machines" in r.json()["error"]
    r = client.post("/v1/jobs", headers=AUTH, json={"gpus": 8, "nodes": 2, "timeout_s": 3600})
    assert r.status_code == 409 and "need a command" in r.json()["error"]
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]  # reserves 16 GPU-h
    assert job["gpus"] == 16 and job["nodes"] == 2
    u = client.get("/v1/usage", headers=AUTH).json()
    assert u["gpus_in_use"] == 16 and u["available_gpu_hours"] == pytest.approx(4.0)
    spec = backend.sandboxes[sid_of(gateway, job["job_id"])].spec
    assert spec.nodes == 2 and spec.gpus_per_node == 8 and spec.gpu_type == "H100!"
    r = client.post(f"/v1/jobs/{job['job_id']}/exec", headers=AUTH, json={"command": "ls"})
    assert r.status_code == 409 and "multi-node" in r.json()["error"]
    assert client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()["status"] == "PENDING"
    assert report_start(client, spec, token="forged").status_code == 403
    assert report_start(client, spec).json() == {"run": True}  # machine 0 reports in
    assert report_start(client, spec).json() == {"run": True}  # machine 1 too: no change
    assert client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()["status"] == "RUNNING"
    clock.t += 1800
    backend.finish(sid_of(gateway, job["job_id"]), 0)
    j = client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()
    assert j["status"] == "COMPLETED" and j["gpu_hours"] == pytest.approx(8.0)  # 16 GPUs x 0.5 h
    assert submit(client, gpus=8, nodes=7).status_code == 422  # above the node limit
    r = submit(client, gpus=8, nodes=3)  # the run may hold 16 GPUs: two machines
    assert r.status_code == 409 and "at most 2 machines" in r.json()["error"]


def test_multinode_only_on_cluster_gpu_types():
    from pretrainbench.config import max_nodes

    assert max_nodes("L4", 64) == 1 and max_nodes("A10", 64) == 1  # Modal has no clusters of these
    assert max_nodes("H100!", 16) == 2 and max_nodes("B200", 512) == 6 and max_nodes("H100", 8) == 1


@pytest.mark.parametrize("limit, deployed", [("2", ["run_n2"]), (None, [f"run_n{n}" for n in range(2, 7)])])
def test_multinode_deploys_only_the_clusters_a_run_can_use(monkeypatch, limit, deployed):
    # Modal refuses to deploy a cluster larger than the environment's GPU limit (e.g. 3 x 8 > 20)
    import importlib.util
    from pathlib import Path

    monkeypatch.setenv("JOBS_APP", "jobs-test")
    monkeypatch.setenv("JOBS_IMAGE_ID", "im-test")  # deploy-time only; nothing is looked up
    if limit:
        monkeypatch.setenv("JOBS_MAX_NODES", limit)
    else:
        monkeypatch.delenv("JOBS_MAX_NODES", raising=False)
    path = Path(__file__).parents[1] / "src" / "pretrainbench" / "gateway" / "multinode.py"
    spec = importlib.util.spec_from_file_location("multinode_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert [f"run_n{n}" for n in range(2, 7) if hasattr(module, f"run_n{n}")] == deployed


def test_multinode_waiting_for_machines_is_not_charged(env):
    client, gateway, backend, clock = env
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]
    client.get("/v1/jobs", headers=AUTH)
    clock.t += 600  # 10 minutes waiting for machines
    j = client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()
    assert j["status"] == "PENDING" and j["gpu_hours"] == 0
    sid = sid_of(gateway, job["job_id"])
    spec = backend.sandboxes[sid].spec
    assert report_start(client, spec).json() == {"run": True}  # machines arrive
    j = client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()
    assert j["status"] == "RUNNING"
    clock.t += 900
    backend.finish(sid, 0)
    j = client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()
    assert j["status"] == "COMPLETED" and j["gpu_hours"] == pytest.approx(16 * 0.25)  # only time on machines

    other = submit(client, gpus=8, nodes=2, timeout_s=600).json()["job"]  # never scheduled, then cancelled
    r = client.post(f"/v1/jobs/{other['job_id']}/cancel", headers=AUTH).json()
    assert r["status"] == "CANCELLED" and r["gpu_hours"] == 0
    late = backend.sandboxes[sid_of(gateway, other["job_id"])].spec
    assert report_start(client, late).json() == {"run": False}  # machines arriving late must not run it

    broken = submit(client, gpus=8, nodes=2, timeout_s=600).json()["job"]  # fails while starting
    client.get("/v1/jobs", headers=AUTH)
    backend.finish(sid_of(gateway, broken["job_id"]), 1)
    j = client.get(f"/v1/jobs/{broken['job_id']}", headers=AUTH).json()
    assert j["status"] == "FAILED" and j["gpu_hours"] == 0

    faked = submit(client, gpus=8, nodes=2, timeout_s=600).json()["job"]  # ran with no start report reaching us
    client.get("/v1/jobs", headers=AUTH)
    backend.finish(sid_of(gateway, faked["job_id"]), 0)
    j = client.get(f"/v1/jobs/{faked['job_id']}", headers=AUTH).json()
    assert j["status"] == "COMPLETED" and j["gpu_hours"] == pytest.approx(16 * 600 / 3600, abs=1e-3)  # its whole reservation
    assert "ran_without_start_report" in gateway.store.runs["r1"]["jobs"][str(faked["job_id"])]["flags"]


def test_multinode_job_env_is_only_for_the_command(monkeypatch, tmp_path):
    """The job's environment (here a proxy) must not reach the start report, only the command."""
    import http.server
    import threading
    import types

    monkeypatch.setenv("JOBS_APP", "jobs-test")
    monkeypatch.setenv("JOBS_IMAGE_ID", "im-test")
    from pretrainbench.gateway import multinode

    cluster = types.SimpleNamespace(container_rank=lambda: 0, container_ips=lambda: ["10.0.0.1"])
    monkeypatch.setattr(multinode.modal.Cluster, "from_context", staticmethod(lambda: cluster))
    reports = []

    class Gateway(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            reports.append(self.headers["X-Start-Token"])
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"run": true}')

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proxy = {"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9", "NO_PROXY": "", "no_proxy": "",
             "NNODES": "7", "NODE_RANK": "3"}  # the cluster's own values win
    log = tmp_path / "job.log"
    try:
        rc = multinode._run(["bash", "-c", 'echo "proxy=$HTTP_PROXY rank=$NODE_RANK"'], str(log), str(tmp_path),
                            f"http://127.0.0.1:{server.server_port}/v1/start", "tok", "", proxy)
    finally:
        server.shutdown()
    assert rc == 0 and reports == ["tok"]
    assert "proxy=http://127.0.0.1:9 rank=0" in log.read_text()


def test_multinode_rejection_says_why():
    from pretrainbench.gateway.models import JobCreate
    from pretrainbench.gateway.service import _multinode_problem

    def run(gpu_type, max_gpus):
        return RunRecord(run_id="x", token_sha256="0" * 64, gpu_type=gpu_type, budget_gpu_hours=50,
                         max_gpus=max_gpus, wallclock_hours=24, volume_name="v", app_name="a", created_at=0)

    req = JobCreate(gpus=8, nodes=2, timeout_s=600, command=["true"])
    assert "not available on L4" in _multinode_problem(run("L4", 64), req)
    assert "at least 16 GPUs" in _multinode_problem(run("H100!", 8), req)
    assert _multinode_problem(run("H100!", 16), req) is None


SMI = "0, 97, 41, 30210, 81559, 63, 512.34\n1, 0, 0, 3, 81559, 35, [N/A]\n"
LOADAVG = "3.52 2.10 1.07 2/345 6789\n"
MEMINFO = "MemTotal:       41943040 kB\nMemFree:         1048576 kB\nMemAvailable:   31457280 kB\n"
# first line of /proc/stat: user nice system idle iowait irq softirq steal guest guest_nice, in 1/100 s
STAT = "cpu  1000 0 100 5000 300 0 0 0 0 0\ncpu0 500 0 50 2500 150 0 0 0 0 0\n"
ROW_KEYS = ["ts", "job_id", "node", "gpu", "util_pct", "mem_util_pct", "mem_used_mib", "mem_total_mib",
            "temp_c", "power_w", "load_1m", "cpu_cores_busy", "ram_used_gib", "ram_total_gib", "gpu_type", "rate"]


def test_metrics_parsing_and_export_schema():
    from pretrainbench.gateway.metrics import flatten, parse_sample

    s = parse_sample(100.0, 1001, 0, SMI + "garbage line\n", LOADAVG, MEMINFO, STAT)
    assert s["load_1m"] == 3.52 and s["ram_total_gib"] == 40.0 and s["ram_used_gib"] == 10.0
    assert s["cpu_busy_s"] == 11.0  # user + nice + system + irq + softirq + steal
    assert len(s["gpus"]) == 2 and s["gpus"][1]["power_w"] is None
    rows = flatten([s])
    assert [list(r) for r in rows] == [ROW_KEYS, ROW_KEYS]
    assert rows[0] == {"ts": 100.0, "job_id": 1001, "node": 0, "gpu": 0, "util_pct": 97.0, "mem_util_pct": 41.0,
                       "mem_used_mib": 30210.0, "mem_total_mib": 81559.0, "temp_c": 63.0, "power_w": 512.34,
                       "load_1m": 3.52, "cpu_cores_busy": None, "ram_used_gib": 10.0, "ram_total_gib": 40.0,
                       "gpu_type": None, "rate": None}  # stored samples add the job's
    empty = parse_sample(1.0, 1, 0, "", "", "")
    assert empty["gpus"] == [] and empty["load_1m"] is None and empty["ram_used_gib"] is None
    assert empty["cpu_busy_s"] is None


def test_metrics_cpu_cores_busy_between_samples_of_one_machine():
    # gVisor (Modal's runtime for GPU jobs) reports a load average of 0 however busy the
    # machine is, so CPU use is the busy time /proc/stat counts between two samples
    from pretrainbench.gateway.metrics import flatten, parse_sample

    def at(ts, node, stat):
        return parse_sample(ts, 1001, node, SMI, "0.00 0.00 0.00 0/0 0", MEMINFO, stat)

    samples = [at(100.0, 0, STAT), at(100.0, 1, STAT),
               at(160.0, 0, "cpu  24700 0 400 5000 300 0 0 0 0 0"),  # 240 busy s in 60 s
               at(160.0, 1, "cpu  1060 0 100 5000 300 0 0 0 0 0"),  # 0.6 busy s in 60 s
               at(220.0, 0, "cpu  10 0 0 99 0 0 0 0 0 0"),  # counters went back: no reading
               at(280.0, 0, "")]  # nothing sent: no reading
    cores = [(r["ts"], r["node"], r["cpu_cores_busy"]) for r in flatten(samples) if r["gpu"] == 0]
    assert cores == [(100.0, 0, None), (100.0, 1, None), (160.0, 0, 4.0), (160.0, 1, 0.01),
                     (220.0, 0, None), (280.0, 0, None)]
    assert all(r["load_1m"] == 0.0 for r in flatten(samples))


def spec_of(client, gateway, backend, job_id):
    client.get("/v1/jobs", headers=AUTH)  # let the launch task finish
    return backend.sandboxes[sid_of(gateway, job_id)].spec


def post_metrics(client, spec, token=None, **body):
    """What each job machine's sampler sends once a minute."""
    path = spec.metrics_url.removeprefix("http://gateway.test")
    sample = {"node": 0, "nvidia_smi": SMI, "loadavg": LOADAVG, "meminfo": MEMINFO, "stat": STAT} | body
    return client.post(path, json=sample, headers={"X-Job-Token": spec.start_token if token is None else token})


def test_metrics_stored_per_job_bounded_and_exported(env, monkeypatch):
    client, gateway, backend, clock = env
    job = submit(client).json()["job"]
    spec = spec_of(client, gateway, backend, job["job_id"])
    sid = sid_of(gateway, job["job_id"])
    assert spec.metrics_url == f"http://gateway.test/v1/metrics/r1/{job['job_id']}" and spec.start_token
    assert post_metrics(client, spec, token="forged").status_code == 403
    assert post_metrics(client, spec).json() == {"kept": True}
    assert post_metrics(client, spec, nvidia_smi="0, 50, 1, 2, 3, 4, 5").json() == {"kept": True}  # same slot: replaces
    assert post_metrics(client, spec, node=1).json() == {"kept": False}  # a single-node job has machine 0 only
    assert post_metrics(client, spec, nvidia_smi="").json() == {"kept": False}  # no GPU readings
    assert post_metrics(client, spec, meminfo="x" * 5000).status_code == 422  # size-limited
    clock.t += 60
    assert post_metrics(client, spec).json() == {"kept": True}
    started = client.post(f"/v1/started/r1/{job['job_id']}", headers={"X-Start-Token": spec.start_token})
    assert started.status_code == 403  # start reports are for multi-node jobs only

    rows = client.get("/admin/runs/r1/gpu_metrics", headers=ADMIN).json()["samples"]
    assert all(list(r) == ROW_KEYS for r in rows) and [r["util_pct"] for r in rows] == [50.0, 97.0, 0.0]
    assert {(r["gpu_type"], r["rate"]) for r in rows} == {(None, 1.0)}  # a run with one GPU type
    assert rows[0]["ts"] + 60 == rows[-1]["ts"] and {r["job_id"] for r in rows} == {job["job_id"]}
    assert client.get("/admin/runs/r1/gpu_metrics").status_code == 403

    other = spec_of(client, gateway, backend, submit(client).json()["job"]["job_id"])
    assert post_metrics(client, other, token=spec.start_token).status_code == 403  # tokens are per job
    # Two slots are stored (the same-slot re-send did not count), so a cap of 3 still admits one.
    monkeypatch.setattr("pretrainbench.gateway.service.MAX_METRIC_SAMPLES_PER_RUN", 3)
    assert post_metrics(client, other).json() == {"kept": True}
    assert post_metrics(client, spec).json() == {"kept": True}  # re-sending a stored slot is not a new sample
    clock.t += 60
    assert post_metrics(client, other).json() == {"kept": False}  # the run's cap is reached
    monkeypatch.setattr("pretrainbench.gateway.service.MAX_METRIC_SAMPLES_PER_RUN", 100)
    backend.finish(sid, 0)
    client.get("/v1/jobs", headers=AUTH)
    clock.t += 60
    assert post_metrics(client, spec).json() == {"kept": False}  # the job has ended
    assert len(client.get("/admin/runs/r1/gpu_metrics", headers=ADMIN).json()["samples"]) == 5  # GPU rows


def test_multinode_metrics_from_every_node(env):
    client, gateway, backend, clock = env
    job = submit(client, gpus=8, nodes=2).json()["job"]
    spec = spec_of(client, gateway, backend, job["job_id"])
    assert spec.metrics_url.endswith(f"/v1/metrics/r1/{job['job_id']}")
    report_start(client, spec)
    assert post_metrics(client, spec, node=0).json() == {"kept": True}
    assert post_metrics(client, spec, node=1).json() == {"kept": True}
    assert post_metrics(client, spec, node=2).json() == {"kept": False}
    rows = client.get("/admin/runs/r1/gpu_metrics", headers=ADMIN).json()["samples"]
    assert [(r["node"], r["gpu"]) for r in rows] == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_job_runs_without_metrics_if_gateway_url_unknown(env):
    client, gateway, backend, clock = env

    async def no_url():
        raise RuntimeError("lookup failed")

    backend.self_url = no_url
    job = submit(client).json()["job"]
    assert job["status"] in ("PENDING", "RUNNING")
    assert spec_of(client, gateway, backend, job["job_id"]).metrics_url == ""


def test_launcher_writes_gpu_metrics(env, tmp_path, monkeypatch):
    from pretrainbench import launch

    client, gateway, backend, clock = env
    spec = spec_of(client, gateway, backend, submit(client).json()["job"]["job_id"])
    post_metrics(client, spec)
    monkeypatch.setattr(launch, "admin_call", lambda method, path, body=None: client.request(
        method, path, headers=ADMIN, json=body).json())
    launch.save_gateway_report("r1", tmp_path)
    lines = (tmp_path / "gpu_metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2 and list(__import__("json").loads(lines[0])) == ROW_KEYS
    assert (tmp_path / "gateway_events.jsonl").exists()


class _Receiver:
    """A local HTTP server standing in for the gateway: records POSTed samples."""

    def __enter__(self):
        import http.server
        import json
        import threading

        got = self.got = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                got.append((self.headers["X-Job-Token"], json.loads(body)))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"kept": true}')

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/metrics/r1/7"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()


def test_entry_script_sampler_leaves_job_unchanged(tmp_path):
    import subprocess
    import time

    log = tmp_path / "out.log"
    # The job's command prints its environment: the sampler's URL and token must not be in it.
    job = ["bash", "-c", "echo hi; env | grep JOB_METRICS; sleep 1; exit 3"]
    with _Receiver() as rx:
        script = entry_script(job, str(log))
        assert rx.url not in script and "s3cr3t" not in script  # nothing of either in the process list
        t0 = time.time()
        env = os.environ | {"JOB_METRICS_URL": rx.url, "JOB_METRICS_TOKEN": "s3cr3t"}
        rc = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env).returncode
        assert rc == 3 and log.read_text() == "hi\n" and time.time() - t0 < 5  # no wait for the sampler
        assert rx.got and rx.got[0][0] == "s3cr3t" and rx.got[0][1]["node"] == 0
        assert set(rx.got[0][1]) == {"node", "nvidia_smi", "loadavg", "meminfo", "stat"}
    assert [p.name for p in tmp_path.iterdir()] == ["out.log"]  # nothing written beside the job
    env = os.environ | {"JOB_METRICS_URL": "http://127.0.0.1:9/x", "JOB_METRICS_TOKEN": "t"}
    rc = subprocess.run(["bash", "-c", entry_script(["true"], str(log))], env=env).returncode
    assert rc == 0  # an unreachable gateway changes nothing
    rc = subprocess.run(["bash", "-c", entry_script(["true"], str(log))]).returncode
    assert rc == 0  # no metrics URL: no sampler
    assert entry_script(None, str(log)).endswith("exec sleep infinity")


def test_multinode_sampler_thread(monkeypatch):
    import threading
    import time

    monkeypatch.setenv("JOBS_APP", "jobs-test")
    monkeypatch.setenv("JOBS_IMAGE_ID", "im-test")  # deploy-time only; nothing is looked up
    from pretrainbench.gateway import multinode

    stop = threading.Event()
    with _Receiver() as rx:
        t = threading.Thread(target=multinode._sample_metrics, args=(rx.url, "tok", 1, stop, 0.05))
        t.start()
        time.sleep(0.5)
        stop.set()
        t.join(timeout=5)
        assert not t.is_alive() and len(rx.got) >= 2
        assert rx.got[0][0] == "tok" and rx.got[0][1]["node"] == 1
        assert set(rx.got[0][1]) == {"node", "nvidia_smi", "loadavg", "meminfo", "stat"}


def test_metrics_reject_non_finite_values():
    from pretrainbench.gateway import metrics
    gpus = metrics.parse_gpus("0, nan, inf, 1, 2, 3, 4")
    assert gpus[0]["util_pct"] is None and gpus[0]["mem_util_pct"] is None
    json.dumps(gpus, allow_nan=False)


class FailingTerminate(FakeBackend):
    """A backend whose terminate calls fail until told otherwise (a Modal API outage)."""

    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    async def terminate(self, sandbox_id: str) -> None:
        if self.fail:
            raise RuntimeError("terminate failed")
        await super().terminate(sandbox_id)


@pytest.fixture
def flaky_env():
    clock, backend, store = Clock(), FailingTerminate(), MemoryStore()
    gateway = Gateway(store, backend, clock)
    with TestClient(create_app(gateway, admin_token="admin", housekeeping_interval_s=None)) as client:
        yield from _setup(client, gateway, backend, clock)


def test_failed_cancel_keeps_multinode_reservation_until_confirmed(flaky_env):
    client, gateway, backend, clock = flaky_env
    job = submit(client, gpus=8, nodes=2, timeout_s=3600).json()["job"]  # 16 GPUs: the whole run's cap
    client.get("/v1/jobs", headers=AUTH)
    sid = sid_of(gateway, job["job_id"])
    assert report_start(client, backend.sandboxes[sid].spec).json() == {"run": True}  # really running
    r = client.post(f"/v1/jobs/{job['job_id']}/cancel", headers=AUTH).json()
    housekeeping(client)
    assert r["status"] == "RUNNING" and backend.sandboxes[sid].returncode is None
    u = client.get("/v1/usage", headers=AUTH).json()
    assert u["gpus_in_use"] == 16 and u["reserved_gpu_hours"] == 16  # still held: the GPUs are still running
    assert submit(client, gpus=8, nodes=2, timeout_s=3600).status_code == 409  # no room for another
    backend.fail = False
    housekeeping(client)  # the terminate is retried and accepted: now the job is gone
    j = client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()
    assert j["status"] == "CANCELLED" and client.get("/v1/usage", headers=AUTH).json()["gpus_in_use"] == 0


def test_every_modal_name_fits_for_the_longest_run_id():
    import re

    from pretrainbench.config import RUN_ID_PATTERN, gateway_app_name, gateway_state_dict
    from pretrainbench.gateway.store import run_dict_names

    longest = "a" * 44
    assert re.fullmatch(RUN_ID_PATTERN, longest) and not re.fullmatch(RUN_ID_PATTERN, longest + "a")
    state = gateway_state_dict(gateway_app_name(longest))
    names = [gateway_app_name(longest), state, *run_dict_names(state), f"jobs-{longest}", f"workspace-{longest}"]
    assert all(len(n) < 64 for n in names), {n: len(n) for n in names}
    assert len(set(names)) == len(names)


def test_multinode_poll_connection_error_means_still_running():
    import modal

    from pretrainbench.gateway.backend import ModalBackend

    class Call:
        def __init__(self, exc):
            self.exc = exc

        class _Get:
            def __init__(self, exc):
                self.exc = exc

            async def aio(self, timeout=None):
                raise self.exc

        @property
        def get(self):
            return Call._Get(self.exc)

    backend = ModalBackend()
    for exc, expected in [(modal.exception.ConnectionError("reset"), None), (modal.exception.InternalFailure("x"), None),
                          (RuntimeError("node 1 exited with code 3"), 3), (RuntimeError("weird"), 1)]:
        backend.modal = type("M", (), {"exception": modal.exception,
                                       "FunctionCall": type("FC", (), {"from_id": staticmethod(lambda _id, e=exc: Call(e))})})
        assert asyncio.run(backend._call_result("fc-1", 0)) == expected
    assert backend.end_detail("fc-1") == {"type": "RuntimeError", "message": "weird"}  # type and text kept


def test_job_past_its_time_limit_is_stopped(env):
    """Modal stops a job at its limit; if one is still running a minute later (e.g. a preempted
    multi-node job restarted with a fresh limit), the gateway stops it and settles it as TIMEOUT."""
    client, gateway, backend, clock = env
    job = submit(client, timeout_s=600).json()["job"]
    spec_of(client, gateway, backend, job["job_id"])  # its machine exists: RUNNING
    clock.t += 600 + 30
    housekeeping(client)
    assert client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()["status"] == "RUNNING"  # within grace
    clock.t += 60
    housekeeping(client)
    housekeeping(client)
    assert client.get(f"/v1/jobs/{job['job_id']}", headers=AUTH).json()["status"] == "TIMEOUT"


def test_gpu_model_in_metrics():
    from pretrainbench.gateway import metrics

    row = "0, 97, 40, 70000, 81559, 61, 650.5, NVIDIA H100 80GB HBM3, 570.86.15, 1980"
    (gpu,) = metrics.parse_gpus(row)
    assert gpu["name"] == "NVIDIA H100 80GB HBM3" and gpu["driver"] == "570.86.15" and gpu["max_sm_clock_mhz"] == 1980
    assert gpu["util_pct"] == 97 and metrics.parse_gpus("0, 97, 40, 70000, 81559, 61, 650.5")[0]["power_w"] == 650.5
    # multinode.py imports nothing from here, so it carries the same query
    src = (Path(__file__).parents[1] / "src/pretrainbench/gateway/multinode.py").read_text()
    assert metrics.NVIDIA_SMI_QUERY in src


def test_errors_shown_to_the_agent_name_no_infrastructure(env):
    from pretrainbench.gateway.service import for_agent

    raw = ("NotFoundError: Lookup failed for Function 'run_n2' from the 'jobs-r1' app (in the 'someone-c11' environment): "
           "App 'jobs-r1' not found in environment 'someone-c11'. See https://modal.com/apps/team-x/someone-c11/deployed")
    assert for_agent(raw, "r1") == ("NotFoundError: Lookup failed for Function 'run_n2' from the 'cluster' app: "
                                    "App 'cluster' not found. See (link removed)")
    client, gateway, backend, clock = env
    backend.fail_create = "Volume 'workspace-r1' not found in environment 'someone-c11'"
    bad = submit(client, gpus=1, timeout_s=600).json()["job"]
    housekeeping(client)
    assert sandbox_of(client, bad["job_id"])["error"] == "RuntimeError: Volume 'workspace-cluster' not found"


def test_run_without_gpu_hour_budget_is_limited_by_gpus_and_time_only():
    """With no GPU-hour budget (gpu_hour_budget False), a job is refused only for GPUs or time, and usage
    tells the agent's tools to show no GPU-hours."""
    clock, backend, store = Clock(), FakeBackend(), MemoryStore()
    gateway = Gateway(store, backend, clock)
    with TestClient(create_app(gateway, admin_token="admin", housekeeping_interval_s=None)) as client:
        for client, *_ in _setup(client, gateway, backend, clock, budget_gpu_hours=1, gpu_hour_budget=False):
            assert submit(client, gpus=8, timeout_s=8 * 3600).status_code == 200  # 64 GPU-h > 1
            assert submit(client, gpus=8, timeout_s=8 * 3600).status_code == 200
            r = submit(client, gpus=1, timeout_s=3600)
            assert r.status_code == 409 and "concurrency limit" in r.json()["error"]  # all 16 GPUs in use
            u = client.get("/v1/usage", headers=AUTH).json()
            assert u["gpus_in_use"] == 16 and not [k for k in u if "gpu_hour" in k]  # the agent is shown no GPU-hours
            assert "gpu_hours" not in client.get("/v1/jobs", headers=AUTH).json()["jobs"][0]
    # A run opened before this setting existed keeps its budget.
    assert RunRecord(run_id="x", token_sha256="0" * 64, gpu_type="H100!", budget_gpu_hours=1, max_gpus=8,
                     wallclock_hours=1, volume_name="v", app_name="a", created_at=0).gpu_hour_budget is True


def test_every_gpu_for_all_the_time_never_runs_out():
    """The launcher opens a run without a GPU-hour budget with max_gpus x wallclock_hours GPU-hours.
    Even if it were checked, it could never refuse a job the GPU limit allows: the worst case, every
    GPU held to the end from the run's first second, and again each time those jobs stop early, uses
    it to the last GPU-hour."""
    from pretrainbench.config import MAX_SANDBOX_TIMEOUT_S
    from pretrainbench.gateway.models import ImageSpec, JobRecord

    hours = (MAX_SANDBOX_TIMEOUT_S - 5 * 60) / 3600  # the launcher's MAX_AGENT_HOURS
    run = RunRecord(run_id="x", token_sha256="0" * 64, gpu_type="H100!", budget_gpu_hours=16 * hours,
                    max_gpus=16, wallclock_hours=hours, volume_name="v", app_name="a", created_at=0,
                    started_at=0, deadline=hours * 3600)
    for k, t in enumerate([0, 3600, 5 * 3600, 20 * 3600]):
        for j in run.jobs.values():  # the jobs holding every GPU stop now
            if j.active:
                j.status, j.charged_gpu_hours = "COMPLETED", accounting.charge_for(j, t)
        d = accounting.admit(run, 16, MAX_SANDBOX_TIMEOUT_S, t)
        assert d.ok, d.message
        run.jobs[str(k)] = JobRecord(job_id=k, name="j", gpus=8, nodes=2, timeout_s=d.timeout_s,
                                     requested_timeout_s=MAX_SANDBOX_TIMEOUT_S, command=None, image=ImageSpec(),
                                     env={}, workdir="/workspace", log_path="/workspace/l", submitted_at=t,
                                     started_at=t, status="RUNNING", reserved_gpu_hours=d.reserve_gpu_hours)
    assert accounting.available_gpu_hours(run) == pytest.approx(0, abs=1e-6)


# ---------------------------------------------------------------- GPU types

RATES = {name: t.rate for name, t in GPU_TYPES.items()}


@pytest.fixture
def rates_env():
    """A run offering every GPU type, its budget in H100-equivalent GPU-hours."""
    clock, backend, store = Clock(), FakeBackend(), MemoryStore()
    gateway = Gateway(store, backend, clock)
    with TestClient(create_app(gateway, admin_token="admin", housekeeping_interval_s=None)) as client:
        yield from _setup(client, gateway, backend, clock, gpu_rates=RATES, budget_gpu_hours=40, max_gpus=32)


def events_of(gateway, kind):
    return [e for e in gateway.store._events["r1"].values() if e.get("kind") == kind]


def test_gpu_type_names_are_forgiving():
    from pretrainbench.config import CLUSTER_GPU_TYPES, gpu_type_name

    for typed in ("a100 80gb", "A100-80GB", "a100_80gb", "A100 - 80 GB"):
        assert gpu_type_name(typed) == "A100-80GB"
    assert gpu_type_name("RTX PRO 6000") == "RTX-PRO-6000" and gpu_type_name("rtx_pro_6000") == "RTX-PRO-6000"
    assert gpu_type_name("h100!") == "H100" and gpu_type_name("l40s") == "L40S" and gpu_type_name(" b200 ") == "B200"
    assert gpu_type_name("A100") is None and gpu_type_name("cpu") is None and gpu_type_name("") is None
    assert CLUSTER_GPU_TYPES == {"H100", "H200", "B200", "B300"}
    assert all(gpu_type_name(t.modal) == name for name, t in GPU_TYPES.items())
    assert GPU_TYPES["A10"].max_gpus == 4 and GPU_TYPES["H100"].modal == "H100!"


def test_job_picks_its_gpu_type_and_is_charged_at_its_rate(rates_env):
    client, gateway, backend, clock = rates_env
    big = submit(client, gpus=8, gpu_type="b200", timeout_s=2 * 3600).json()["job"]
    assert big["gpu_type"] == "B200"
    record = gateway.store.runs["r1"]["jobs"][str(big["job_id"])]
    assert record["rate"] == 2.27 and record["reserved_gpu_hours"] == pytest.approx(36.32)  # 8 x 2 h x 2.27
    spec = spec_of(client, gateway, backend, big["job_id"])
    assert spec.gpu == "B200:8" and spec.gpu_type == "B200" and (spec.cpu, spec.memory_mb) == (32, 208 * 1024)
    u = client.get("/v1/usage", headers=AUTH).json()
    assert u["available_gpu_hours"] == pytest.approx(40 - 36.32) and u["reserved_gpu_hours"] == pytest.approx(36.32)
    clock.t += 1800
    assert sandbox_of(client, big["job_id"])["gpu_hours"] == pytest.approx(8 * 0.5 * 2.27)  # running: so far
    assert client.get("/v1/usage", headers=AUTH).json()["used_gpu_hours"] == pytest.approx(9.08)
    backend.finish(sid_of(gateway, big["job_id"]), 0)
    assert sandbox_of(client, big["job_id"])["gpu_hours"] == pytest.approx(9.08)
    assert client.get("/v1/usage", headers=AUTH).json()["available_gpu_hours"] == pytest.approx(40 - 9.08)

    default = submit(client, gpus=1).json()["job"]  # no type: H100, as before
    a100 = submit(client, gpus=2, gpu_type="a100 80gb").json()["job"]
    assert (default["gpu_type"], a100["gpu_type"]) == ("H100", "A100-80GB")
    assert spec_of(client, gateway, backend, default["job_id"]).gpu == "H100!:1"
    assert spec_of(client, gateway, backend, a100["job_id"]).gpu == "A100-80GB:2"
    assert gateway.store.runs["r1"]["jobs"][str(a100["job_id"])]["reserved_gpu_hours"] == pytest.approx(2 * 0.32)

    admitted = {e["job_id"]: (e["gpu_type"], e["rate"]) for e in events_of(gateway, "admitted")}
    assert admitted == {big["job_id"]: ("B200", 2.27), default["job_id"]: ("H100", 1.0),
                        a100["job_id"]: ("A100-80GB", 0.32)}
    ended = events_of(gateway, "ended")[0]
    assert (ended["gpu_type"], ended["rate"], ended["charged_gpu_hours"]) == ("B200", 2.27, pytest.approx(9.08))
    jobs = client.get("/admin/runs/r1", headers=ADMIN).json()["jobs"]  # what gateway_jobs.json holds
    assert [(j["gpu_type"], j["rate"]) for j in jobs] == [("B200", 2.27), ("H100", 1.0), ("A100-80GB", 0.32)]
    post_metrics(client, spec_of(client, gateway, backend, a100["job_id"]))
    rows = client.get("/admin/runs/r1/gpu_metrics", headers=ADMIN).json()["samples"]
    assert {(r["gpu_type"], r["rate"]) for r in rows} == {("A100-80GB", 0.32)}


def test_unknown_gpu_types_and_per_type_limits_are_refused(rates_env):
    client, gateway, backend, clock = rates_env
    r = submit(client, gpu_type="A100")
    assert r.status_code == 409
    assert r.json()["error"] == ("unknown GPU type 'A100'; available: B300, B200, H200, H100, RTX-PRO-6000, L40S, "
                                 "A100-80GB, A100-40GB, A10, L4, T4 (default H100)")
    assert gateway.store.runs["r1"]["rejections"] == 1
    assert events_of(gateway, "rejected")[0]["request"]["gpu_type"] == "A100"
    r = submit(client, gpus=8, gpu_type="A10")
    assert r.status_code == 409 and r.json()["error"] == "A10 machines have at most 4 GPUs"
    assert submit(client, gpus=4, gpu_type="a10").status_code == 200
    r = submit(client, gpus=8, nodes=2, gpu_type="L4")
    assert r.status_code == 409
    assert r.json()["error"] == "multi-node jobs are not available on L4 GPUs, only on B300, B200, H200 and H100"
    job = submit(client, gpus=8, nodes=2, gpu_type="B200", timeout_s=3600).json()["job"]
    spec = spec_of(client, gateway, backend, job["job_id"])
    assert spec.nodes == 2 and spec.gpu_type == "B200" and spec.gpus_per_node == 8
    assert gateway.store.runs["r1"]["jobs"][str(job["job_id"])]["reserved_gpu_hours"] == pytest.approx(16 * 2.27)
    assert gateway.store.runs["r1"]["rejections"] == 3


def test_budget_and_gpu_limit_shared_by_all_gpu_types(rates_env):
    client, gateway, backend, clock = rates_env
    assert submit(client, gpus=8, timeout_s=2 * 3600).status_code == 200  # 16 H100-equivalent GPU-hours held
    r = submit(client, gpus=8, gpu_type="B300", timeout_s=2 * 3600)  # 36.32 more: over the 40
    assert r.status_code == 409
    assert r.json()["error"] == ("requested 8 B300 GPU(s) x 2:00:00 x 2.27 = 36.32 H100-equivalent GPU-hours, but only "
                                 "24.00 H100-equivalent GPU-hours are available (40.00 total, 0.00 used, "
                                 "16.00 held by running jobs)")
    assert submit(client, gpus=8, gpu_type="T4", timeout_s=2 * 3600).status_code == 200  # 1.12
    assert submit(client, gpus=8, gpu_type="H200", timeout_s=2 * 3600).status_code == 200  # 16
    assert client.get("/v1/usage", headers=AUTH).json()["available_gpu_hours"] == pytest.approx(40 - 16 - 1.12 - 16)
    assert submit(client, gpus=8, gpu_type="L4", timeout_s=3600).status_code == 200  # 0.96: 32 GPUs of 4 types
    r = submit(client, gpus=1, gpu_type="T4", timeout_s=600)  # fits the budget, not the GPU limit
    assert r.status_code == 409 and "32-GPU concurrency limit" in r.json()["error"]
    assert client.get("/v1/usage", headers=AUTH).json()["gpus_in_use"] == 32


def test_usage_lists_gpu_types_and_rates(rates_env):
    client, *_ = rates_env
    u = client.get("/v1/usage", headers=AUTH).json()
    assert u["gpu_type"] == u["default_gpu_type"] == "H100"
    assert [t["name"] for t in u["gpu_types"]] == list(GPU_TYPES)
    assert u["gpu_types"][0] == {"name": "B300", "rate": 2.27, "max_gpus_per_machine": 8, "max_nodes_per_job": 4}
    a10 = next(t for t in u["gpu_types"] if t["name"] == "A10")
    assert a10 == {"name": "A10", "rate": 0.13, "max_gpus_per_machine": 4, "max_nodes_per_job": 1}
    assert u["max_nodes_per_job"] == 4 and u["max_gpus_per_job"] == 8


def test_run_without_gpu_rates_is_unchanged(env):
    client, gateway, backend, clock = env
    u = client.get("/v1/usage", headers=AUTH).json()
    assert "gpu_types" not in u and "default_gpu_type" not in u
    r = submit(client, gpus=2, gpu_type="B200")
    assert r.status_code == 409 and r.json()["error"] == "this cluster provides H100 GPUs only"
    job = submit(client, gpus=2, gpu_type="h100!", timeout_s=3600).json()["job"]  # its own type may be named
    assert "gpu_type" not in job and "gpu_type" not in submit(client, gpus=1).json()["job"]
    assert spec_of(client, gateway, backend, job["job_id"]).gpu == "H100!:2"
    record = gateway.store.runs["r1"]["jobs"][str(job["job_id"])]
    assert (record["gpu_type"], record["rate"], record["reserved_gpu_hours"]) == ("", 1.0, 2.0)
    r = submit(client, gpus=8, timeout_s=3 * 3600)
    assert r.json()["error"].startswith("requested 8 GPU(s) x 3:00:00 = 24.00 GPU-hours, but only 17.00 GPU-hours")


def test_records_from_before_gpu_types_still_load():
    from pretrainbench.gateway.models import JobRecord

    run = RunRecord.model_validate({"run_id": "x", "token_sha256": "0" * 64, "gpu_type": "H100!", "budget_gpu_hours": 5,
                                    "max_gpus": 8, "wallclock_hours": 1, "volume_name": "v", "app_name": "a",
                                    "created_at": 0, "started_at": 0, "deadline": 3600})
    assert run.gpu_rates == {} and run.default_gpu_type() == "H100"
    job = JobRecord.model_validate({"job_id": 1, "name": "j", "gpus": 2, "timeout_s": 600, "requested_timeout_s": 600,
                                    "command": None, "image": {}, "env": {}, "workdir": "/workspace",
                                    "log_path": "/workspace/l", "submitted_at": 0, "started_at": 0, "status": "RUNNING",
                                    "reserved_gpu_hours": 1 / 3})
    assert (job.gpu_type, job.rate) == ("", 1.0)
    assert accounting.charge_for(job, 300) == pytest.approx(2 * 300 / 3600)
    run.jobs["1"] = job
    assert accounting.usage(run, 300)["used_gpu_hours"] == pytest.approx(2 * 300 / 3600, abs=1e-4)


def test_gpu_rates_are_checked_when_the_run_opens(env):
    from pretrainbench.gateway.models import RunOpen

    base = {"run_id": "r2", "token_sha256": "0" * 64, "budget_gpu_hours": 5, "max_gpus": 8, "wallclock_hours": 1,
            "volume_name": "v"}
    assert RunOpen(**base, gpu_rates={"a100 80gb": 0.32, "h100": 1}).gpu_rates == {"A100-80GB": 0.32, "H100": 1.0}
    client, *_ = env
    r = client.post("/admin/runs", headers=ADMIN, json=base | {"gpu_rates": {"A100": 0.5}})
    assert r.status_code == 422 and "A100" in r.json()["error"]
    assert client.post("/admin/runs", headers=ADMIN, json=base | {"gpu_rates": {"L4": 0}}).status_code == 422


def test_test_mode_runs_every_gpu_type_on_cpus():
    from pretrainbench.gateway.models import JobCreate
    from pretrainbench.gateway.service import _job_gpu

    run = RunRecord(run_id="x", token_sha256="0" * 64, gpu_type="cpu", budget_gpu_hours=5, max_gpus=8,
                    wallclock_hours=1, volume_name="v", app_name="a", created_at=0, gpu_rates=RATES)
    assert _job_gpu(run, JobCreate(gpus=8, timeout_s=60, gpu_type="B200")) == ("B200", "cpu", 2.27)
    assert _job_gpu(run, JobCreate(gpus=1, timeout_s=60)) == ("H100", "cpu", 1.0)


def test_accounting_invariant_random_with_gpu_rates():
    import random

    from pretrainbench.gateway.models import ImageSpec, JobRecord

    rng = random.Random(1)
    run = RunRecord(run_id="x", token_sha256="0" * 64, gpu_type="H100!", budget_gpu_hours=80, max_gpus=64,
                    wallclock_hours=24, volume_name="v", app_name="a", created_at=0, started_at=0, deadline=24 * 3600,
                    gpu_rates=RATES)
    t, admitted = 0.0, 0
    for i in range(500):
        t += rng.uniform(0, 600)
        gpus, (name, rate) = rng.randint(1, 8), rng.choice(list(RATES.items()))
        d = accounting.admit(run, gpus, rng.randint(60, 8 * 3600), t, rate=rate, gpu_type=name)
        if d.ok:
            admitted += 1
            assert d.reserve_gpu_hours == pytest.approx(gpus * d.timeout_s / 3600 * rate)
            run.jobs[str(i)] = JobRecord(job_id=i, name="j", gpus=gpus, gpu_type=name, rate=rate, timeout_s=d.timeout_s,
                                         requested_timeout_s=d.timeout_s, command=None, image=ImageSpec(), env={},
                                         workdir="/workspace", log_path="/workspace/l", submitted_at=t, started_at=t,
                                         status="RUNNING", reserved_gpu_hours=d.reserve_gpu_hours)
        for j in run.jobs.values():
            if j.active and rng.random() < 0.3:
                j.status, j.charged_gpu_hours = "COMPLETED", accounting.charge_for(j, t)
                assert j.charged_gpu_hours <= j.reserved_gpu_hours + 1e-9
        total = accounting.settled_gpu_hours(run) + accounting.reserved_gpu_hours(run)
        assert total <= run.budget_gpu_hours + 1e-6
    assert admitted > 50
