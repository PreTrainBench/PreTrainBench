"""The agent-side client (the `gpu` command and the library it uses) against a live
local gateway server backed by the fake compute backend."""

import hashlib
import threading
import time

import pytest
import uvicorn

from pretrainbench.config import GPU_TYPES
from pretrainbench.gateway.api import create_app
from pretrainbench.gateway.backend import FakeBackend
from pretrainbench.gateway.models import RunOpen
from pretrainbench.gateway.service import Gateway
from pretrainbench.gateway.store import MemoryStore


@pytest.fixture(scope="module")
def server():
    backend, store = FakeBackend(), MemoryStore()
    gateway = Gateway(store, backend)
    app = create_app(gateway, admin_token="admin", housekeeping_interval_s=None)
    config = uvicorn.Config(app, host="127.0.0.1", port=18765, log_level="warning")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.05)
    import httpx

    for run_id, token, extra in (("c1", b"tok", {}),):
        r = httpx.post("http://127.0.0.1:18765/admin/runs", headers={"X-Admin-Token": "admin"}, json=RunOpen(
            run_id=run_id, token_sha256=hashlib.sha256(token).hexdigest(), budget_gpu_hours=10, max_gpus=8,
            wallclock_hours=5, volume_name="vol", **extra).model_dump())
        assert r.status_code == 200
    yield backend, store
    srv.should_exit = True


@pytest.fixture(autouse=True)
def env(monkeypatch, server):
    monkeypatch.setenv("CLUSTER_API_URL", "http://127.0.0.1:18765")
    monkeypatch.setenv("CLUSTER_TOKEN", "tok")
    import cluster._http

    cluster._http._client = None


def _sid(store, job_id, run_id="c1"):
    return store.runs[run_id]["jobs"][str(job_id)]["sandbox_id"]


def _as(monkeypatch, token):
    """Act as the agent of another run."""
    import cluster._http

    monkeypatch.setenv("CLUSTER_TOKEN", token)
    cluster._http._client = None


def test_python_api(server, capsys):
    import cluster

    backend, store = server
    sb = cluster.Job.create("python", "train.py", gpu=2, timeout="30m", name="train")
    assert sb.status == "RUNNING" and sb.info()["gpus"] == 2 and sb.info()["timeout_s"] == 1800
    assert cluster.Job.from_name("train").object_id == sb.object_id
    assert [s.object_id for s in cluster.Job.list()] == [sb.object_id]
    p = sb.exec("nvidia-smi")
    assert p.returncode == 0 and "nvidia-smi" in p.stdout.read()
    backend.files[("vol", sb.log_path)] = b"hello\n"
    assert sb.logs() == "hello\n"
    backend.finish(_sid(store, sb.object_id), 0)
    assert sb.wait() == 0 and sb.status == "COMPLETED"
    with pytest.raises(cluster.ClusterError, match="GPU-hours"):
        cluster.Job.create("x", gpu=8, timeout="2h")
    assert "GPUs in use: 0 / 8" in str(cluster.usage()) and "GPU-hours" not in str(cluster.usage())


def test_gpu_tool_and_budget(server, capsys):
    from cluster.gpu import main

    assert main(["start", "--gpus", "1", "--time", "10m", "--name", "probe2"]) == 0
    job_id = int(capsys.readouterr().out.strip())
    assert main(["exec", "probe2", "--", "echo", "hi"]) == 0
    assert "ran: echo hi" in capsys.readouterr().out
    assert main(["list"]) == 0 and "probe2" in capsys.readouterr().out
    assert main(["cancel", str(job_id)]) == 0 and "CANCELLED" in capsys.readouterr().out
    assert main(["budget"]) == 0
    out = capsys.readouterr().out
    assert "Time remaining" in out and "GPU-hours" not in out
    assert main(["run", "--gpus", "9", "--", "x"]) == 1
    assert "error" in capsys.readouterr().err


def test_jobs_are_started_after_committing_the_workspace(monkeypatch):
    """On Modal only `sync <mount>` commits writes for a new job to see; os.sync() does not."""
    from cluster import _http

    calls = []
    monkeypatch.setattr(_http.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    _http.sync_workspace()
    assert calls == [["sync", "/workspace"]]


def test_no_gpu_hour_budget_shows_time_only(capsys, monkeypatch):
    """With no GPU-hour budget, budget.sh, `gpu budget`, `gpu --help` and usage() show no GPU-hours."""
    from cluster import Usage
    from cluster.budget import report
    from cluster.gpu import main

    u = {"time_remaining_s": 3600, "time_limit_s": 7200, "available_gpu_hours": 380, "budget_gpu_hours": 380,
         "gpu_type": "H100", "used_gpu_hours": 4, "reserved_gpu_hours": 1, "gpus_in_use": 2, "max_concurrent_gpus": 16,
         "max_gpus_per_job": 8, "max_nodes_per_job": 2, "gpu_hour_budget": False}
    assert report(u) == ("Time remaining: 1h 00m (of 2h 00m)\n"
                         "GPUs in use: 2 of 16 (up to 8 per machine, 2 machines per job)")
    assert "GPU-hours" not in str(Usage(u)) and "GPUs in use: 2 / 16" in str(Usage(u))
    with pytest.raises(SystemExit):
        main(["--help"])
    help_ = capsys.readouterr().out
    assert "time left" in help_ and "GPU-hours" not in help_ and "--image" not in help_
    with pytest.raises(SystemExit):
        main(["run", "--type", "B200", "--", "x"])
    assert "unrecognized arguments: --type" in capsys.readouterr().err
