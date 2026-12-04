"""Modal deployment of one run's gateway (the launcher deploys and stops it).

    GATEWAY_APP=gpu-cluster-<run id> modal deploy -m pretrainbench.gateway.app

`api`: the HTTP API, one container that stays up while this app is deployed, i.e. for its
run. Besides serving requests it runs housekeeping every few seconds and, once a minute,
the sweep (sweep.py): what the launcher would do if it died. It closes an abandoned run,
terminates a leftover agent machine, and stops this whole app an hour after the run closed.
Budget overruns are impossible regardless, because every GPU job carries a Modal-enforced
time limit that fits inside its reservation.
"""

from __future__ import annotations

import os
import time

import modal

from pretrainbench.config import GATEWAY_ADMIN_SECRET, gateway_app_name, gateway_state_dict

# One gateway per run: the launcher deploys this module with GATEWAY_APP=gpu-cluster-<run id>.
# The name is baked into the image so the deployed containers use the same app and state.
APP_NAME = gateway_app_name()
GATEWAY_STATE_DICT = gateway_state_dict(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi>=0.115", "pydantic>=2.7")
    .env({"GATEWAY_APP": APP_NAME})
    .add_local_python_source("pretrainbench")
)
app = modal.App(APP_NAME, image=image)


@app.function(
    secrets=[modal.Secret.from_name(GATEWAY_ADMIN_SECRET)],
    min_containers=1,  # up for the run; the app is stopped after it (by the launcher or itself)
    max_containers=1,
    cpu=0.5,
    memory=1024,
    timeout=24 * 3600,
)
@modal.concurrent(max_inputs=256)
@modal.asgi_app()
def api():
    from pretrainbench.gateway.api import create_app
    from pretrainbench.gateway.backend import ModalBackend
    from pretrainbench.gateway.service import Gateway
    from pretrainbench.gateway.store import ModalDictStore

    gateway = Gateway(ModalDictStore(GATEWAY_STATE_DICT), ModalBackend())
    return create_app(gateway, admin_token=os.environ["ADMIN_TOKEN"], on_tick=sweeper(gateway))


SWEEP_INTERVAL_S = 60


def sweeper(gateway):
    """The once-a-minute sweep, run from the API's housekeeping loop."""
    import asyncio

    from pretrainbench.gateway import agent_machine
    from pretrainbench.gateway.sweep import plan_sweep, should_retire

    d = modal.Dict.from_name(GATEWAY_STATE_DICT, create_if_missing=True)
    last = 0.0

    async def sweep() -> None:
        nonlocal last
        now = time.time()
        if now - last < SWEEP_INTERVAL_S:
            return
        last = now
        run_ids = set(await d.get.aio("open", default=[])) | set(await d.get.aio("recently_closed", default=[]))
        runs = {r: raw for r in run_ids if (raw := await d.get.aio(f"run:{r}"))}
        plan = plan_sweep(runs, now)
        for run_id in plan.close_runs:  # its launcher died: settle and close it
            await gateway.close_run(run_id)
        if plan.kill_agent_machines:
            await asyncio.to_thread(kill_agent_machines, plan.kill_agent_machines, runs)
        first_seen = await d.get.aio("first_seen")
        if first_seen is None:
            await d.put.aio("first_seen", now)
        elif should_retire(runs, now, first_seen):
            if not await asyncio.to_thread(lambda: any(agent_machine.alive(r, raw.get("agent_app", "__harbor__")) for r, raw in runs.items())):
                for raw in runs.values():
                    await asyncio.to_thread(stop_app, raw["app_name"])
                await asyncio.to_thread(stop_app, APP_NAME)  # ends this container too

    return sweep


def kill_agent_machines(run_ids: list[str], runs: dict[str, dict]) -> None:
    """The agent's own machine (created by Harbor) if it outlives the run, e.g. because the
    process driving Harbor died: its session files are saved to the run's volume first."""
    from pretrainbench.gateway import agent_machine

    for run_id in run_ids:
        try:
            agent_machine.retire(run_id, runs[run_id].get("agent_app", "__harbor__"))
        except Exception:  # noqa: BLE001 - retried next minute
            continue


def stop_app(name: str) -> None:
    """Stop a deployed app and its containers, the call `modal app stop` makes (the CLI
    itself is not installed in containers)."""
    import asyncio

    from modal.client import _Client
    from modal_proto import api_pb2

    try:
        app_id = modal.App.lookup(name).app_id
    except Exception:  # noqa: BLE001 - never deployed or already stopped
        return

    async def stop() -> None:
        client = await _Client.from_env()
        await client.stub.AppStop(api_pb2.AppStopRequest(app_id=app_id, source=api_pb2.APP_STOP_SOURCE_PYTHON_CLIENT))

    asyncio.run(stop())
