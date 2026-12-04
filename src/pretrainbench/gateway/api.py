"""HTTP API in front of the Gateway service.

Agent routes (/v1/...) authenticate with the run's bearer token and can only see and
spend that run's allocation. Admin routes (/admin/...) take the operator token and are
used by the launcher. Every agent request is recorded in the run's event log.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
from collections.abc import Awaitable, Callable

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from pretrainbench.config import HOUSEKEEPING_INTERVAL_S, MAX_WAIT_S
from pretrainbench.gateway.models import ExecRequest, JobCreate, MetricsSample, NodeReport, RunOpen
from pretrainbench.gateway.service import Gateway, GatewayError, for_agent

log = logging.getLogger("gateway.api")


def create_app(gateway: Gateway, admin_token: str, housekeeping_interval_s: float | None = HOUSEKEEPING_INTERVAL_S,
               on_tick: Callable[[], Awaitable[None]] | None = None) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        task = None
        if housekeeping_interval_s:

            async def loop() -> None:
                while True:
                    await asyncio.sleep(housekeeping_interval_s)
                    try:
                        await gateway.housekeeping()
                        if on_tick:
                            await on_tick()
                    except Exception:  # noqa: BLE001
                        log.exception("housekeeping loop")

            task = asyncio.create_task(loop())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="GPU cluster", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError):
        return JSONResponse({"error": exc.message}, status_code=exc.status)

    @app.exception_handler(ValidationError)
    async def _validation_error(_: Request, exc: ValidationError):
        return JSONResponse({"error": _first_error(exc)}, status_code=422)

    async def run_id(authorization: str = Header(default="")) -> str:
        token = authorization.removeprefix("Bearer ").strip()
        if not token:
            raise GatewayError("missing token", 401)
        return await gateway.authenticate(token)

    def admin(x_admin_token: str = Header(default="")) -> None:
        if not admin_token or not hmac.compare_digest(x_admin_token, admin_token):
            raise GatewayError("forbidden", 403)

    async def body(request: Request) -> dict:
        try:
            data = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise GatewayError("request body must be JSON", 400) from exc
        if not isinstance(data, dict):
            raise GatewayError("request body must be a JSON object", 400)
        return data

    # ------------------------------------------------------------- agent

    @app.get("/v1/usage")
    async def usage(rid: str = Depends(run_id)):
        return await gateway.usage(rid)

    @app.post("/v1/start")
    async def start(rid: str = Depends(run_id)):
        run = await gateway.start(rid)
        return {"started_at": run.started_at, "deadline": run.deadline}

    @app.post("/v1/sync")
    async def sync(rid: str = Depends(run_id)):
        return await gateway.sync_agent(rid)

    @app.post("/v1/jobs")
    async def submit(request: Request, rid: str = Depends(run_id)):
        req = JobCreate.model_validate(await body(request))
        return await gateway.submit(rid, req)

    @app.get("/v1/jobs")
    async def list_jobs(all: bool = True, rid: str = Depends(run_id)):  # noqa: A002
        return {"jobs": await gateway.list_jobs(rid, include_finished=all)}

    @app.get("/v1/jobs/{ref}")
    async def get_job(ref: str, rid: str = Depends(run_id)):
        return await gateway.get_job(rid, ref)

    @app.post("/v1/jobs/{ref}/cancel")
    async def cancel(ref: str, rid: str = Depends(run_id)):
        return await gateway.cancel(rid, ref)

    @app.post("/v1/jobs/{ref}/wait")
    async def wait(ref: str, timeout: float = MAX_WAIT_S, rid: str = Depends(run_id)):
        return await gateway.wait(rid, ref, timeout)

    @app.get("/v1/jobs/{ref}/logs")
    async def logs(ref: str, offset: int = 0, max_bytes: int = 1 << 20, rid: str = Depends(run_id)):
        return await gateway.logs(rid, ref, offset, max(1, min(max_bytes, 8 << 20)))

    @app.post("/v1/started/{rid}/{job_id}")
    async def started(rid: str, job_id: int, node: int = 0, attempt: str = "", x_start_token: str = Header(default="")):
        return {"run": await gateway.mark_started(rid, job_id, x_start_token, node, attempt)}

    @app.post("/v1/metrics/{rid}/{job_id}")
    async def add_metrics(rid: str, job_id: int, request: Request, x_job_token: str = Header(default="")):
        sample = MetricsSample.model_validate(await body(request))
        return {"kept": await gateway.add_metrics(rid, job_id, x_job_token, sample)}

    @app.post("/v1/node/{rid}")
    async def node_report(rid: str, request: Request, x_node_token: str = Header(default="")):
        return await gateway.node_report(rid, x_node_token, NodeReport.model_validate(await body(request)))

    @app.post("/v1/jobs/{ref}/exec")
    async def exec_(ref: str, request: Request, rid: str = Depends(run_id)):
        req = ExecRequest.model_validate(await body(request))
        stream = await gateway.exec(rid, ref, req)

        async def ndjson():
            try:
                async for item in stream:
                    yield json.dumps(item) + "\n"
            except Exception as exc:  # noqa: BLE001
                log.warning("exec failed for %s/%s: %s: %s", rid, ref, type(exc).__name__, exc)
                yield json.dumps({"error": for_agent(f"{type(exc).__name__}: {exc}", rid)}) + "\n"

        return StreamingResponse(ndjson(), media_type="application/x-ndjson")

    # ------------------------------------------------------------- admin

    @app.post("/admin/runs", dependencies=[Depends(admin)])
    async def open_run(request: Request):
        run = await gateway.open_run(RunOpen.model_validate(await body(request)))
        return {"run_id": run.run_id, "app_name": run.app_name}

    @app.post("/admin/runs/{rid}/start", dependencies=[Depends(admin)])
    async def admin_start(rid: str):
        run = await gateway.admin_start(rid)
        return {"started_at": run.started_at, "deadline": run.deadline}

    @app.post("/admin/runs/{rid}/finish", dependencies=[Depends(admin)])
    async def finish(rid: str):
        return await gateway.finish(rid)

    @app.post("/admin/runs/{rid}/close", dependencies=[Depends(admin)])
    async def close_run(rid: str):
        return await gateway.close_run(rid)

    @app.get("/admin/runs/{rid}", dependencies=[Depends(admin)])
    async def report(rid: str):
        await gateway.refresh(rid)
        return await gateway.report(rid)

    @app.get("/admin/runs/{rid}/events", dependencies=[Depends(admin)])
    async def events(rid: str):
        return {"events": await gateway.events(rid)}

    @app.get("/admin/runs/{rid}/gpu_metrics", dependencies=[Depends(admin)])
    async def gpu_metrics(rid: str):
        return {"samples": await gateway.gpu_metrics(rid)}

    @app.post("/admin/housekeeping", dependencies=[Depends(admin)])
    async def housekeeping():
        await gateway.housekeeping()
        return {"ok": True}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    return app


def _first_error(exc: ValidationError) -> str:
    err = exc.errors()[0]
    where = ".".join(str(p) for p in err.get("loc", ()))
    return f"{where}: {err.get('msg')}" if where else str(err.get("msg"))
