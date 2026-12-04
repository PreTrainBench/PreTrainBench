"""Gateway logic: admits jobs against a run's budget, launches them on the backend, tracks
their lifecycle and settles charges. Used by the HTTP API (api.py); no HTTP here.

All writes to a run happen under that run's lock inside this single process. Slow
backend calls (sandbox creation, polling) happen outside the lock.

Held machines (RunOpen.held_nodes > 0): the run's machines are asked for once, when the run is
opened, and kept until the agent has finished; every job runs on them, each on GPUs of its own,
several jobs to a machine. Nothing is created per job. Each machine reports about once a second
(node_report) and is answered with the jobs it should be running, taken from the run's record: it
starts the ones it has not started and stops the ones no longer listed, so nothing is lost if this
process restarts. A machine can refresh its view of /workspace only while nothing runs on it, so a
job that starts beside another one is told what it cannot see (JobRecord.workspace). If Modal
replaces the machines (preemption), they report under a new id and the jobs they were running are
settled as FAILED.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import re
import secrets
import time
from collections.abc import AsyncIterator, Callable

from pretrainbench.config import (
    CLUSTER_GPU_TYPES,
    GATEWAY_APP_PREFIX,
    GPU_TYPES,
    MAX_GPUS_PER_JOB,
    MAX_JOBS_PER_RUN,
    MAX_METRIC_SAMPLES_PER_RUN,
    MAX_WAIT_S,
    METRICS_INTERVAL_S,
    VOLUME_SCAN_INTERVAL_S,
    cluster_gpu,
    gpu_type_name,
    max_nodes,
)
from pretrainbench.gateway import accounting, metrics
from pretrainbench.gateway.backend import Backend, HoldSpec, SandboxSpec, install_and_run
from pretrainbench.gateway.models import (
    ExecRequest,
    JobCreate,
    JobRecord,
    MetricsSample,
    NodeReport,
    RunOpen,
    RunRecord,
    workspace_path,
)
from pretrainbench.gateway.store import Store

log = logging.getLogger("gateway")
TIME_LIMIT_GRACE_S = 60  # how long past its time limit a job may run before the gateway stops it

PENDING_GRACE_S = 30 * 60  # a create call that has not returned after this is treated as lost
STORAGE_CHECK_ON_SUBMIT_S = 30  # a new job is admitted only against a recent storage measurement
HOLD_RELEASE_GRACE_S = 120  # after the agent has finished, how long held machines get to stop their jobs
EXEC_ANSWER_GRACE_S = 90  # how long past its time limit an exec on a held machine is waited for


class GatewayError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Gateway:
    def __init__(self, store: Store, backend: Backend, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self.backend = backend
        self.clock = clock
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task] = set()
        self._inflight: set[tuple[str, int]] = set()  # (run, job) whose create() is running here
        self._metric_counts: dict[str, int] = {}  # samples stored per run (loaded from the store once)
        self._metric_keys: dict[str, set[str]] = {}  # slots stored per run since this container started
        self._execs: dict[str, dict] = {}  # exec commands on held machines whose output is being relayed

    # ---------------------------------------------------------------- helpers

    def lock(self, run_id: str) -> asyncio.Lock:
        return self._locks.setdefault(run_id, asyncio.Lock())

    async def _load(self, run_id: str) -> RunRecord:
        run = await self.store.get_run(run_id)
        if run is None:
            raise GatewayError("unknown run", 404)
        return run

    async def _event(self, run: RunRecord, kind: str, **data) -> None:
        """Append to the run's event log. Caller holds the lock and saves the run after."""
        run.event_seq += 1
        await self.store.append_event(run.run_id, run.event_seq, {"t": self.clock(), "kind": kind, **data})

    async def authenticate(self, token: str) -> str:
        run_id = await self.store.run_for_token(token_hash(token))
        if run_id is None:
            raise GatewayError("invalid token", 401)
        return run_id

    @staticmethod
    def find_job(run: RunRecord, ref: str) -> JobRecord:
        if ref in run.jobs:
            return run.jobs[ref]
        matches = [j for j in run.jobs.values() if j.name == ref]
        if not matches:
            raise GatewayError(f"no job {ref!r}", 404)
        return max(matches, key=lambda j: j.job_id)

    # ---------------------------------------------------------------- admin

    async def open_run(self, req: RunOpen) -> RunRecord:
        async with self.lock(req.run_id):
            if await self.store.get_run(req.run_id) is not None:
                raise GatewayError("run already exists", 409)
            run = RunRecord(
                **req.model_dump(),
                app_name=f"jobs-{req.run_id}",
                created_at=self.clock(),
            )
            await self._event(run, "open", **req.model_dump(exclude={"token_sha256"}))
            await self.store.put_run(run)
            if run.held_nodes:
                token = secrets.token_urlsafe(24)
                run.node_token_sha256 = token_hash(token)
                await self.store.put_run(run)  # before the machines can report
                run.hold_id = await self.backend.hold(HoldSpec(
                    app_name=run.app_name, nodes=run.held_nodes, token=token,
                    report_url=f"{await self.backend.self_url()}/v1/node/{run.run_id}"))
                await self._event(run, "hold", hold_id=run.hold_id, nodes=run.held_nodes,
                                  gpus_per_node=run.held_gpus_per_node)
                await self.store.put_run(run)
            return run

    async def start(self, run_id: str) -> RunRecord:
        """Start the wall-clock. Idempotent; also triggered by the first job request."""
        async with self.lock(run_id):
            run = await self._load(run_id)
            if run.started_at is None and not run.closed:
                self._start(run)
                await self._event(run, "start", deadline=run.deadline)
                await self.store.put_run(run)
            return run

    def _start(self, run: RunRecord) -> None:
        run.started_at = self.clock()
        run.deadline = run.started_at + run.wallclock_hours * 3600

    async def admin_start(self, run_id: str) -> RunRecord:
        """Called when the agent starts (Harbor plugin): the wall-clock starts now."""
        return await self.start(run_id)

    async def finish(self, run_id: str) -> dict:
        """Called when the agent exits: stop its jobs before scoring and refuse new ones."""
        async with self.lock(run_id):
            run = await self._load(run_id)
            if run.finished_at is None:
                run.finished_at = self.clock()
                for job in run.jobs.values():
                    if job.active and job.terminated_by is None:
                        job.terminated_by = "finish"
                await self._event(run, "finish")
                await self.store.put_run(run)
        await self._terminate_flagged(run_id)
        await self.refresh(run_id)
        return accounting.usage(await self._load(run_id), self.clock())

    async def close_run(self, run_id: str) -> dict:
        """End of run: stop everything still running, settle, and freeze the record."""
        async with self.lock(run_id):
            run = await self._load(run_id)
            if run.closed:
                return await self._report(run)
            for job in run.jobs.values():
                if job.active:
                    job.terminated_by = "close"
            await self.store.put_run(run)
        await self._terminate_flagged(run_id)
        await self.refresh(run_id)
        await self.scan_volume(run_id, force=True)
        async with self.lock(run_id):
            run = await self._load(run_id)
            now = self.clock()
            for job in run.jobs.values():  # anything the backend did not confirm
                if job.active:
                    self._finalize(run, job, None, now)
            run.closed_at = now
            await self._event(run, "close", usage=accounting.usage(run, now))
            await self.store.put_run(run)
        await self._release_hold(run_id)
        return await self._report(await self._load(run_id))

    async def report(self, run_id: str) -> dict:
        return await self._report(await self._load(run_id))

    async def _report(self, run: RunRecord) -> dict:
        now = self.clock()
        return {
            "run": run.model_dump(mode="json", exclude={"jobs", "token_sha256"}),
            "usage": accounting.usage(run, now),
            "jobs": [j.model_dump(mode="json") for j in sorted(run.jobs.values(), key=lambda j: j.job_id)],
        }

    async def events(self, run_id: str) -> list[dict]:
        return await self.store.events(run_id)

    # ---------------------------------------------------------------- agent API

    async def usage(self, run_id: str) -> dict:
        run = await self._load(run_id)
        u = accounting.usage(run, self.clock())
        if not run.gpu_hour_budget:  # the agent is shown time, GPUs in use and storage only
            for key in ("budget_gpu_hours", "used_gpu_hours", "reserved_gpu_hours", "available_gpu_hours",
                        "gpu_hour_budget", "gpu_type"):
                del u[key]
        return u

    async def submit(self, run_id: str, req: JobCreate) -> dict:
        await self.scan_volume(run_id, max_age_s=STORAGE_CHECK_ON_SUBMIT_S)
        async with self.lock(run_id):
            run = await self._load(run_id)
            if req.request_id:
                for job in run.jobs.values():
                    if job.request_id == req.request_id:
                        return {"job": job.public(self.clock()), "note": ""}
            if run.started_at is None and not run.closed:
                self._start(run)
                await self._event(run, "start", deadline=run.deadline, via="submit")
            now = self.clock()
            gpu = _job_gpu(run, req)
            if run.finished_at is not None:
                decision = accounting.Admission(False, message="no time left: new jobs cannot start")
            elif run.storage_exceeded:
                decision = accounting.Admission(False, message=(
                    f"storage limit exceeded: /workspace uses {_tb(run.volume_bytes)} of {_tb(run.storage_limit_bytes)}; "
                    "new jobs are refused until usage is back under the limit "
                    "(delete files under /workspace, then try again)"))
            elif len(run.jobs) >= MAX_JOBS_PER_RUN:
                decision = accounting.Admission(False, message="no more jobs can be started")
            elif isinstance(gpu, str):
                decision = accounting.Admission(False, message=gpu)
            elif (problem := _held_problem(run, req) if run.held_nodes else _multinode_problem(run, req, gpu[1])) is not None:
                decision = accounting.Admission(False, message=problem)
            else:
                decision = accounting.admit(run, req.gpus * req.nodes, req.timeout_s, now, rate=gpu[2], gpu_type=gpu[0])
            placement: dict[str, list[int]] = {}
            if decision.ok and run.held_nodes:
                placement = _place(run, req)
                if not placement:
                    decision = accounting.Admission(False, message=_no_room(run, req))
            if not decision.ok:
                run.rejections += 1
                await self._event(run, "rejected", request=req.model_dump(mode="json"), reason=decision.message)
                await self.store.put_run(run)
                raise GatewayError(decision.message, 409)

            gpu_type, modal_gpu, rate = gpu
            job_id = run.next_job_id
            run.next_job_id += 1
            name = req.name or f"job-{job_id}"
            try:
                log_path = workspace_path(
                    (req.log_path or f"jobs/{name}-{job_id}.log").replace("%j", str(job_id)).replace("%x", name)
                )
            except ValueError as exc:
                raise GatewayError(f"log_path: {exc}", 422) from None
            job = JobRecord(
                job_id=job_id,
                name=name,
                gpus=req.gpus,
                nodes=req.nodes,
                gpu_type=gpu_type,
                rate=rate,
                budgeted=run.gpu_hour_budget,
                timeout_s=decision.timeout_s,
                requested_timeout_s=req.timeout_s,
                command=req.command,
                image=req.image,
                env=req.env,
                workdir=req.workdir,
                log_path=log_path,
                request_id=req.request_id,
                submitted_at=now,
                reserved_gpu_hours=decision.reserve_gpu_hours,
                placement=placement,
            )
            if placement:  # a held machine starts it when it next reports (node_report)
                job.sandbox_id = f"held-{job_id}"
                run.jobs[str(job_id)] = job
                await self._event(run, "admitted", job_id=job_id, request=req.model_dump(mode="json"), gpu_type=gpu_type,
                                  rate=rate, timeout_s=decision.timeout_s, reserved_gpu_hours=decision.reserve_gpu_hours,
                                  placement=placement)
                await self.store.put_run(run)
                return {"job": job.public(now), "note": decision.message}
            start_token = secrets.token_urlsafe(24)
            job.start_token_sha256 = token_hash(start_token)
            start_url = metrics_url = ""
            if req.nodes > 1:
                start_url = f"{await self.backend.self_url()}/v1/started/{run_id}/{job_id}"
            try:
                metrics_url = f"{await self.backend.self_url()}/v1/metrics/{run_id}/{job_id}"
            except Exception as exc:  # noqa: BLE001 - the job runs without metrics
                log.warning("no metrics for %s/%s: %s", run_id, job_id, exc)
            run.jobs[str(job_id)] = job
            await self._event(run, "admitted", job_id=job_id, request=req.model_dump(mode="json"), gpu_type=gpu_type,
                              rate=rate, timeout_s=decision.timeout_s, reserved_gpu_hours=decision.reserve_gpu_hours)
            await self.store.put_run(run)
            spec = SandboxSpec(
                app_name=run.app_name,
                tags={"run": run.run_id, "job": str(job_id)},
                image=req.image,
                command=req.command,
                gpu=f"{modal_gpu}:{req.gpus}",
                cpu=run.cpu_per_gpu * req.gpus,  # per machine
                memory_mb=run.machine_memory_gb(req.gpus) * 1024,
                nodes=req.nodes,
                gpu_type=modal_gpu,
                gpus_per_node=req.gpus,
                timeout_s=decision.timeout_s,
                volume_name=run.volume_name,
                workdir=req.workdir,
                env=req.env,
                log_path=log_path,
                start_url=start_url,
                start_token=start_token,
                metrics_url=metrics_url,
            )
            public = job.public(now)
        self._inflight.add((run_id, job_id))
        self._spawn(self._launch(run_id, job_id, spec))
        return {"job": public, "note": decision.message}

    def _spawn(self, coro) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _launch(self, run_id: str, job_id: int, spec: SandboxSpec) -> None:
        try:
            sandbox_id = await self.backend.create(spec)
            error = None
        except Exception as exc:  # noqa: BLE001 - surfaced to the agent as the job's error
            sandbox_id, error = None, f"{type(exc).__name__}: {exc}"
            log.warning("create failed for %s/%s: %s", run_id, job_id, error)
        finally:
            self._inflight.discard((run_id, job_id))
        async with self.lock(run_id):
            run = await self._load(run_id)
            job = run.jobs[str(job_id)]
            now = self.clock()
            if sandbox_id is None and job.sandbox_id is None:
                job.status, job.error, job.ended_at = "ERROR", for_agent(error, run_id), now
                job.charged_gpu_hours = 0.0
                await self._event(run, "create_failed", job_id=job_id, error=error)
            else:
                job.sandbox_id = sandbox_id
                # Single-machine sandboxes are running once created; multi-node jobs wait to be
                # gang-scheduled and are marked running (and charged) once a machine reports in.
                if job.status == "PENDING" and not sandbox_id.startswith("fc-"):
                    job.status, job.started_at = "RUNNING", now
                await self._event(run, "created", job_id=job_id, sandbox_id=sandbox_id)
            # Cancelled, or the run closed, while the sandbox was being created.
            orphaned = sandbox_id is not None and (job.terminated_by is not None or not job.active)
            await self.store.put_run(run)
        if orphaned:
            await self.backend.terminate(sandbox_id)

    async def mark_started(self, run_id: str, job_id: int, token: str, node: int = 0, attempt: str = "") -> bool:
        """A multi-node job's machine reports that it is about to run the command (every
        machine does, before the job's code, with its node rank and an id new each time the
        machine starts). Returns whether it should run: False once the job was cancelled or the
        allocation ended, and False for a restart. Modal starts a multi-node job over on new
        machines when one of its machines is killed (seen for out-of-memory with retries=0;
        documented for preemption): a node reporting under a second attempt id is that restart.
        It would run the agent's command again from the beginning without the agent knowing, so
        the job is stopped instead (it ends FAILED, as any failed job) and the restart recorded
        (event "restarted", the job's restarts and flags)."""
        async with self.lock(run_id):
            run = await self._load(run_id)
            job = self._job_for_token(run, job_id, token)
            if job.nodes == 1:
                raise GatewayError("forbidden", 403)
            if not 0 <= node < job.nodes or not _ATTEMPT.fullmatch(attempt):
                raise GatewayError("bad start report", 400)
            first = job.node_attempts.setdefault(str(node), attempt)
            if attempt != first and not any(r["node"] == node and r["attempt"] == attempt for r in job.restarts):
                if len(job.restarts) < MAX_RESTARTS_RECORDED:  # bounded, records and events: the job's code holds the token
                    job.restarts.append({"node": node, "attempt": attempt, "at": self.clock()})
                    await self._event(run, "restarted", job_id=job_id, node=node, attempt=attempt)
                if "restarted_by_platform" not in job.flags:
                    job.flags.append("restarted_by_platform")
                if job.active and job.terminated_by is None:
                    job.terminated_by = "restarted"
            await self.store.put_run(run)
            if not job.active or job.terminated_by is not None:
                return False
            if job.status == "PENDING":
                job.status, job.started_at = "RUNNING", self.clock()
                await self._event(run, "started", job_id=job_id, sandbox_id=job.sandbox_id, via="machine")
                await self.store.put_run(run)
            return True

    @staticmethod
    def _job_for_token(run: RunRecord, job_id: int, token: str) -> JobRecord:
        job = run.jobs.get(str(job_id))
        if job is None or not job.start_token_sha256 or not hmac.compare_digest(
                token_hash(token), job.start_token_sha256):
            raise GatewayError("forbidden", 403)
        return job

    async def add_metrics(self, run_id: str, job_id: int, token: str, sample: MetricsSample) -> bool:
        """A job machine's GPU/host sample. Kept while the job is active, at most one per
        machine per half interval and MAX_METRIC_SAMPLES_PER_RUN per run; returns whether kept."""
        run = await self._load(run_id)
        job = self._job_for_token(run, job_id, token)
        if not job.active or sample.node >= job.nodes:
            return False
        now = self.clock()
        row = metrics.parse_sample(now, job_id, sample.node, sample.nvidia_smi, sample.loadavg, sample.meminfo,
                                   sample.stat)
        if not row["gpus"]:
            return False
        row |= {"gpu_type": job.gpu_type or None, "rate": job.rate}
        return await self._keep_metrics(run_id, job_id, sample.node, row, now)

    async def _keep_metrics(self, run_id: str, job_id: int, node: int, row: dict, now: float) -> bool:
        if run_id not in self._metric_counts:
            self._metric_counts[run_id] = await self.store.metrics_count(run_id)
        slot = int(now // (METRICS_INTERVAL_S / 2))  # a machine re-sending within a slot overwrites
        key = f"{job_id:06d}-{node:02d}-{slot:010d}"
        seen = self._metric_keys.setdefault(run_id, set())
        if key not in seen:  # only new slots count, so one job re-sending cannot use up the run's allowance
            if self._metric_counts[run_id] >= MAX_METRIC_SAMPLES_PER_RUN:
                return False
            seen.add(key)
            self._metric_counts[run_id] += 1
        await self.store.put_metrics(run_id, key, row)
        return True

    async def gpu_metrics(self, run_id: str) -> list[dict]:
        await self._load(run_id)
        return metrics.flatten(await self.store.metrics(run_id))

    async def list_jobs(self, run_id: str, include_finished: bool = True) -> list[dict]:
        await self.refresh(run_id)
        run = await self._load(run_id)
        now = self.clock()
        jobs = sorted(run.jobs.values(), key=lambda j: j.job_id)
        return [j.public(now) for j in jobs if include_finished or j.active]

    async def get_job(self, run_id: str, ref: str) -> dict:
        await self.refresh(run_id)
        run = await self._load(run_id)
        return self.find_job(run, ref).public(self.clock())

    async def cancel(self, run_id: str, ref: str) -> dict:
        async with self.lock(run_id):
            run = await self._load(run_id)
            job = self.find_job(run, ref)
            if job.active and job.terminated_by is None:
                job.terminated_by = "user"
                await self._event(run, "cancel", job_id=job.job_id)
                await self.store.put_run(run)
        await self._terminate_flagged(run_id)
        await self.refresh(run_id)
        return await self.get_job(run_id, str(job.job_id))

    async def wait(self, run_id: str, ref: str, timeout_s: float) -> dict:
        """Block until the job ends or `timeout_s` passes (capped for long-polling)."""
        timeout_s = max(0.0, min(timeout_s, MAX_WAIT_S))
        job = self.find_job(await self._load(run_id), ref)
        deadline = self.clock() + timeout_s
        while job.active:
            remaining = deadline - self.clock()
            if remaining <= 0:
                break
            if job.sandbox_id is None or job.held:
                await asyncio.sleep(min(1.0, remaining))
            elif await self.backend.wait(job.sandbox_id, remaining) is None:
                break
            await self.refresh(run_id)
            job = self.find_job(await self._load(run_id), str(job.job_id))
        return job.public(self.clock())

    async def exec(self, run_id: str, ref: str, req: ExecRequest) -> AsyncIterator[dict]:
        async with self.lock(run_id):
            run = await self._load(run_id)
            job = self.find_job(run, ref)
            command = req.command if isinstance(req.command, str) else _shell_join(req.command)
            await self._event(run, "exec", job_id=job.job_id, command=command, timeout_s=req.timeout_s)
            await self.store.put_run(run)
        if job.nodes > 1:
            raise GatewayError("exec is not available for multi-node jobs; use logs", 409)
        if job.status != "RUNNING" or job.sandbox_id is None:
            raise GatewayError(f"job {job.job_id} is {job.status}; exec needs a running job", 409)
        if job.held:
            return self._held_exec(run_id, job, command, req)
        return self.backend.exec(job.sandbox_id, command, req.timeout_s, req.workdir)

    async def logs(self, run_id: str, ref: str, offset: int, max_bytes: int) -> dict:
        run = await self._load(run_id)
        job = self.find_job(run, ref)
        data, size = await self.backend.read_range(run.volume_name, job.log_path, offset, max_bytes)
        start = max(0, size + offset) if offset < 0 else min(offset, size)
        if job.active and b"\0" in data:
            # A running job's log can be read where the volume has reserved space but not yet
            # written it, which reads as NUL bytes: stop there, so the next read gets the real text.
            data = data[: data.index(b"\0")]
        return {
            "job_id": job.job_id,
            "log_path": job.log_path,
            "offset": start,
            "next_offset": start + len(data),
            "size": size,
            "data": data.decode("utf-8", errors="replace"),
            "status": job.status,
        }

    # ---------------------------------------------------------------- held machines

    async def node_report(self, run_id: str, token: str, report: NodeReport) -> dict:
        """A held machine's report, answered with what it should be running (see the module
        docstring). The token is the run's machine token, which the job's code on the machine can
        read: with it a job could misreport jobs of its own run, which changes nothing it is
        charged or limited by (held machines have no GPU-hour budget)."""
        async with self.lock(run_id):
            run = await self._load(run_id)
            if not run.node_token_sha256 or not hmac.compare_digest(token_hash(token), run.node_token_sha256):
                raise GatewayError("forbidden", 403)
            if report.node >= run.held_nodes:
                raise GatewayError("bad machine report", 400)
            rank, now, changed = str(report.node), self.clock(), False
            node = run.nodes.get(rank)
            if node is None or node["attempt"] != report.attempt:
                await self._event(run, "node_up" if node is None else "node_restarted", node=report.node,
                                  attempt=report.attempt, ips=report.ips)
                node = run.nodes[rank] = {"attempt": report.attempt, "first_seen": now}
                changed = True
            if (node.get("ips"), node.get("refreshed_at")) != (report.ips, report.refreshed_at):
                node["ips"], node["refreshed_at"] = report.ips, report.refreshed_at
                changed = True
            for key, job in run.jobs.items():
                if not job.active or rank not in job.placement:
                    continue
                started = job.node_started.get(rank)
                if started is not None and started != report.attempt:
                    # Modal replaced the machine under the job (preemption): its processes are gone.
                    job.flags.append("machines_restarted")
                    job.terminated_by = job.terminated_by or "restarted"
                    await self._end_held(run, job, None, now)
                    changed = True
                    continue
                if key in report.started and started is None and job.terminated_by is None:
                    w = report.started[key]
                    job.node_started[rank] = report.attempt
                    job.workspace[rank] = {
                        "refreshed": bool(w.get("refreshed")), "as_of": float(w.get("as_of") or 0),
                        "reason": for_agent(str(w.get("reason") or "")[:300], run_id),
                        "jobs": [int(j) for j in (w.get("jobs") or [])[:64] if str(j).isdigit()]}
                    if len(job.node_started) == len(job.placement) and job.status == "PENDING":
                        job.status, job.started_at = "RUNNING", now
                        await self._event(run, "started", job_id=job.job_id, sandbox_id=job.sandbox_id, via="machine",
                                          workspace=job.workspace)
                    changed = True
                if key in report.exited and rank in job.node_started and rank not in job.node_rc:
                    job.node_rc[rank] = int(report.exited[key])
                    changed = True
            changed |= await self._settle_held(run)
            if changed:
                await self.store.put_run(run)
            orders = self._orders(run, rank, report)
        for item in report.exec:  # output of exec commands, to whoever is reading it
            waiting = self._execs.get(str(item.get("id")))
            if waiting is not None and waiting["rank"] == rank:
                waiting["queue"].put_nowait({k: v for k, v in item.items() if k in ("stream", "data", "returncode")})
        if report.metrics is not None:
            await self._node_metrics(run, report)
        return orders

    async def _settle_held(self, run: RunRecord) -> bool:
        """Settle the held jobs that have ended; returns whether any did."""
        ended = False
        for job in run.jobs.values():
            if job.active and job.held and (rc := _held_result(job)) is not None:
                await self._end_held(run, job, rc, self.clock())
                ended = True
        if ended:
            self._spawn(self._sync_quietly(run.run_id))
        return ended

    async def _end_held(self, run: RunRecord, job: JobRecord, rc: int | None, now: float) -> None:
        self._finalize(run, job, rc, now)
        await self._event(run, "ended", job_id=job.job_id, status=job.status, returncode=rc, gpu_type=job.gpu_type,
                          rate=job.rate, charged_gpu_hours=job.charged_gpu_hours, node_rc=job.node_rc)

    def _orders(self, run: RunRecord, rank: str, report: NodeReport) -> dict:
        """What the machine should be running now: its part of every job that is active, not being
        stopped and not ended there, and the exec commands waiting for it."""
        jobs = []
        for job in run.jobs.values():
            if job.active and rank in job.placement and job.terminated_by is None and rank not in job.node_rc:
                jobs.append({
                    "job_id": job.job_id, "gpus": job.placement[rank], "timeout_s": job.timeout_s,
                    "command": None if job.command is None else install_and_run(job.image, job.command),
                    "env": job.env, "workdir": job.workdir, "log_path": job.log_path,
                    "nodes": sorted(int(r) for r in job.placement)})
        mine = {i: e for i, e in self._execs.items() if e["rank"] == rank and e["run_id"] == run.run_id}
        return {"jobs": jobs, "exec_ids": sorted(mine),
                "execs": [e["spec"] | {"id": i} for i, e in mine.items() if i not in report.exec_ids]}

    async def _held_exec(self, run_id: str, job: JobRecord, command: str, req: ExecRequest) -> AsyncIterator[dict]:
        rank = next(iter(job.placement))
        exec_id = secrets.token_hex(8)
        queue: asyncio.Queue = asyncio.Queue()
        self._execs[exec_id] = {"rank": rank, "run_id": run_id, "queue": queue,
                                "spec": {"job_id": job.job_id, "command": command, "timeout_s": req.timeout_s,
                                         "workdir": req.workdir, "gpus": job.placement[rank]}}
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), req.timeout_s + EXEC_ANSWER_GRACE_S)
                except asyncio.TimeoutError:
                    raise RuntimeError("the job's machine did not answer") from None
                yield item
                if "returncode" in item:
                    return
        finally:
            self._execs.pop(exec_id, None)  # the machine stops a command that is no longer listed

    async def _node_metrics(self, run: RunRecord, report: NodeReport) -> None:
        """A held machine's GPU/host sample: one per machine, each GPU marked with the job that
        has it (0: none)."""
        sample, now = report.metrics, self.clock()
        row = metrics.parse_sample(now, 0, report.node, sample.nvidia_smi, sample.loadavg, sample.meminfo, sample.stat)
        if not row["gpus"]:
            return
        owner = {g: j.job_id for j in run.jobs.values() if j.active for g in j.placement.get(str(report.node), [])}
        for g in row["gpus"]:
            g["job_id"] = owner.get(g["gpu"], 0)
        row |= {"gpu_type": None, "rate": 1.0}
        await self._keep_metrics(run.run_id, 0, report.node, row, now)

    async def _release_hold(self, run_id: str) -> None:
        run = await self._load(run_id)
        if not run.hold_id or run.hold_released_at is not None:
            return
        try:
            await self.backend.release(run.hold_id)
        except Exception as exc:  # noqa: BLE001 - retried by housekeeping; stopping the run's app ends them too
            log.warning("releasing the machines of %s failed: %s", run_id, exc)
            return
        async with self.lock(run_id):
            run = await self._load(run_id)
            run.hold_released_at = self.clock()
            await self._event(run, "hold_released", hold_id=run.hold_id)
            await self.store.put_run(run)

    # ---------------------------------------------------------------- lifecycle

    async def _terminate_flagged(self, run_id: str) -> None:
        """Ask the backend to stop every active job flagged for termination. A job stays active,
        holding its reservation and its place in the concurrency count, until the backend has
        accepted the terminate and reports it gone (refresh): a failed terminate leaves the
        GPUs running, so it is retried on every later call (housekeeping, finish, cancel)."""
        run = await self._load(run_id)
        confirmed: list[str] = []
        for key, job in run.jobs.items():
            if job.active and job.terminated_by and job.sandbox_id and not job.held:
                try:
                    await self.backend.terminate(job.sandbox_id)
                    confirmed.append(key)
                except Exception as exc:  # noqa: BLE001
                    log.warning("terminate %s (job %s) failed, will retry: %s", job.sandbox_id, job.job_id, exc)
        if confirmed:
            async with self.lock(run_id):
                run = await self._load(run_id)
                for key in confirmed:
                    run.jobs[key].terminate_confirmed = True
                await self.store.put_run(run)
        if any(j.active and j.terminated_by and j.held for j in run.jobs.values()):
            # Held machines stop a job when it is no longer among the ones they are told to run;
            # one that no machine has started is settled here.
            async with self.lock(run_id):
                run = await self._load(run_id)
                if await self._settle_held(run):
                    await self.store.put_run(run)

    def _finalize(self, run: RunRecord, job: JobRecord, returncode: int | None, now: float) -> None:
        job.ended_at = now
        job.returncode = returncode
        job.charged_gpu_hours = accounting.charge_for(job, now)
        if job.nodes > 1 and job.started_at is None and returncode == 0:
            # Every machine exits non-zero unless the gateway let it run, so a success with no
            # recorded start is inconsistent (a faked start report, or a bug here): charged its
            # whole reservation, the most it can have used, and flagged for inspection.
            job.charged_gpu_hours = job.reserved_gpu_hours
            job.flags.append("ran_without_start_report")
        elapsed = now - (job.started_at or now)
        if job.terminated_by in ("user", "close", "finish"):
            job.status = "CANCELLED"
        elif job.terminated_by == "deadline":
            job.status = "DEADLINE"
        elif job.terminated_by == "restarted":
            job.status = "FAILED"
        elif returncode == 0:
            job.status = "COMPLETED"
        elif elapsed >= job.timeout_s - 5:
            job.status = "TIMEOUT"
        else:
            job.status = "FAILED"
            if returncode in (137, 143, -9, -15, None):
                # Killed by a signal we did not send: preemption, out-of-memory, or the job's own
                # kill. Modal's result record (end_detail) is kept; the agent sees the exit code.
                job.flags.append("killed_externally")

    async def refresh(self, run_id: str) -> None:
        """Poll active jobs and settle the ones that ended. A multi-node job still PENDING has
        not reported a start (see mark_started); if it ends anyway (e.g. failed while starting),
        it is settled uncharged."""
        run = await self._load(run_id)
        results: dict[str, int | None] = {}
        for key, job in run.jobs.items():
            if not job.active or not job.sandbox_id or job.held:  # held: settled by node_report
                continue
            try:
                if job.status == "PENDING" and job.terminated_by:
                    results[key] = 137  # cancelled before it ever ran
                    continue
                rc = await self.backend.poll(job.sandbox_id)
                if rc is None and job.terminate_confirmed and job.sandbox_id.startswith("fc-"):
                    # A cancelled multi-node job ends at the (accepted) cancel: Modal does not
                    # report a result for it. Until the cancel is accepted it keeps running.
                    rc = 137
                if rc is not None:
                    results[key] = rc
            except Exception as exc:  # noqa: BLE001
                log.warning("poll %s failed: %s", job.sandbox_id, exc)
        if not results:
            return
        async with self.lock(run_id):
            run = await self._load(run_id)
            now = self.clock()
            for key, rc in results.items():
                job = run.jobs[key]
                if job.active:
                    job.end_detail = self.backend.end_detail(job.sandbox_id)
                    self._finalize(run, job, rc, now)
                    await self._event(run, "ended", job_id=job.job_id, status=job.status, returncode=rc,
                                      gpu_type=job.gpu_type, rate=job.rate, charged_gpu_hours=job.charged_gpu_hours,
                                      end_detail=job.end_detail)
            await self.store.put_run(run)
        if results:
            self._spawn(self._sync_quietly(run_id))

    async def _sync_quietly(self, run_id: str) -> None:
        try:
            await self.sync_agent(run_id)
        except Exception as exc:  # noqa: BLE001
            log.warning("sync after job end failed for %s: %s", run_id, exc)

    async def enforce(self, run_id: str) -> None:
        """Deadline teardown; adopt sandboxes whose create() result was lost (e.g. after a
        restart); fail creates that never produced a sandbox; kill sandboxes we did not create."""
        run = await self._load(run_id)
        now = self.clock()
        if run.deadline is not None and now >= run.deadline and any(j.active for j in run.jobs.values()):
            async with self.lock(run_id):
                run = await self._load(run_id)
                for job in run.jobs.values():
                    if job.active and job.terminated_by is None:
                        job.terminated_by = "deadline"
                await self._event(run, "deadline")
                await self.store.put_run(run)
            await self._terminate_flagged(run_id)
        # Modal stops a job at its time limit; this is the gateway's own backstop for a job still
        # running a minute after it (e.g. a preempted multi-node job restarted with a fresh limit).
        def overdue(job: JobRecord) -> bool:
            return bool(job.active and job.terminated_by is None and job.started_at
                        and now > job.started_at + job.timeout_s + TIME_LIMIT_GRACE_S)
        if any(overdue(j) for j in run.jobs.values()):
            async with self.lock(run_id):
                run = await self._load(run_id)
                for job in run.jobs.values():
                    if overdue(job):
                        job.terminated_by = "time_limit"
                        await self._event(run, "time_limit", job_id=job.job_id)
                await self.store.put_run(run)
            await self._terminate_flagged(run_id)
        listed = await self.backend.list_sandboxes(run.app_name)
        to_kill: list[str] = []
        async with self.lock(run_id):  # decide against the current record, not a stale snapshot
            run = await self._load(run_id)
            now = self.clock()
            known = {j.sandbox_id for j in run.jobs.values() if j.sandbox_id}
            for sandbox_id, tags in listed:
                if sandbox_id in known:
                    continue
                job = run.jobs.get(tags.get("job", ""))
                if job is not None and job.sandbox_id is None and job.status == "PENDING":
                    if (run_id, job.job_id) in self._inflight:
                        continue  # its create() is still returning
                    # When it started is unknown; it cannot have started before it was admitted,
                    # so charge from then rather than refund time it may have used.
                    job.sandbox_id, job.status, job.started_at = sandbox_id, "RUNNING", job.submitted_at
                    job.flags.append("adopted")
                    await self._event(run, "adopted", job_id=job.job_id, sandbox_id=sandbox_id)
                    continue
                to_kill.append(sandbox_id)
                await self._event(run, "orphan_killed", sandbox_id=sandbox_id, tags=tags)
            for job in run.jobs.values():
                if (job.status == "PENDING" and job.sandbox_id is None and (run_id, job.job_id) not in self._inflight
                        and now - job.submitted_at > PENDING_GRACE_S):
                    job.status, job.error, job.ended_at = "ERROR", "the job could not be started", now
                    await self._event(run, "create_lost", job_id=job.job_id)
            await self.store.put_run(run)
        for sandbox_id in to_kill:
            try:
                await self.backend.terminate(sandbox_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("terminate orphan %s failed: %s", sandbox_id, exc)
        await self._terminate_flagged(run_id)  # adopted jobs that were cancelled while pending

    async def scan_volume(self, run_id: str, force: bool = False, max_age_s: float = VOLUME_SCAN_INTERVAL_S) -> None:
        run = await self._load(run_id)
        now = self.clock()
        if not force and run.volume_bytes_at is not None and now - run.volume_bytes_at < max_age_s:
            return
        try:
            size = await self.backend.volume_bytes(run.volume_name)
        except Exception as exc:  # noqa: BLE001
            log.warning("volume scan failed for %s: %s", run_id, exc)
            return
        async with self.lock(run_id):
            run = await self._load(run_id)
            run.volume_bytes, run.volume_bytes_at = size, now
            run.volume_bytes_peak = max(run.volume_bytes_peak, size)
            await self._event(run, "volume", bytes=size)
            over = run.storage_limit_bytes is not None and size > run.storage_limit_bytes
            if over and not run.storage_exceeded:
                # Storage limit: new jobs are refused until usage is back under the limit; running
                # jobs continue. (Modal volumes have no quotas, so writes cannot be blocked.)
                await self._event(run, "storage_exceeded", bytes=size, limit=run.storage_limit_bytes)
            elif not over and run.storage_exceeded:
                await self._event(run, "storage_ok", bytes=size)
            run.storage_exceeded = over
            await self.store.put_run(run)

    async def sync_agent(self, run_id: str) -> dict:
        """Refresh the agent machine's view of the shared volume."""
        run = await self._load(run_id)
        if run.closed or run.finished_at is not None:
            return {"synced": False, "reason": "no time left"}
        results = await self.backend.reload_tagged(run.agent_app, {"alloc": run.run_id})
        errors = [e for _, e in results if e]
        ok = bool(results) and not errors
        reason = errors[0] if errors else ("" if results else "machine not found")
        async with self.lock(run_id):
            run = await self._load(run_id)
            if ok:
                run.synced_at = self.clock()
            if (reason or None) != run.sync_error:  # log changes only, not every tick
                await self._event(run, "sync", ok=ok, reason=reason)
                run.sync_error = reason or None
            await self.store.put_run(run)
        if "open files" in reason:
            reason = ("files under /workspace are open on this machine (a running process, tail -f, or a shell whose "
                      "current directory is under /workspace: run commands from /root)")
        return {"synced": ok, "reason": for_agent(reason, run_id)}

    async def housekeeping(self) -> None:
        for run_id in await self.store.open_run_ids():
            try:
                await self.refresh(run_id)
                await self.enforce(run_id)
                await self.refresh(run_id)
                await self.scan_volume(run_id)
                run = await self._load(run_id)
                if run.hold_id and run.hold_released_at is None and run.finished_at is not None and (
                        not any(j.active and j.held for j in run.jobs.values())
                        or self.clock() - run.finished_at > HOLD_RELEASE_GRACE_S):
                    await self._release_hold(run_id)  # the agent has finished: stop paying for its machines
            except Exception:  # noqa: BLE001 - one bad run must not stop the others
                log.exception("housekeeping failed for %s", run_id)


_ATTEMPT = re.compile(r"[0-9a-f]{0,64}")  # empty: a runner from before attempt ids
MAX_RESTARTS_RECORDED = 64

_LINK = re.compile(r"https?://\S+")
_ENVIRONMENT = re.compile(r"\s*\(?in (?:the )?(?:environment )?'[^']*'(?: environment)?\)?", re.I)


def for_agent(text: str, run_id: str) -> str:
    """An infrastructure error as the agent is shown it: the same message without the links,
    environment, workspace or app names that Modal's errors can contain. The full text stays
    in the run's event log."""
    text = _ENVIRONMENT.sub("", _LINK.sub("(link removed)", text))
    names = [f"jobs-{run_id}", f"{GATEWAY_APP_PREFIX}-{run_id}", "__harbor__", os.environ.get("MODAL_ENVIRONMENT"),
             os.environ.get("MODAL_WORKSPACE"), run_id]
    for name in filter(None, names):
        text = text.replace(name, "cluster")
    return text


def _job_gpu(run: RunRecord, req: JobCreate) -> tuple[str, str, float] | str:
    """The job's GPU type (canonical name), Modal's name for it and its rate, or why it cannot
    have it. A run without gpu_rates has one type, run.gpu_type, charged at 1 per GPU-hour; its
    jobs name no type (""), so what they show is as before."""
    default = run.default_gpu_type()
    if not run.gpu_rates:
        asked = req.gpu_type and (gpu_type_name(req.gpu_type) or req.gpu_type.rstrip("!"))
        if asked and asked.upper() != default.upper():
            return f"this cluster provides {default} GPUs only"
        return "", run.gpu_type, 1.0
    name = default if req.gpu_type is None else gpu_type_name(req.gpu_type)
    if name not in run.gpu_rates:
        offered = ", ".join(n for n in GPU_TYPES if n in run.gpu_rates)
        return f"unknown GPU type {req.gpu_type!r}; available: {offered} (default {default})"
    if req.gpus > GPU_TYPES[name].max_gpus:
        return f"{name} machines have at most {GPU_TYPES[name].max_gpus} GPUs"
    test_mode = run.gpu_type.lower().startswith("cpu")  # every job on CPUs, charged as its type
    return name, run.gpu_type if test_mode else GPU_TYPES[name].modal, run.gpu_rates[name]


def _multinode_problem(run: RunRecord, req: JobCreate, gpu: str | None = None) -> str | None:
    """Multi-node jobs use whole machines of a cluster GPU type (gpu: the job's, as Modal names
    it; default the run's) and run a command on the default image."""
    if req.nodes == 1:
        return None
    gpu = gpu or run.gpu_type
    limit = max_nodes(gpu, run.max_gpus)
    if not cluster_gpu(gpu):
        clusters = [n for n in GPU_TYPES if n in CLUSTER_GPU_TYPES and n in run.gpu_rates]
        only = f", only on {', '.join(clusters[:-1])} and {clusters[-1]}" if len(clusters) > 1 else \
            f", only on {clusters[0]}" if clusters else ""
        return f"multi-node jobs are not available on {gpu.rstrip('!')} GPUs{only}"
    if limit == 1:
        return f"multi-node jobs need at least {2 * MAX_GPUS_PER_JOB} GPUs at a time; at most {run.max_gpus} are available at a time"
    if req.nodes > limit:
        return f"at most {limit} machines per job"
    if req.gpus != MAX_GPUS_PER_JOB:
        return f"multi-node jobs use whole machines: set gpus to {MAX_GPUS_PER_JOB} (GPUs per machine) when nodes > 1"
    if req.command is None:
        return "multi-node jobs need a command"
    if req.image.base:
        return "multi-node jobs run on the default image; install extra packages with pip/apt or at the start of the command"
    return None


def _held_result(job: JobRecord) -> int | None:
    """Exit code of a job on held machines once it has ended, else None. It ends when its command
    has exited on every machine; as soon as it fails on one (the others are then stopped); or,
    when it is being stopped, once every machine that started it says it has exited."""
    failed = [rc for rc in job.node_rc.values() if rc != 0]
    if job.terminated_by is not None:
        if any(r not in job.node_rc for r in job.node_started):
            return None
        return failed[0] if failed else 137
    if failed:
        return failed[0]
    return 0 if len(job.node_rc) == len(job.placement) else None


def _free_gpus(run: RunRecord) -> dict[int, list[int]]:
    """GPUs of each held machine that no active job has."""
    used: dict[int, set[int]] = {r: set() for r in range(run.held_nodes)}
    for job in run.jobs.values():
        if job.active:
            for rank, gpus in job.placement.items():
                used[int(rank)].update(gpus)
    return {r: [g for g in range(run.held_gpus_per_node) if g not in used[r]] for r in used}


def _place(run: RunRecord, req: JobCreate) -> dict[str, list[int]]:
    """GPUs for a job on held machines, by machine rank, or {} if they are not free. A machine with
    nothing running comes first: only there can /workspace be refreshed for the job."""
    free = _free_gpus(run)
    busy = {int(r) for j in run.jobs.values() if j.active for r in j.placement}
    fits = sorted((r for r in free if len(free[r]) >= req.gpus), key=lambda r: (r in busy, r))
    if len(fits) < req.nodes:
        return {}
    return {str(r): free[r][: req.gpus] for r in sorted(fits[: req.nodes])}


def _no_room(run: RunRecord, req: JobCreate) -> str:
    free = _free_gpus(run)
    have = " and ".join(f"machine {r} has {len(g)} free" for r, g in free.items())
    where = "one machine" if req.nodes == 1 else f"each of {req.nodes} machines"
    return f"requested {req.gpus} GPUs on {where}, but {have}"


def _held_problem(run: RunRecord, req: JobCreate) -> str | None:
    """Jobs on held machines take up to a machine's GPUs on each of up to all the machines, and
    run on the machines' image."""
    if req.nodes > run.held_nodes:
        return f"at most {run.held_nodes} machines per job" if run.held_nodes > 1 else "this cluster has one machine"
    if req.gpus > run.held_gpus_per_node:
        return f"machines have {run.held_gpus_per_node} GPUs each"
    if req.nodes > 1 and req.command is None:
        return "multi-node jobs need a command"
    if req.image.base:
        return "jobs run on the default image; install extra packages with pip/apt or at the start of the command"
    return None


def _tb(n: int | None) -> str:
    return "unknown" if n is None else f"{n / 1e12:.3f} TB"


def _shell_join(parts: list[str]) -> str:
    import shlex

    return shlex.join(parts)
