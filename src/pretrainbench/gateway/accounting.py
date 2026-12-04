"""Budget arithmetic. Pure functions, no I/O.

Invariant: settled + sum(reservations of active jobs) <= budget, always.
A job reserves gpus x time_limit x rate at admission; Modal kills it at that limit, so it can
never spend more than it reserved. When it ends, the reservation is replaced by the
actual charge, gpus x (end - start) x rate, and the unused part becomes available again.
The rate is its GPU type's H100-equivalent GPU-hours per GPU-hour in runs that offer several
types (RunRecord.gpu_rates), and 1 otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

from pretrainbench.config import GPU_TYPES, MAX_GPUS_PER_JOB, MAX_SANDBOX_TIMEOUT_S, MIN_JOB_TIMEOUT_S, max_nodes
from pretrainbench.gateway.models import JobRecord, RunRecord

EPS = 1e-9


def settled_gpu_hours(run: RunRecord) -> float:
    return sum(j.charged_gpu_hours for j in run.jobs.values() if not j.active)


def reserved_gpu_hours(run: RunRecord) -> float:
    return sum(j.reserved_gpu_hours for j in run.jobs.values() if j.active)


def available_gpu_hours(run: RunRecord) -> float:
    return run.budget_gpu_hours - settled_gpu_hours(run) - reserved_gpu_hours(run)


def gpus_in_use(run: RunRecord) -> int:
    return sum(j.total_gpus for j in run.jobs.values() if j.active)


def charge_for(job: JobRecord, end: float) -> float:
    """Actual charge for a job that ended at `end`, never more than its reservation."""
    if job.started_at is None:
        return 0.0
    used = job.total_gpus * max(0.0, end - job.started_at) / 3600 * job.rate
    return min(used, job.reserved_gpu_hours)


@dataclass
class Admission:
    ok: bool
    timeout_s: int = 0
    reserve_gpu_hours: float = 0.0
    message: str = ""


def _fmt_h(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def budget_unit(run: RunRecord) -> str:
    return "H100-equivalent GPU-hours" if run.gpu_rates else "GPU-hours"


def admit(run: RunRecord, gpus: int, requested_timeout_s: int, now: float, rate: float = 1.0,
          gpu_type: str = "") -> Admission:
    """Decide whether a job fits. On success, the effective time limit and reservation."""
    if run.closed:
        return Admission(False, message="no time left: new jobs cannot start")
    if run.deadline is not None and now >= run.deadline:
        return Admission(False, message="no time left: the time limit has been reached")
    if gpus < 1:
        return Admission(False, message="a job needs at least 1 GPU")
    in_use = gpus_in_use(run)
    if in_use + gpus > run.max_gpus:
        return Admission(
            False,
            message=f"requested {gpus} GPUs but {in_use} of the {run.max_gpus}-GPU concurrency "
            f"limit are in use; {run.max_gpus - in_use} available now",
        )
    if requested_timeout_s < MIN_JOB_TIMEOUT_S:
        return Admission(False, message=f"time limit must be at least {MIN_JOB_TIMEOUT_S} s")

    limit = min(requested_timeout_s, MAX_SANDBOX_TIMEOUT_S)
    clipped_by_deadline = False
    if run.deadline is not None and run.deadline - now < limit:
        limit = int(run.deadline - now)
        clipped_by_deadline = True
    if limit < MIN_JOB_TIMEOUT_S:
        return Admission(False, message="not enough time left to start a job")

    available = available_gpu_hours(run)
    reserve = gpus * limit / 3600 * rate
    if run.gpu_hour_budget and reserve > available + EPS:
        settled, held = settled_gpu_hours(run), reserved_gpu_hours(run)
        asked = f"{gpus} {gpu_type} GPU(s) x {_fmt_h(limit)} x {rate:.2f}" if run.gpu_rates else \
            f"{gpus} GPU(s) x {_fmt_h(limit)}"
        return Admission(
            False,
            message=f"requested {asked} = {reserve:.2f} {budget_unit(run)}, but only "
            f"{max(0.0, available):.2f} {budget_unit(run)} are available ({run.budget_gpu_hours:.2f} total, "
            f"{settled:.2f} used, {held:.2f} held by running jobs)",
        )
    note = ""
    if clipped_by_deadline:
        note = f"time limit shortened to {_fmt_h(limit)}, the time left"
    elif limit < requested_timeout_s:
        note = f"time limit shortened to {_fmt_h(limit)}"
    return Admission(True, timeout_s=limit, reserve_gpu_hours=reserve, message=note)


def usage(run: RunRecord, now: float) -> dict:
    settled, held = settled_gpu_hours(run), reserved_gpu_hours(run)
    running_now = sum(
        j.total_gpus * max(0.0, now - j.started_at) / 3600 * j.rate
        for j in run.jobs.values()
        if j.active and j.started_at is not None
    )
    u = {
        "gpu_type": run.gpu_type.rstrip("!"),
        "budget_gpu_hours": round(run.budget_gpu_hours, 4),
        "used_gpu_hours": round(settled + running_now, 4),
        "reserved_gpu_hours": round(held, 4),
        "available_gpu_hours": round(max(0.0, run.budget_gpu_hours - settled - held), 4),
        "max_concurrent_gpus": run.max_gpus,
        "gpus_in_use": gpus_in_use(run),
        "max_gpus_per_job": MAX_GPUS_PER_JOB,
        "max_nodes_per_job": max_nodes(run.gpu_type, run.max_gpus),
        "deadline": run.deadline,
        "time_limit_s": int(run.wallclock_hours * 3600),
        "storage_used_bytes": run.volume_bytes,
        "storage_limit_bytes": run.storage_limit_bytes,
        "storage_exceeded": run.storage_exceeded,
        "time_remaining_s": None if run.deadline is None else max(0, int(run.deadline - now)),
        "gpu_hour_budget": run.gpu_hour_budget,  # False: the agent is not shown GPU-hours
    }
    if run.gpu_rates:  # the GPU types jobs may pick, with the rate each GPU-hour is charged at
        u["default_gpu_type"] = run.default_gpu_type()
        u["gpu_types"] = [{"name": name, "rate": run.gpu_rates[name], "max_gpus_per_machine": t.max_gpus,
                           "max_nodes_per_job": max_nodes(name, run.max_gpus)}
                          for name, t in GPU_TYPES.items() if name in run.gpu_rates]
        u["max_nodes_per_job"] = max(t["max_nodes_per_job"] for t in u["gpu_types"])
    return u
