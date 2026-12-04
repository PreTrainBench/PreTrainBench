"""What the once-a-minute sweep should do if the launcher died, decided from the stored run
records alone. Kept free of Modal calls so it can be tested; app.py carries out the plan."""

from __future__ import annotations

from dataclasses import dataclass, field

AGENT_MACHINE_GRACE_S = 15 * 60  # Harbor's post-agent log collection runs in this window
ABANDON_GRACE_S = 30 * 60  # a run still open this long after its deadline lost its launcher
UNSTARTED_GRACE_S = 2 * 3600  # setup time allowed before an agent that never started is abandoned
RETIRE_GRACE_S = 60 * 60  # a gateway idle this long with its run closed stops itself


@dataclass
class SweepPlan:
    kill_agent_machines: list[str] = field(default_factory=list)  # run ids whose agent machine outlived the run
    close_runs: list[str] = field(default_factory=list)  # abandoned: open long after they should have ended


def plan_sweep(runs: dict[str, dict], now: float) -> SweepPlan:
    plan = SweepPlan()
    for run_id, raw in sorted(runs.items()):
        closed_at, deadline, finished_at = raw.get("closed_at"), raw.get("deadline"), raw.get("finished_at")
        expired = (deadline is not None and now >= deadline) or closed_at is not None or finished_at is not None
        if expired:
            ended = max(t for t in (closed_at, finished_at, deadline) if t is not None)
            if now - ended > AGENT_MACHINE_GRACE_S:
                plan.kill_agent_machines.append(run_id)
        if closed_at is not None:
            continue
        if deadline is not None:
            abandoned = now > deadline + ABANDON_GRACE_S
        else:  # the agent never started (e.g. the launcher died during setup)
            abandoned = now > raw.get("created_at", now) + raw.get("wallclock_hours", 0) * 3600 + UNSTARTED_GRACE_S
        if abandoned:
            plan.close_runs.append(run_id)
    return plan


def should_retire(runs: dict[str, dict], now: float, first_seen: float) -> bool:
    """Each run has its own gateway, normally stopped by the launcher. If the launcher died,
    the gateway stops itself once its run has been closed for a while (the sweeper also
    checks that no Harbor machine of the run is still alive). A gateway whose run was never
    opened retires after the same grace."""
    if any(raw.get("closed_at") is None for raw in runs.values()):
        return False
    last = max((raw["closed_at"] for raw in runs.values()), default=first_seen)
    return now - last > RETIRE_GRACE_S
