"""The sweep's plan if the launcher died: close the abandoned run, kill a leftover agent machine,
then retire the gateway."""

from pretrainbench.gateway.sweep import (ABANDON_GRACE_S, AGENT_MACHINE_GRACE_S, RETIRE_GRACE_S,
                                         UNSTARTED_GRACE_S, plan_sweep, should_retire)

NOW = 1_000_000.0


def run(**kw):
    return {"app_name": f"jobs-{kw.pop('rid', 'r')}", "created_at": NOW - 600, "wallclock_hours": 1.0, **kw}


def test_nothing_to_do_while_the_agent_works():
    p = plan_sweep({"a": run(deadline=NOW + 3600)}, NOW)
    assert not (p.close_runs or p.kill_agent_machines)


def test_agent_machine_killed_only_after_grace():
    p = plan_sweep({"a": run(rid="a", deadline=NOW - 60)}, NOW)
    assert p.kill_agent_machines == [] and p.close_runs == []
    p = plan_sweep({"a": run(rid="a", deadline=NOW - AGENT_MACHINE_GRACE_S - 1)}, NOW)
    assert p.kill_agent_machines == ["a"] and p.close_runs == []


def test_abandoned_runs_are_closed():
    # launcher died after the agent started: closed some time after the deadline
    assert plan_sweep({"a": run(deadline=NOW - ABANDON_GRACE_S - 1)}, NOW).close_runs == ["a"]
    # launcher died during setup: closed once setup plus the run's length has passed
    old = run(created_at=NOW - 3600 - UNSTARTED_GRACE_S - 1)
    assert plan_sweep({"a": old}, NOW).close_runs == ["a"]
    assert plan_sweep({"a": run()}, NOW).close_runs == []
    # already closed runs are never closed again
    assert plan_sweep({"a": run(deadline=NOW - 99999, closed_at=NOW - 99000)}, NOW).close_runs == []


def test_gateway_retires_only_well_after_its_run_closed():
    assert not should_retire({"a": run(deadline=NOW - 99999)}, NOW, NOW - 99999)  # open: never
    assert not should_retire({"a": run(closed_at=NOW - 60)}, NOW, NOW - 99999)  # launcher about to stop it
    assert should_retire({"a": run(closed_at=NOW - RETIRE_GRACE_S - 1)}, NOW, NOW - 99999)
    # no run was ever opened (launcher died right after deploying)
    assert not should_retire({}, NOW, NOW - 60)
    assert should_retire({}, NOW, NOW - RETIRE_GRACE_S - 1)
