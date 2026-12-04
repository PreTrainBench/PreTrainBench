"""A run's Harbor machines (sandboxes labelled alloc=<run id>) that outlive it: the launcher
died (the gateway's sweep retires the agent's machine) or Harbor stopped early (the launcher
retires everything left, the verifier too). Before the agent's machine is terminated, the
harness's session files are saved into the run's volume (mounted on that machine at
/workspace) under _harness_state/, so the conversation could still be resumed natively later.
Termination does not depend on the archive succeeding."""

from __future__ import annotations

import logging
import time

import modal

log = logging.getLogger(__name__)

# Where Harbor's agent wrappers keep the harness's state (tests/test_agent_machine.py checks
# these against Harbor's own constants): Codex's home, whose sessions Harbor copies out only
# when Codex exits normally, Harbor's agent logs, which include Claude Code's sessions, agy's
# conversations (not its sign-in, which is next to them), and muse's sessions and memory notes,
# which Harbor copies out only after muse exits (its login is in ~/.config, not here).
SESSION_PATHS = ("tmp/codex-home/sessions", "logs/agent", "root/.gemini/antigravity-cli/brain",
                 "root/.gemini/antigravity-cli/conversations", "root/.local/share/muse/sessions",
                 "root/.local/share/muse/memory")
ARCHIVE_DIR = "_harness_state"


def retire(run_id: str, agent_app: str = "__harbor__", verifier: bool = False) -> tuple[int, int]:
    """Terminate the run's running agent machine, and its verifier if `verifier` (only once
    Harbor has exited: otherwise the verifier may be scoring). Returns (terminated, archived)."""
    harbor = modal.App.lookup(agent_app)
    terminated = archived = 0
    for sb in modal.Sandbox.list(app_id=harbor.app_id, tags={"alloc": run_id}):
        if sb.poll() is not None:
            continue  # already finished
        if sb.get_tags().get("harbor.session_id", "").endswith("__env"):
            try:
                archived += archive(sb)
            except Exception as exc:  # noqa: BLE001 - the machine is terminated regardless
                log.warning("could not archive the sessions of %s: %s", sb.object_id, exc)
        elif not verifier:
            continue
        sb.terminate(wait=True)  # so a sweep a minute later does not see it again
        terminated += 1
    return terminated, archived


def archive(sb: modal.Sandbox) -> bool:
    """Write the machine's session files to /workspace/_harness_state/ as one tar.gz, on the
    machine itself (nothing passes through the caller). Returns whether anything was saved."""
    name = f"/workspace/{ARCHIVE_DIR}/{sb.object_id}-{int(time.time())}.tar.gz"
    script = (
        f"cd / && paths=$(ls -d {' '.join(SESSION_PATHS)} 2>/dev/null); [ -n \"$paths\" ] || exit 3; "
        f"mkdir -p /workspace/{ARCHIVE_DIR} && tar czf {name} $paths; rc=$?; sync; "
        "[ $rc -le 1 ]"  # tar exits 1 when a file changed while it was read; the archive is still written
    )
    proc = sb.exec("bash", "-c", script, timeout=600)
    proc.wait()
    if proc.returncode == 3:
        return False  # nothing to save
    if proc.returncode != 0:
        raise RuntimeError(f"tar failed ({proc.returncode}): {proc.stderr.read()[-300:]}")
    return True


def alive(run_id: str, agent_app: str = "__harbor__") -> bool:
    """Whether any Harbor machine of the run (agent or verifier) is still running; when it
    cannot be told, True, so nothing of a possibly live run is stopped."""
    try:
        harbor = modal.App.lookup(agent_app)
        return any(sb.poll() is None for sb in modal.Sandbox.list(app_id=harbor.app_id, tags={"alloc": run_id}))
    except Exception:  # noqa: BLE001
        return True
