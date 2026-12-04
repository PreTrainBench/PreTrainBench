"""Harbor's Claude Code agent, run through keepalive.py so the agent's cron jobs fire.

Harbor pipes the instruction into `claude --print`. With its input closed, claude ends after the
first turn that leaves no background task, monitor or wakeup, and drops any cron jobs the agent
scheduled (run 1105-221042-d9f4 ended this way 4 hours in). keepalive.py sends the instruction on
stream-json input instead and keeps that input open until a turn ends with none of these pending:
  - a cron job not yet deleted and, for a one-shot job, not yet fired (its prompt appears in the
    session's transcript after its creation)
  - a running background task or monitor (claude's own background_tasks_changed list)
  - a wakeup scheduled in the turn that just ended
It then closes the input, and claude ends as usual. A cron job whose creation it cannot read
counts as pending for good, so a misread never ends a run early. Claude's output passes through
unchanged, so every decision can be reconstructed from claude-code.txt.

On Z.ai's GLM Coding Plan (launch.py's --zai-coding-plan) the key goes to claude as
ANTHROPIC_AUTH_TOKEN, a bearer token, as Z.ai's setup has it. Harbor would hand it over as
ANTHROPIC_API_KEY, which claude sends in another header.

Continuing a stopped run (launch.py --continue-from): the launcher names the stopped run's saved
session (PTB_CONTINUE_SESSIONS, the sessions folder Harbor collected, and PTB_CONTINUE_SESSION, its
id) and the message that resumes it (PTB_CONTINUE_MESSAGE). The session's project folder is put back
in CLAUDE_CONFIG_DIR and claude is started with --resume and that message instead of the instruction.
The first part's claude-code.txt and trajectory.json go to /logs/agent/before-the-stop, where the
run's records and the judge find them.

keepalive.py is on the agent's machine, so it is shipped as code alone: the explanation is here.
Tests: tests/test_keepalive.py.
"""
import os
import shlex
from pathlib import Path

from harbor.agents.installed.claude_code import ClaudeCode

ZAI_URL = "https://api.z.ai/api/anthropic"  # the same as launch.ZAI_URL (launch imports nothing from here)
KEEPALIVE = Path(__file__).with_name("keepalive.py")
REMOTE_KEEPALIVE = "/opt/run_claude.py"
PYTHON = "/opt/venv/bin/python"  # in the image (task/environment/Dockerfile); keepalive.py needs only the standard library
CLAUDE = "| claude --verbose --output-format=stream-json "
PRINT = "--print 2>&1 | tee"
BEFORE = "/logs/agent/before-the-stop"


class KeepAliveClaudeCode(ClaudeCode):
    def _resolve_auth_env(self):
        env = super()._resolve_auth_env()
        if env.get("ANTHROPIC_BASE_URL") == ZAI_URL and "ANTHROPIC_API_KEY" in env:
            env["ANTHROPIC_AUTH_TOKEN"] = env.pop("ANTHROPIC_API_KEY")
        return env

    async def run(self, instruction, environment, context):
        await environment.upload_file(KEEPALIVE, REMOTE_KEEPALIVE)
        self._continue_session = os.environ.get("PTB_CONTINUE_SESSION") or None
        if self._continue_session:
            await self._put_back_session(environment)
            instruction = os.environ["PTB_CONTINUE_MESSAGE"]
        return await super().run(instruction, environment, context)

    async def _put_back_session(self, environment):
        """The stopped run's session project folder into CLAUDE_CONFIG_DIR, and its first part's records."""
        saved = Path(os.environ["PTB_CONTINUE_SESSIONS"])
        session = self._continue_session
        found = sorted(saved.glob(f"projects/*/{session}.jsonl"))
        if len(found) != 1:
            raise ValueError(f"session {session}: expected one {session}.jsonl under {saved}/projects, found {len(found)}")
        project = found[0].parent
        target = (self.environment_logs_dir / "sessions" / "projects" / project.name).as_posix()
        await self.exec_as_agent(environment, f"mkdir -p {shlex.quote(target)} {BEFORE}")
        await environment.upload_dir(project, target)
        for name in ("claude-code.txt", "trajectory.json"):
            if (saved.parent / name).is_file():
                await environment.upload_file(saved.parent / name, f"{BEFORE}/{name}")
        if environment.default_user is not None:
            user = shlex.quote(str(environment.default_user))
            await self.exec_as_root(environment, command=f"chown -R {user} {shlex.quote(target)} {BEFORE}")

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        if PRINT in command:
            command = wrap(command, getattr(self, "_continue_session", None))
        return await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)


def wrap(command: str, session: str | None = None) -> str:
    """Harbor's run command with claude started through keepalive.py, resuming a saved session if one is named."""
    if command.count(CLAUDE) != 1 or command.count(PRINT) != 1:
        raise RuntimeError("Harbor's claude command has changed; update pretrainbench.claude_code")
    if session:
        command = command.replace(PRINT, f"--resume {shlex.quote(session)} {PRINT}")
    return command.replace(CLAUDE, f"| {PYTHON} -I {REMOTE_KEEPALIVE} -- claude --verbose --output-format=stream-json ")
