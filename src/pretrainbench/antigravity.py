"""Harbor's Antigravity CLI (agy) agent on a Google AI subscription instead of an API key, run
through cli_resume.py so that a usage limit pauses the agent instead of ending the run.

Login: Harbor's agent takes GEMINI_API_KEY or enterprise credentials. This one copies the
launcher's own agy sign-in to the same place on the agent's machine: the file agy writes on Linux
after `agy` > Google OAuth (~/.gemini/antigravity-cli/antigravity-oauth-token, or the file named by
AGY_OAUTH_TOKEN_FILE). macOS keeps the sign-in in the keychain, so the launcher must be Linux.

Model: one that `agy models` lists for the account, given as the base name with the effort
separate: google/gemini-4-carbon with --reasoning-effort high runs gemini-4-carbon-high. It is
never registered as a custom model, whose request path fails for agy's built-in models.
AGY_CLI_DISABLE_AUTO_UPDATE=true (agy ignores other true values) keeps the binary installed at
setup for the whole run.

Usage limits: when the subscription's usage limit is reached, or the model's server has a
temporary error, agy ends its turn with an error, which would end the run. cli_resume.py then
waits until a one-line request from a separate agy home succeeds (60 s, then doubling up to
30 min between tries), so the agent's conversation gets nothing while it waits. It then resumes
that conversation with one message saying when the session stopped and why (or, if agy stopped
before its conversation began, starts it again with the instruction). Each pause and
resume is an event in agy's output (pretrainbench_pause, pretrainbench_resume), so both are in
antigravity-stream.jsonl and the capture files. Any other error, more than 5 temporary errors in
a row without a step from the model, a stop by a signal, or a turn the model ends itself ends
the run as with the other harnesses.

Continuing a stopped run (launch.py --continue-from): the launcher names the stopped run's saved
conversation (PTB_CONTINUE_DB, the file Harbor collected, and PTB_CONTINUE_CONVERSATION, its id) and
the message that resumes it (PTB_CONTINUE_MESSAGE). The file is put back where agy keeps its
conversations and agy is started with --conversation and that message instead of the instruction.

cli_resume.py (shared with Muse Code, pretrainbench.muse) is on the agent's machine, so it is shipped as
code alone: the explanation is here. Tests: tests/test_agy_resume.py.
"""
import os
import shlex
from pathlib import Path

from harbor.agents.installed.antigravity_cli import AntigravityCli

from pretrainbench.claude_code import PYTHON

RESUME = Path(__file__).with_name("cli_resume.py")
REMOTE_RESUME = "/opt/cli_resume.py"
TOKEN = "~/.gemini/antigravity-cli/antigravity-oauth-token"
AGY = "$HOME/.local/bin/agy --dangerously-skip-permissions "
CONVERSATIONS = "~/.gemini/antigravity-cli/conversations"
BEFORE = "/logs/agent/before-the-stop"


def token_file() -> Path:
    """The launcher's agy sign-in."""
    return Path(os.environ.get("AGY_OAUTH_TOKEN_FILE") or TOKEN).expanduser()


class SubscriptionAntigravity(AntigravityCli):
    async def run(self, instruction, environment, context):
        token = token_file()
        if not token.is_file():
            raise ValueError(f"no agy sign-in at {token}: run `agy` on the launcher and sign in with Google")
        await environment.upload_file(token, "/tmp/agy-token")
        await self.exec_as_agent(environment, "mkdir -p ~/.gemini/antigravity-cli && "
                                              f"install -m 600 /tmp/agy-token {TOKEN} && rm /tmp/agy-token")
        await environment.upload_file(RESUME, REMOTE_RESUME)
        self._conversation = os.environ.get("PTB_CONTINUE_CONVERSATION") or None
        if self._conversation:
            saved = os.environ["PTB_CONTINUE_DB"]
            for ext in ("", "-wal", "-shm"):  # SQLite's own side files, when Harbor saved them
                if Path(saved + ext).is_file():
                    await environment.upload_file(Path(saved + ext), f"/tmp/agy-conversation{ext}")
            to = f"{CONVERSATIONS}/{shlex.quote(self._conversation)}.db"
            await self.exec_as_agent(environment, f"mkdir -p {CONVERSATIONS} && for e in '' -wal -shm; do "
                                                  f"if [ -f /tmp/agy-conversation$e ]; then install -m 600 "
                                                  f"/tmp/agy-conversation$e {to}$e && rm /tmp/agy-conversation$e; fi; done")
            # agy starts a new transcript on the new machine, so the first part's goes beside it, where
            # the run's records and the judge find it (task.toml copies /logs/agent for the judge).
            await self.exec_as_agent(environment, f"mkdir -p {BEFORE}")
            for name in ("antigravity-cli.trajectory.jsonl", "antigravity-stream.jsonl", "trajectory.json"):
                if (Path(saved).parent / name).is_file():
                    await environment.upload_file(Path(saved).parent / name, f"{BEFORE}/{name}")
            instruction = os.environ["PTB_CONTINUE_MESSAGE"]
        return await super().run(instruction, environment, context)

    # No API key and no enterprise credentials: agy signs in with the token. Without a key,
    # Harbor also leaves modelProvider out of settings.json, which would select the API.
    def _find_api_key(self):
        return None

    def _resolve_api_key(self):
        return ""

    def _use_adc_auth(self):
        return False

    def _build_settings_config(self, model=None, register_model=True):
        return super()._build_settings_config(model, register_model=False)

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        env = {k: v for k, v in (env or {}).items() if k != "GEMINI_API_KEY"}
        env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
        if AGY in command and "--prompt=" in command:
            command = wrap(command, getattr(self, "_conversation", None))
        return await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)


def wrap(command: str, conversation: str | None = None) -> str:
    """Harbor's run command with agy started through cli_resume.py, in a saved conversation if one is named."""
    if command.count(AGY) != 1:
        raise RuntimeError("Harbor's agy command has changed; update pretrainbench.antigravity")
    if conversation:
        command = command.replace("--prompt=", f"--conversation {shlex.quote(conversation)} --prompt=", 1)
    return command.replace(AGY, f"{PYTHON} -I {REMOTE_RESUME} agy -- {AGY}")
