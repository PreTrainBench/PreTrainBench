"""Harbor's Muse Code agent (Meta's `muse` CLI) on a Meta AI subscription instead of an API key,
run through cli_resume.py so that a usage limit pauses the agent instead of ending the run.

Login: Harbor's agent takes META_API_KEY, which muse would use ahead of an account login. This
one sets no key and copies the launcher's own muse login to the same place on the agent's
machine: the file `muse login` writes on Linux (~/.config/muse/auth.json, $XDG_CONFIG_HOME/muse/
auth.json if that is set, or the file named by MUSE_AUTH_PATH). `muse login` is a device-code
sign-in, so it works on a server without a browser: it prints a link and a code to approve in
any browser. On Linux that file holds the tokens (schema_version 1); on macOS muse keeps them in
the keychain and the file holds none (schema_version 2, which Linux muse refuses), so the launcher
must be Linux. The agent's muse refreshes the token itself during the run.

Version: Harbor's installer always takes muse's latest release. This one installs the release
pinned in launch.HARNESS_VERSIONS (e.g. 1.4.18-R8587.1, as `muse --version` prints it) from
Meta's download host, checks its size and SHA-256 against that release's manifest, and puts the
binary itself on the PATH as `muse`. muse's own launcher script, which would update muse (and
itself) in the background, is not installed. The version is in the manifest and Harbor's results.

Model and effort: --model meta/muse-wonder-full-1.0 (Muse Wonder Full, the higher-capability
Muse Wonder that the Power and Maximum plans add) with --reasoning-effort max, the deepest effort
muse's catalog lists for the Meta models. `ultra` is left out: muse maps it to the provider's
highest level, or to xhigh when the provider has no ultra.

Usage limits: when the subscription's usage limit is reached, muse stops the turn ("This turn
stopped because your usage limit was reached", in muse's words) and `muse exec` exits, which would
end the run. A temporary server error that muse's own retries (10 tries) do not get past ends it
the same way. A limit is recognized by its wording in muse's error and status events (never in
tool output) or by an allowance at 100% in muse's run.usage event; no real limit was hit in testing.
cli_resume.py then waits until a one-line request from a separate muse data directory (same
login, its own sessions and memory) succeeds: 60 s, then doubling up to 30 min between tries,
but never sleeping past the reset time muse reports for a used-up allowance (run.usage). It then
resumes the session with `muse exec --session-id <id>` and one message saying when the session
stopped and why (or, if muse stopped before the session began, starts it again with the
instruction). Each pause and resume is an event in muse's output (pretrainbench_pause,
pretrainbench_resume), so both are in muse-code.jsonl and the capture files. Any other error,
more than 5 temporary errors in a row without a model response, a stop by a signal, or a turn the
model ends itself ends the run as with the other harnesses. A turn that ends while a background
command the agent started is still running does not end `muse exec`: muse waits for it and wakes
the model with its result (checked by hand on 1.4.18), so no keepalive like Claude Code's is needed.

Records: muse-code.jsonl (the --json event stream, with the pauses and resumes), the session
logs copied to sessions/ (complete: tool arguments and token usage; the model's reasoning
arrives encrypted, so only its token counts are readable), and the agent's muse memory notes
copied to memory/.

cli_resume.py (shared with agy, pretrainbench.antigravity) is on the agent's machine, so it is
shipped as code alone: the explanation is here. Tests: tests/test_muse_resume.py.
"""
import json
import os
import re
import shlex
from pathlib import Path
from typing import Annotated, Literal

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.muse_code import MuseCode, MuseCodeOptions
from harbor.agents.options import Cli
from harbor.models.trial.paths import EnvironmentPaths
from pydantic import Field

from pretrainbench.antigravity import RESUME, REMOTE_RESUME
from pretrainbench.claude_code import PYTHON

EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
VERSION = re.compile(r"\d+\.\d+\.\d+-R\d+(?:\.\d+)?")
AUTH = "~/.config/muse/auth.json"
MUSE = "&& muse exec --json "
DOWNLOAD = "https://lookaside.facebook.com/lookaside/muse/download/?channel=muse&version="
DATA = '"${XDG_DATA_HOME:-$HOME/.local/share}"/muse'


def auth_file() -> Path:
    """The launcher's muse login."""
    if os.environ.get("MUSE_AUTH_PATH"):
        return Path(os.environ["MUSE_AUTH_PATH"]).expanduser()
    return Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / "muse" / "auth.json"


def has_login(path: Path) -> bool:
    """Whether the file holds a Meta account login with its tokens (not a macOS keychain stub)."""
    try:
        meta = json.loads(path.read_text())["providers"]["meta"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return isinstance(meta, dict) and bool(meta.get("refresh_token") or meta.get("access_token"))


class MuseOptions(MuseCodeOptions):
    # Harbor's list stops at xhigh and ultra; muse also takes max, its deepest effort for Meta's models.
    reasoning_effort: Annotated[
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"] | None,
        Cli("--reasoning-effort", fallback="MUSE_CODE_REASONING_EFFORT"),
    ] = Field(default=None, description="Model reasoning effort.")


class SubscriptionMuse(MuseCode):
    options_model = MuseOptions

    def parse_version(self, stdout: str) -> str:
        match = VERSION.search(stdout)  # "Muse Code 1.4.18 (1.4.18-R8587.1)"
        return match.group(0) if match else super().parse_version(stdout)

    async def install(self, environment):
        if not self._version:
            return await super().install(environment)
        if not VERSION.fullmatch(self._version):
            raise ValueError(f"muse version {self._version!r}: give it as `muse --version` prints it, e.g. 1.4.18-R8587.1")
        await self.ensure_system_dependencies(environment, ("curl", "bash", "ca_certificates", "coreutils"))
        await self.exec_as_agent(environment, command=install_command(self._version))

    @with_prompt_template
    async def run(self, instruction, environment, context):
        auth = auth_file()
        if not has_login(auth):
            raise ValueError(f"no muse login at {auth}: run `muse login` on this (Linux) launcher")
        await environment.upload_file(auth, "/tmp/muse-auth.json")
        await self.exec_as_agent(environment, "mkdir -p ~/.config/muse && chmod 700 ~/.config/muse && "
                                              f"install -m 600 /tmp/muse-auth.json {AUTH} && rm /tmp/muse-auth.json")
        await environment.upload_file(RESUME, REMOTE_RESUME)
        logs = EnvironmentPaths.agent_dir.as_posix()
        try:
            # No META_API_KEY: muse signs in with the copied login.
            await self.exec_as_agent(environment, command=wrap(self._build_run_command(instruction)),
                                     env={"MUSE_NO_AUTO_UPDATE": "1"})
        finally:
            try:
                await self.exec_as_agent(environment, command=(
                    f"mkdir -p {logs}/sessions {logs}/memory && cp -R {DATA}/sessions/. {logs}/sessions/ 2>/dev/null; "
                    f"cp -R {DATA}/memory/. {logs}/memory/ 2>/dev/null; true"))
            except Exception:  # noqa: BLE001 - best effort, like Harbor's own copy
                self.logger.debug("could not copy muse's sessions and memory", exc_info=True)


def install_command(version: str) -> str:
    """Install that muse release's binary as ~/.local/bin/muse, checked against its manifest."""
    pick = ('import json, sys; m = json.load(open(sys.argv[1])); a = m["artifacts"][sys.argv[2]]; '
            'assert m["version"] == sys.argv[3], m["version"]; print(a["url"], a["checksum"], a["size"])')
    return (
        "set -euo pipefail; "
        'case "$(uname -m)" in x86_64|amd64) p=x86_linux;; aarch64|arm64) p=aarch64_linux;; '
        '*) echo "no muse build for $(uname -m)" >&2; exit 1;; esac; '
        'mkdir -p "$HOME/.local/bin"; d=$(mktemp -d); '
        f"curl -fsSL {shlex.quote(DOWNLOAD + version + '&file=manifest.json')} -o \"$d/manifest.json\"; "
        f'read -r url sum size < <({PYTHON} -c {shlex.quote(pick)} "$d/manifest.json" "$p" {version}); '
        'curl -fsSL "$url" -o "$d/muse"; '
        '[ "$(wc -c < "$d/muse" | tr -d " ")" = "$size" ] || { echo "muse download: wrong size" >&2; exit 1; }; '
        'echo "$sum  $d/muse" | sha256sum -c --quiet -; '
        'install -m 755 "$d/muse" "$HOME/.local/bin/muse"; rm -rf "$d"; '
        f'"$HOME/.local/bin/muse" --version | grep -F "({version})"'
    )


def wrap(command: str) -> str:
    """Harbor's run command with muse started through cli_resume.py."""
    if command.count(MUSE) != 1 or " --prompt-file " not in command:
        raise RuntimeError("Harbor's muse command has changed; update pretrainbench.muse")
    return command.replace(MUSE, f"&& {PYTHON} -I {REMOTE_RESUME} muse -- muse exec --json ")
