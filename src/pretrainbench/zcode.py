"""Z.ai's own coding agent, ZCode (the `zcode` CLI), for GLM models on a GLM Coding Plan key.

Harbor has no ZCode agent, so this is one. ZCode is the harness Z.ai builds for GLM ("Z.ai's
official agent harness for GLM-5.4", zcode.z.ai) and it is open source (github.com/zai-org/ZCode).

Program: Z.ai publishes no command-line download, only the source, so scripts/build_zcode.py
builds the release tag's CLI on Modal into one Linux x64 file with Node inside it and saves it,
gzipped, in ~/.cache/pretrainbench/zcode/ beside a note of the tag, commit and SHA-256. install()
uploads that file to the agent's machine and checks that `zcode --version` is the pinned version
(launch.HARNESS_VERSIONS). The file's SHA-256 is in the agent's log (zcode-build.json).

Login: the plan's key (ZAI_API_KEY in .env) goes into ZCode's provider file on the agent's machine
(~/.zcode/v2/provider_config.json, mode 600) as a provider on Z.ai's Coding Plan endpoint, the
address ZCode's own "Z.ai Coding Plan" entry uses. The file is uploaded, so the key is never on a
command line; it is not among the files copied back.

Model and effort: --model zai/GLM-5.4 and --reasoning-effort high or max (low also exists). ZCode
takes the model's settings from rules it downloads from Z.ai when it starts (the revision is in
zcode.stderr.txt): for GLM-5.4 it sends thinking on with that effort, and max when none is set.

Run: `zcode --prompt <instruction> --mode yolo --output-format stream-json`, with the three tools
that wait for a person removed, as ZCode's own guide for unattended runs has it. A turn that ends
while a background command or subagent is still running does not end `zcode --prompt`: it waits
and wakes the model with the result (checked by hand on 0.18.0 with a background `sleep`), so no
keepalive like Claude Code's is needed. A usage limit is not handled: if the plan's allowance runs
out and ZCode gives up, the run ends there.

Records: zcode.jsonl (the event stream: the model's text and thinking, every tool call and
result, and the final result with token counts), zcode.stderr.txt, and under zcode/cli/rollout
ZCode's own log of each model request and response (it keeps the last few, up to 64 MiB a file).
ZCode streams text a few characters per event, about 1 MB a minute of mostly wrapping, so its
output goes through zcode_stream.py, which joins consecutive pieces of the same text into one
event (mergedEvents says how many) and passes every other event through as it is. That script is
on the agent's machine, so it is shipped as code alone. Tests: tests/test_zcode_stream.py.
"""
import json
import os
import shlex
from pathlib import Path
from typing import Literal

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from pydantic import Field

from pretrainbench.claude_code import PYTHON

EFFORTS = ("low", "high", "max")
ZAI_URL = "https://api.z.ai/api/anthropic"
CACHE = Path("~/.cache/pretrainbench/zcode")
NO_PERSON = "AskUserQuestion EnterPlanMode ExitPlanMode"  # tools that wait for an answer nobody gives
LOGS = "/logs/agent"
OUTPUT = "zcode.jsonl"
INSTRUCTION = "/tmp/zcode-instruction.md"
STREAM = Path(__file__).with_name("zcode_stream.py")
REMOTE_STREAM = "/opt/zcode_stream.py"
# What ZCode puts in its storage folder that is not a record of the run: its tools, skills and plugins.
NOT_RECORDS = f"{LOGS}/zcode/cache {LOGS}/zcode/cli/plugins {LOGS}/zcode/cli/bundled-skills"


def build_file(version: str) -> Path:
    """The gzipped `zcode` program scripts/build_zcode.py leaves for that CLI version."""
    return CACHE.expanduser() / f"zcode-{version}-linux-x64.gz"


def provider_config(key: str, model: str, effort: str | None) -> dict:
    """ZCode's provider file: one provider on Z.ai's Coding Plan endpoint, its model selected."""
    selection = {"providerId": "zai-coding-plan", "modelId": model}
    if effort:
        selection["options"] = {"reasoningLevel": effort}
    provider = {"providerId": "zai-coding-plan", "providerName": "Z.ai Coding Plan", "config": {
        "group": "standard-personal", "access": {"type": "api-key", "apiKey": key},
        "api": {"type": "anthropic-messages", "baseUrl": ZAI_URL}, "personalModelIds": [model]}}
    return {"schemaVersion": 1, "config": {
        "providerConfigRules": {"providerRules": [provider]},
        "modelConfigRules": {"providerModelRules": [], "manualProviderModelRules": []},
        "defaultModelSelection": selection}}


def run_command() -> str:
    """Start zcode on the uploaded instruction; its events go to zcode.jsonl as they come."""
    return (
        "set -o pipefail; "
        f'zcode --prompt "$(cat {INSTRUCTION})" --cwd "$PWD" --mode yolo '
        f"--disallowed-tools {shlex.quote(NO_PERSON)} --output-format stream-json --no-color "
        f"2> {LOGS}/zcode.stderr.txt </dev/null | {PYTHON} -I {REMOTE_STREAM} > {LOGS}/{OUTPUT}"
    )


class ZCodeOptions(InstalledAgentOptions):
    reasoning_effort: Literal["low", "high", "max"] | None = Field(
        default=None, description="GLM's reasoning effort, as ZCode names it.")


class ZCode(BaseInstalledAgent):
    options_model = ZCodeOptions
    options: ZCodeOptions

    @staticmethod
    def name() -> str:
        return "zcode"

    def get_version_command(self) -> str | None:
        return "zcode --version"

    def parse_version(self, stdout: str) -> str:
        return stdout.strip().splitlines()[-1].strip()

    async def install(self, environment):
        if not self._version:
            raise ValueError("zcode needs a version: the launcher pins one (launch.HARNESS_VERSIONS)")
        build = build_file(self._version)
        if not build.is_file():
            raise ValueError(f"no ZCode {self._version} build at {build}: run `uv run python scripts/build_zcode.py`")
        await environment.upload_file(build, "/tmp/zcode.gz")
        note = build.with_suffix(".json")
        if note.is_file():
            await environment.upload_file(note, f"{LOGS}/zcode-build.json")
        await self.exec_as_root(environment, command=(
            "set -euo pipefail; gunzip -c /tmp/zcode.gz > /usr/local/bin/zcode; chmod 755 /usr/local/bin/zcode; "
            f"rm /tmp/zcode.gz; zcode --version | grep -Fx {shlex.quote(self._version)}"))

    @with_prompt_template
    async def run(self, instruction, environment, context):
        key = os.environ.get("ZAI_API_KEY")
        if not key:
            raise ValueError("no ZAI_API_KEY: put the GLM Coding Plan key in .env")
        if not self.model_name:
            raise ValueError("zcode needs --model, e.g. zai/GLM-5.4")
        model = self.model_name.split("/", 1)[-1]
        config = provider_config(key, model, self.options.reasoning_effort)
        await self._upload_config_text(environment, content=json.dumps(config), remote_path="/tmp/zcode-provider.json",
                                       filename="provider_config.json")
        await self._upload_config_text(environment, content=instruction, remote_path=INSTRUCTION, filename="instruction.md")
        await self.exec_as_agent(environment, command=(
            f"mkdir -p ~/.zcode/v2 {LOGS}/zcode && chmod 700 ~/.zcode ~/.zcode/v2 && "
            "install -m 600 /tmp/zcode-provider.json ~/.zcode/v2/provider_config.json && rm /tmp/zcode-provider.json"))
        await environment.upload_file(STREAM, REMOTE_STREAM)
        try:
            # ZCode's request logs go straight under the agent's logs, so they survive a stopped run.
            await self.exec_as_agent(environment, command=run_command(), env={"ZCODE_STORAGE_DIR": f"{LOGS}/zcode"})
        finally:
            try:
                await self.exec_as_agent(environment, command=f"rm -rf {NOT_RECORDS}")
            except Exception:  # noqa: BLE001 - tidying only
                self.logger.debug("could not remove zcode's tools from the logs", exc_info=True)

    def populate_context_post_run(self, context) -> None:
        output = self.logs_dir / OUTPUT
        if not output.exists():
            return
        usage = {}
        for line in output.read_text(errors="replace").splitlines():
            if '"type":"result"' in line.replace(" ", ""):
                try:
                    usage = json.loads(line).get("usage") or usage
                except ValueError:
                    continue
        if usage:
            context.n_input_tokens = usage.get("inputTokens")
            context.n_output_tokens = usage.get("outputTokens")
            context.n_cache_tokens = usage.get("cacheReadTokens")
