"""Is this machine ready to launch runs? Lists what is in place and what is missing.

    uv run python -m pretrainbench.hostcheck          (scripts/host_setup.sh runs it)

Exits non-zero if something every run needs is missing. Agent and judge logins are listed
too, but only the ones for the agents you use matter.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from pretrainbench.antigravity import token_file
from pretrainbench.muse import auth_file, has_login
from pretrainbench.launch import EVAL_DATA, HARNESS_VERSIONS, ROOT, load_dotenv
from pretrainbench.zcode import build_file


def checks() -> tuple[list[tuple[bool, str, str]], list[tuple[bool, str, str]]]:
    """(required, optional) checks as (ok, what, how to fix)."""
    try:
        modal_ok = subprocess.run(["modal", "app", "list", "--json"], capture_output=True, timeout=60).returncode == 0
    except subprocess.TimeoutExpired:
        modal_ok = False
    required = [
        (modal_ok, "Modal login",
         "run `uv run modal token new`; set MODAL_PROFILE / MODAL_ENVIRONMENT in .env if you use them"),
        (bool(os.environ.get("GATEWAY_ADMIN_TOKEN")), "GATEWAY_ADMIN_TOKEN in .env",
         "copy your .env here, or run `uv run python -m pretrainbench.setup`"),
        (all((EVAL_DATA / f).exists() for f in ("manifest.json", "test.jsonl", "benchmark_items.jsonl.gz")),
         "held-out data and benchmark items in data/eval/",
         "copy your data/eval/ here (rsync): manifest.json, test.jsonl and benchmark_items.jsonl.gz (README.md)"),
        (shutil.which("tmux") is not None, "tmux", "install tmux"),
    ]
    optional = [
        ((Path.home() / ".codex" / "auth.json").exists(), "Codex login (~/.codex/auth.json)",
         "for codex agents or judge: install the codex CLI and log in on this machine"),
        (bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")),
         "Claude login (CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY in .env)",
         "for claude-code agents or judge: run `claude setup-token` and put the token in .env"),
        (token_file().is_file(), f"agy (Antigravity) login ({token_file()})",
         "for antigravity-cli agents: on this Linux machine, run agy and sign in with Google OAuth"),
        (has_login(auth_file()), f"Muse login ({auth_file()})",
         "for muse-code agents: on this Linux machine, run `muse login` and approve the code in any browser"),
        (bool(os.environ.get("OPENAI_API_KEY")), "OPENAI_API_KEY in .env",
         "only for codex on an API key instead of a subscription"),
        (bool(os.environ.get("OPENROUTER_API_KEY")), "OPENROUTER_API_KEY in .env",
         "only for claude-code agents on OpenRouter (--openrouter-provider)"),
        (bool(os.environ.get("ZAI_API_KEY")), "ZAI_API_KEY in .env",
         "only for GLM on a Z.ai GLM Coding Plan: zcode agents, or claude-code with --zai-coding-plan"),
        (build_file(HARNESS_VERSIONS["zcode"]).is_file(), f"ZCode build ({build_file(HARNESS_VERSIONS['zcode'])})",
         "only for zcode agents: run `uv run python scripts/build_zcode.py`"),
        (bool(os.environ.get("SLACK_WEBHOOK_URL")), "Slack notifications (SLACK_WEBHOOK_URL in .env)",
         "create a Slack incoming webhook for your channel and put its URL in .env"),
    ]
    return required, optional


def main() -> int:
    load_dotenv(ROOT / ".env")
    required, optional = checks()
    print("Needed for every run:")
    for ok, what, fix in required:
        print(f"  {'ok  ' if ok else 'MISSING'} {what}" + ("" if ok else f"\n          -> {fix}"))
    print("Logins and extras (only the ones you use):")
    for ok, what, fix in optional:
        print(f"  {'ok  ' if ok else '-   '} {what}" + ("" if ok else f"\n          -> {fix}"))
    ready = all(ok for ok, _, _ in required)
    print("ready to launch runs" if ready else "not ready yet")
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
