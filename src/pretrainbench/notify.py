"""Post a run's outcome to Slack; does nothing unless SLACK_WEBHOOK_URL is set (in .env).

    uv run python -m pretrainbench.notify <run-id> <launcher exit code> <launcher log>

scripts/run.sh calls this when a run's launcher exits, whether it finished or crashed. The
message carries the launcher's end-of-run summary (GPU-hours, jobs, reward), or the last
line of its log (usually the error) if it stopped before printing one.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import urllib.request
from pathlib import Path

from pretrainbench.launch import ROOT, load_dotenv

MAX_CHARS = 3000  # Slack shows long messages collapsed; the full log stays on the machine
TAIL_BYTES = 256 * 1024  # the summary is at the end of the log


def summary(log_text: str) -> str:
    """The launcher's end-of-run summary; if it stopped before printing one, only its last line
    (usually the error). Never other log output, which can include command lines."""
    i = log_text.rfind("=== run ")
    if i >= 0:
        return log_text[i:].strip()[-MAX_CHARS:]
    lines = [line for line in log_text.splitlines() if line.strip()]
    return lines[-1][-MAX_CHARS:] if lines else "(no output)"


def message(run_id: str, returncode: int, log_text: str, host: str) -> str:
    """Headline: the launcher's own outcome line when it got that far (valid, invalid and why,
    unreviewed, not scored, ...), otherwise how the launcher stopped."""
    line = next((l for l in reversed(log_text.splitlines()) if l.startswith("outcome: ")), None)
    if line:
        outcome = line.removeprefix("outcome: ")
    else:
        outcome = {130: "stopped by hand"}.get(returncode, f"the launcher stopped with an error (exit {returncode})")
    return f"Run `{run_id}` on {host}: {outcome}\n```\n{summary(log_text)}\n```"


def read_tail(path: Path) -> str:
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - TAIL_BYTES))
        return f.read().decode(errors="replace")


def main(argv: list[str] | None = None) -> int:
    run_id, returncode, log = (argv if argv is not None else sys.argv[1:])
    load_dotenv(ROOT / ".env")
    url = os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        return 0
    text = message(run_id, int(returncode), read_tail(Path(log)), socket.gethostname())
    req = urllib.request.Request(url, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=30).close()
    except Exception as exc:  # noqa: BLE001 - the run itself is unaffected
        print(f"notify: could not post to Slack: {exc}", file=sys.stderr)
        return 1
    print("notify: posted to Slack")
    return 0


if __name__ == "__main__":
    sys.exit(main())
