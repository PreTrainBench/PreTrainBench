"""One-time setup: create the gateway's admin secret and record the admin token in .env.
Each run deploys and stops its own apps (launch.py).

    uv run python -m pretrainbench.setup
"""

from __future__ import annotations

import os
import secrets
import subprocess
import sys
from pathlib import Path

from pretrainbench.config import GATEWAY_ADMIN_SECRET
ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / ".env"


def read_env() -> dict[str, str]:
    values = {}
    if ENV.exists():
        for line in ENV.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip()
    return values


def write_env(updates: dict[str, str]) -> None:
    lines = ENV.read_text().splitlines() if ENV.exists() else []
    seen = set()
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip()
        if key in updates:
            lines[i] = f"{key}={updates[key]}"
            seen.add(key)
    lines += [f"{k}={v}" for k, v in updates.items() if k not in seen]
    ENV.write_text("\n".join(lines) + "\n")
    os.chmod(ENV, 0o600)


def main() -> int:
    from pretrainbench.launch import load_dotenv

    load_dotenv(ENV)  # MODAL_PROFILE / MODAL_ENVIRONMENT select the workspace and environment
    env = read_env()
    token = env.get("GATEWAY_ADMIN_TOKEN") or secrets.token_urlsafe(32)
    print("creating Modal secret", GATEWAY_ADMIN_SECRET)
    subprocess.run(["modal", "secret", "create", "--force", GATEWAY_ADMIN_SECRET, f"ADMIN_TOKEN={token}"],
                   check=True, stdout=subprocess.DEVNULL)
    write_env({"GATEWAY_ADMIN_TOKEN": token})
    print("admin token saved to .env")
    return 0


if __name__ == "__main__":
    sys.exit(main())
