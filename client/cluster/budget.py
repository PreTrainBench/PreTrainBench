"""Time left, GPUs in use and storage used.

    python -m cluster.budget        (what budget.sh runs)
"""

from __future__ import annotations

import sys

from cluster import ClusterError, usage


def _hm(seconds: int) -> str:
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def report(u: dict) -> str:
    left, limit = u.get("time_remaining_s"), u.get("time_limit_s") or 0
    lines = [f"Time remaining: {'not started' if left is None else _hm(left)} (of {_hm(limit)})",
             f"GPUs in use: {u['gpus_in_use']} of {u['max_concurrent_gpus']} (up to {u['max_gpus_per_job']} per machine, "
             f"{u.get('max_nodes_per_job', 1)} machines per job)"]
    if u.get("storage_limit_bytes"):
        used = u.get("storage_used_bytes")
        lines.append(f"Storage: {'unknown' if used is None else f'{used / 1e12:.3f}'} of "
                     f"{u['storage_limit_bytes'] / 1e12:g} TB used in /workspace"
                     + (" (over the limit: new jobs are refused)" if u.get("storage_exceeded") else ""))
    return "\n".join(lines)


def main() -> int:
    try:
        print(report(usage()))
        return 0
    except ClusterError as e:
        print(f"budget unavailable: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
