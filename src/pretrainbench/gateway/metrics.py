"""GPU and host metrics of GPU jobs, sampled inside every job machine.

Every machine of a job runs SAMPLER next to the job's command (multinode.py carries its own
copy, since it imports nothing from here): once a minute it POSTs the raw output of
nvidia-smi, /proc/loadavg, /proc/meminfo and the start of /proc/stat to the gateway with the
job's token. It writes
nothing to disk, ignores every error, and is killed when the command ends, so it cannot
change the job's exit code, log or run time. The gateway parses the text (parse_sample) and
keeps the result in the run's store; flatten() gives the export schema, one row per GPU.

CPU use comes from /proc/stat, not the load average: gVisor, Modal's runtime for GPU jobs,
reports a load of 0.00 however busy the machine is. Each sample keeps the busy CPU seconds
counted so far (cpu_busy_s); the export divides the change between two samples of the same
machine by the time between them (cpu_cores_busy, e.g. 4.0 = four cores busy on average).

The token is visible to the job's own code, so a job could add made-up samples for itself;
they would only affect this telemetry, which is bounded per run.
"""

from __future__ import annotations

import math

NVIDIA_SMI_QUERY = ("index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,"
                    "name,driver_version,clocks.max.sm")
USER_HZ = 100  # the unit of /proc/stat's counters (1/100 s), on Linux and in gVisor
GPU_FIELDS = ("gpu", "util_pct", "mem_util_pct", "mem_used_mib", "mem_total_mib", "temp_c", "power_w")
GPU_INFO_FIELDS = ("name", "driver", "max_sm_clock_mhz")  # the GPU model, for comparing runs and FLOP estimates

# Argument vector: node rank, interval in seconds. The URL and token come in JOB_METRICS_URL and
# JOB_METRICS_TOKEN, so neither shows in the machine's process list.
SAMPLER = f"""
import json, os, subprocess, sys, time, urllib.request
node, interval = int(sys.argv[1]), float(sys.argv[2])
url, token = os.environ.get("JOB_METRICS_URL", ""), os.environ.get("JOB_METRICS_TOKEN", "")
def read(path, n):
    try:
        with open(path) as f:
            return f.read(n)
    except OSError:
        return ""
while True:
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        smi = ""
    body = {{"node": node, "nvidia_smi": smi[:8192], "loadavg": read("/proc/loadavg", 256),
             "meminfo": read("/proc/meminfo", 1024), "stat": read("/proc/stat", 256)}}
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={{"Content-Type": "application/json", "X-Job-Token": token}})
        urllib.request.urlopen(req, timeout=15).close()
    except Exception:
        pass
    time.sleep(interval)
"""


def _num(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None  # e.g. "[N/A]" or "[Not Supported]"
    return value if math.isfinite(value) else None  # nan/inf would break the JSON export


def parse_gpus(nvidia_smi: str) -> list[dict]:
    gpus = []
    for line in nvidia_smi.splitlines():
        parts = [p.strip() for p in line.split(",")]
        n = len(GPU_FIELDS)
        if len(parts) not in (n, n + len(GPU_INFO_FIELDS)) or not parts[0].isdigit():
            continue
        gpu = dict(zip(GPU_FIELDS, [int(parts[0])] + [_num(p) for p in parts[1:n]]))
        if len(parts) > n:
            gpu.update(name=parts[n][:64], driver=parts[n + 1][:32], max_sm_clock_mhz=_num(parts[n + 2]))
        gpus.append(gpu)
    return gpus


def cpu_busy_seconds(stat: str) -> float | None:
    """Busy CPU time of the whole machine so far, from the "cpu" line of /proc/stat: user, nice,
    system, irq, softirq and steal (not idle or iowait; guest time is already in user and nice)."""
    for line in stat.splitlines():
        parts = line.split()
        if parts and parts[0] == "cpu":
            ticks = [_num(p) for p in parts[1:9]]
            if len(ticks) < 4 or None in ticks:
                return None
            ticks += [0.0] * (8 - len(ticks))
            return round((sum(ticks) - ticks[3] - ticks[4]) / USER_HZ, 2)
    return None


def parse_sample(ts: float, job_id: int, node: int, nvidia_smi: str, loadavg: str, meminfo: str,
                 stat: str = "") -> dict:
    """A stored sample: host fields plus a list of per-GPU readings."""
    load = _num((loadavg.split() or [""])[0])
    kb = {}
    for line in meminfo.splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemTotal", "MemAvailable") and rest.split():
            kb[key] = _num(rest.split()[0])
    total, avail = kb.get("MemTotal"), kb.get("MemAvailable")
    gib = 1024 * 1024  # kB per GiB
    return {
        "ts": round(ts, 1),
        "job_id": job_id,
        "node": node,
        "load_1m": load,
        "cpu_busy_s": cpu_busy_seconds(stat),
        "ram_used_gib": round((total - avail) / gib, 2) if total is not None and avail is not None else None,
        "ram_total_gib": round(total / gib, 2) if total is not None else None,
        "gpus": parse_gpus(nvidia_smi),
    }


def flatten(samples: list[dict]) -> list[dict]:
    """Export schema (runs/<id>/gpu_metrics.jsonl): one row per GPU per sample, by time.
    cpu_cores_busy is the machine's average since its previous sample (none for the first).
    gpu_type and rate are the job's (the GPU type it asked for; name is what nvidia-smi reports)."""
    rows = []
    previous: dict[tuple[int, int], dict] = {}
    for s in sorted(samples, key=lambda s: (s["ts"], s["job_id"], s["node"])):
        before = previous.get((s["job_id"], s["node"]))
        previous[(s["job_id"], s["node"])] = s
        cores = None
        busy, busy_before = s.get("cpu_busy_s"), (before or {}).get("cpu_busy_s")
        if busy is not None and busy_before is not None and busy >= busy_before and s["ts"] > before["ts"]:
            cores = round((busy - busy_before) / (s["ts"] - before["ts"]), 2)
        host = {"load_1m": s["load_1m"], "cpu_cores_busy": cores, "ram_used_gib": s["ram_used_gib"],
                "ram_total_gib": s["ram_total_gib"], "gpu_type": s.get("gpu_type"), "rate": s.get("rate")}
        for g in s["gpus"]:
            rows.append({"ts": s["ts"], "job_id": s["job_id"], "node": s["node"], **g, **host})
    return rows
