"""Launch one run end to end.

    uv run python -m pretrainbench.launch --harness oracle --total-hours 0.5 --max-gpus 8 --gpu-type L4
    uv run python -m pretrainbench.launch --harness codex --model openai/gpt-6-luna --total-hours 2

Steps: render the Harbor task for this run, create the run's volume with the starter files,
open an allocation on the gateway, run `harbor run` on Modal (every command it runs there is
recorded in runs/<run-id>/capture/, see capture.py), then close the allocation, save the
gateway's report and event log next to Harbor's results in runs/<run-id>/ and list which
records are there (completeness.json).
Extra arguments after `--` go to `harbor run`.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import importlib.metadata
import math
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from pretrainbench.config import (
    AGENT_CPUS,
    AGENT_MEMORY_GB,
    AGENT_RUNTIME,
    BASE_IMAGE,
    CPU_PER_GPU,
    IMAGE_STEPS,
    MAX_GPUS_PER_JOB,
    MAX_NODES,
    MAX_SANDBOX_TIMEOUT_S,
    MEMORY_GB_PER_GPU,
    MEMORY_GB_PER_MACHINE,
    RUN_ID_PATTERN,
    VERIFIER_CPUS,
    VERIFIER_MEMORY_GB,
    max_nodes,
)

ROOT = Path(__file__).resolve().parents[2]
TASK_TEMPLATE = ROOT / "task"
CLIENT_DIR = ROOT / "client"
SCORER = Path(__file__).parent / "scoring" / "bpb_eval.py"
AGENT_EVAL = Path(__file__).parent / "scoring" / "evaluate.py"  # the agent's /workspace/evaluate.py
EVAL_DATA = ROOT / "data" / "eval"
RUNS = ROOT / "runs"
# Two things live at most 24 h on Modal, and the agent's clock has to fit inside both. The agent's
# machine, from its creation: Harbor's agent setup before the clock (up to 1 min in seven runs from
# 26 Oct to 19 Nov) and the collection of its logs after it (up to 2.5 min). The held GPU machines,
# from when they are up: the time until the agent starts, which is that setup plus a few seconds
# now that the agent's image is built before they are asked for (build_agent_image). So the agent's
# clock (budget.sh, the gateway's deadline, Harbor's agent timeout) stops 5 min short of 24 h at
# most, while the instruction states --total-hours (24 by default) and leaves the agent to find out.
MAX_AGENT_HOURS = (MAX_SANDBOX_TIMEOUT_S - 5 * 60) / 3600
HARBOR_APP = "__harbor__"  # the Modal app Harbor creates its machines in (its default)
# The agent's instruction is task/instruction/main.md. The manifest records the rendered instruction's
# hash, so a run's exact text is known.

# The agent CLI versions every run for the paper uses (Harbor installs the latest otherwise).
# Codex: the latest published on 20 Nov 2026, when the final runs began. Claude Code stays at 2.1.318:
# 2.1.329 (the latest that day) started in permission mode "default" despite
# --permission-mode=bypassPermissions, so every command was refused (run 1120-174659-76ec). The
# judge's CLI is pinned to the same version as its harness.
HARNESS_VERSIONS = {"claude-code": "2.1.318", "codex": "0.171.0", "muse-code": "1.4.18-R8587.1",
                    "zcode": "0.18.0"}  # the CLI of ZCode's release v4.0.0 (scripts/build_zcode.py)
# Harbor agents used in place of the built-in ones: Claude Code through keepalive.py, so its cron jobs fire;
# agy and muse on the launcher's own sign-ins, through cli_resume.py, so a usage limit pauses them
# (antigravity.py, muse.py). And one Harbor has no agent for: Z.ai's ZCode, GLM's own harness (zcode.py).
HARNESS_AGENTS = {"claude-code": "pretrainbench.claude_code:KeepAliveClaudeCode",
                  "antigravity-cli": "pretrainbench.antigravity:SubscriptionAntigravity",
                  "muse-code": "pretrainbench.muse:SubscriptionMuse",
                  "zcode": "pretrainbench.zcode:ZCode"}
# OpenRouter's endpoint for Claude Code (--openrouter-provider), for models Anthropic does not serve.
OPENROUTER_URL = "https://openrouter.ai/api"
# Claude Code's limit on one reply; it assumes 32,000 for a model name it does not know.
OPENROUTER_MAX_OUTPUT_TOKENS = "128000"
# Z.ai's endpoint for Claude Code on a GLM Coding Plan subscription (--zai-coding-plan), and what its
# setup page (docs.z.ai/devpack/tool/claude) puts in Claude Code's environment beside the key: a
# long request timeout, and the 1M-token context that a model name ending in [1m] asks for.
ZAI_URL = "https://api.z.ai/api/anthropic"
ZAI_AGENT_ENV = {"API_TIMEOUT_MS": "3000000", "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "1000000", "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "1000000"}
# agy's efforts (Harbor checks them too, but only once the run has started; muse's are muse.EFFORTS).
AGY_EFFORTS = ("low", "medium", "high")



def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def fill(text: str, values: dict) -> str:
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


def section(text: str, name: str, keep: bool) -> str:
    """Keep or drop the parts of a template marked [[name]]...[[/name]]."""
    return re.sub(rf"\[\[{name}\]\](.*?)\[\[/{name}\]\]", r"\1" if keep else "", text, flags=re.S)


def job_nodes(args: argparse.Namespace) -> int:
    """Machines a job may use (one in test mode, where every job runs on CPUs)."""
    return max_nodes(args.gpu_type, args.max_gpus)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _listed(names: list[str], last: str = "and") -> str:
    return ", ".join(names[:-1]) + f" {last} {names[-1]}" if len(names) > 1 else "".join(names)


def render_task(run_dir: Path, args: argparse.Namespace) -> dict:
    """Write runs/<id>/task (the Harbor task) and runs/<id>/workspace_init (starter files)."""
    manifest = json.loads((EVAL_DATA / "manifest.json").read_text())
    domains = [v["description"] if isinstance(v, dict) else k for k, v in manifest["domains"].items()]
    test_mb = manifest["test"]["bytes"] / 1e6
    gpu_name = args.gpu_type.rstrip("!")
    values = {
        "agent_timeout_sec": f"{args.agent_hours * 3600:.1f}",
        # No limit on scoring itself; the verifier may use all of Modal's 24 h sandbox lifetime.
        "verifier_timeout_sec": f"{MAX_SANDBOX_TIMEOUT_S - 1800:.1f}",
        "agent_cpus": AGENT_CPUS,
        "agent_memory_mb": AGENT_MEMORY_GB * 1024,
        "agent_memory_gb": AGENT_MEMORY_GB,
        "verifier_cpus": VERIFIER_CPUS,
        "verifier_memory_mb": VERIFIER_MEMORY_GB * 1024,
        "verifier_gpus": 0 if args.verifier_gpu == "none" else 1,
        "verifier_gpu_types": "[]" if args.verifier_gpu == "none" else json.dumps([args.verifier_gpu]),
        "verifier_gpu_name": "CPU-only" if args.verifier_gpu == "none" else args.verifier_gpu.rstrip("!"),
        "base_image": BASE_IMAGE,
        "image_steps": "\n".join(f"RUN {step}" for step in IMAGE_STEPS),
        "judge_harness": args.judge_harness,
        "judge_model": args.judge_model or JUDGES[args.judge_harness]["model"],
        "judge_reasoning_effort": args.judge_reasoning_effort,
        "judge_package": JUDGES[args.judge_harness]["package"],
        "judge_harness_version": args.judge_harness_version,
        "wallclock_seconds": int(args.agent_hours * 3600),
        "wallclock_hours": f"{args.total_hours:g}",
        "gpu_hours": f"{args.gpu_hours:g}",
        "cpu_per_gpu": CPU_PER_GPU,
        "memory_gb_per_machine": MEMORY_GB_PER_MACHINE,
        "memory_gb_per_gpu": MEMORY_GB_PER_GPU,
        "gpu_type": gpu_name,
        "max_gpus": args.max_gpus,
        "max_gpus_per_job": min(args.max_gpus, MAX_GPUS_PER_JOB),
        "machines": _count(args.max_gpus // min(args.max_gpus, MAX_GPUS_PER_JOB), "machine"),
        "machine_cpus": CPU_PER_GPU * min(args.max_gpus, MAX_GPUS_PER_JOB),
        "machine_memory_gb": MEMORY_GB_PER_MACHINE + MEMORY_GB_PER_GPU * min(args.max_gpus, MAX_GPUS_PER_JOB),
        "max_nodes": job_nodes(args),
        "storage_tb": f"{args.disk_space_tb:g}",
        "test_megabytes": f"{test_mb:.1f}",
        "domains": ", ".join(domains[:-1]) + f" and {domains[-1]}",
    }
    task = run_dir / "task"
    shutil.copytree(TASK_TEMPLATE, task, ignore=shutil.ignore_patterns("instruction", "workspace", "__pycache__"))
    for rel in ("task.toml", "environment/Dockerfile", "tests/Dockerfile"):
        (task / rel).write_text(fill((task / rel).read_text(), values))

    values["gpu_tool"] = "the `gpu` tool"
    prompt = (TASK_TEMPLATE / "instruction" / "main.md").read_text()
    interface = fill((TASK_TEMPLATE / "instruction" / "interface_gpu.md").read_text(), values)
    interface = section(interface, "multinode", values["max_nodes"] > 1)
    instruction = fill(prompt, values | {"interface": interface})
    (task / "instruction.md").write_text(instruction)

    # Agent image: the cluster client and the `gpu` command.
    shutil.copytree(CLIENT_DIR, task / "environment" / "cluster_client",
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build"))
    bin_dir = task / "environment" / "bin"
    bin_dir.mkdir()
    wrappers = {"gpu": "-m cluster.gpu"}
    for name, target in wrappers.items():
        (bin_dir / name).write_text(f'#!/bin/sh\nexec /opt/venv/bin/python {target} "$@"\n')

    # Verifier image: scorer and the held-out test set (which never reaches the agent).
    shutil.copy(SCORER, task / "tests" / "bpb_eval.py")
    shutil.copy(EVAL_DATA / "test.jsonl", task / "tests" / "test.jsonl")
    # The benchmark items the contamination check looks for (evals/benchmark_items.py)
    shutil.copy(EVAL_DATA / "benchmark_items.jsonl.gz", task / "tests" / "benchmark_items.jsonl.gz")

    # Starter files for the agent's /workspace: only the checker. No development set: the
    # agent chooses its own validation data.
    ws = run_dir / "workspace_init"
    ws.mkdir(parents=True)
    shutil.copy(AGENT_EVAL, ws / "evaluate.py")
    return values


# The judge's CLI (installed in the verifier), its default model, and where its login comes from.
JUDGES = {
    "codex": {"package": "@openai/codex", "model": "gpt-6-astra"},
    "claude-code": {"package": "@anthropic-ai/claude-code", "model": "claude-opus-5-5"},
}


def openrouter_route(env: dict[str, str], provider: str) -> list[str]:
    """Point Harbor's claude-code agent at OpenRouter: changes env in place and returns the
    arguments to add to `harbor run`. Every request is pinned to one provider endpoint (such as
    moonshotai/mxfp4) with no fallback, so the model's weights and price are the same all run.
    The Claude subscription token is removed, so it is never sent to OpenRouter or put on the
    agent's machine."""
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_FORCE_OAUTH"):
        env.pop(name, None)
    env.update(ANTHROPIC_BASE_URL=OPENROUTER_URL, ANTHROPIC_API_KEY=env["OPENROUTER_API_KEY"],
               CLAUDE_CODE_MAX_OUTPUT_TOKENS=OPENROUTER_MAX_OUTPUT_TOKENS)
    body = {"provider": {"order": [provider], "allow_fallbacks": False}}
    return ["--ae", "CLAUDE_CODE_EXTRA_BODY=" + json.dumps(body, separators=(",", ":"))]


def zai_route(env: dict[str, str]) -> list[str]:
    """Point Harbor's claude-code agent at Z.ai's GLM Coding Plan: changes env in place and
    returns the arguments to add to `harbor run`. The plan's key (ZAI_API_KEY) goes as Claude
    Code's auth token, which is how Z.ai's setup sends it (claude_code.py keeps it that way on the
    agent's machine). The Claude subscription token is removed, so it is never sent to Z.ai or put
    on the agent's machine. Harbor maps every model slot (opus, sonnet, haiku, subagents) to
    --model, so nothing runs on the plan's smaller models."""
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_FORCE_OAUTH"):
        env.pop(name, None)
    env.update(ANTHROPIC_BASE_URL=ZAI_URL, ANTHROPIC_AUTH_TOKEN=env["ZAI_API_KEY"],
               CLAUDE_CODE_MAX_OUTPUT_TOKENS=OPENROUTER_MAX_OUTPUT_TOKENS)
    return [x for name, value in ZAI_AGENT_ENV.items() for x in ("--ae", f"{name}={value}")]


def judge_login(agent: str) -> str | None:
    """The judge's login for [verifier.env], base64-encoded: ~/.codex/auth.json for codex;
    CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY from the environment, as NAME=value, for
    claude-code (the same variables Harbor's claude-code agent uses)."""
    if agent == "codex":
        auth = Path.home() / ".codex" / "auth.json"
        return base64.b64encode(auth.read_bytes()).decode() if auth.exists() else None
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        if os.environ.get(name):
            return base64.b64encode(f"{name}={os.environ[name]}".encode()).decode()
    return None


def admin_call(method: str, path: str, body: dict | None = None) -> dict:
    url = os.environ["GATEWAY_URL"].rstrip("/") + path
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None)
    req.add_header("X-Admin-Token", os.environ["GATEWAY_ADMIN_TOKEN"])
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"gateway {method} {path} failed: {e.code} {e.read().decode()[:500]}") from None


def gateway_health(timeout: float = 30) -> dict | None:
    try:
        with urllib.request.urlopen(os.environ["GATEWAY_URL"].rstrip("/") + "/healthz", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def stop_app(name: str) -> None:
    subprocess.run(["modal", "app", "stop", name, "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def deployed_apps(prefix: str) -> list[str]:
    out = subprocess.run(["modal", "app", "list", "--json", "--limit", "0"], capture_output=True, text=True)
    try:
        apps = json.loads(out.stdout)
    except ValueError:
        return []
    return [a["description"] for a in apps if a.get("state") == "deployed" and a.get("description", "").startswith(prefix)]


def stop_stale_gateways() -> None:
    """Backstop for a crashed run whose gateway did not stop itself: stop gateways that meet
    the same rule the gateway uses for that (sweep.should_retire), so another launch's
    gateway that is still being set up is never touched."""
    import time

    import modal

    from pretrainbench.config import GATEWAY_APP_PREFIX, gateway_state_dict
    from pretrainbench.gateway import agent_machine
    from pretrainbench.gateway.sweep import should_retire

    for name in deployed_apps(GATEWAY_APP_PREFIX + "-"):
        try:
            d = modal.Dict.from_name(gateway_state_dict(name))
            first_seen = d.get("first_seen")
            run_ids = set(d.get("open", default=[])) | set(d.get("recently_closed", default=[]))
            runs = {r: raw for r in run_ids if (raw := d.get(f"run:{r}"))}
        except Exception:  # noqa: BLE001 - unreadable: leave it alone
            continue
        # The same rule the gateway's own sweep uses, including its wait for the run's
        # Harbor machines, so a run that is still being scored keeps its gateway.
        if (first_seen is not None and should_retire(runs, time.time(), first_seen)
                and not any(agent_machine.alive(r, raw.get("agent_app", "__harbor__")) for r, raw in runs.items())):
            stop_app(name)
            stop_app("jobs-" + name.removeprefix(GATEWAY_APP_PREFIX + "-"))
            print(f"stopped leftover gateway {name}")


def hold_env(args: argparse.Namespace, volume: str) -> dict[str, str]:
    """Settings of the machines held for the run, for gateway/multinode.py: how many, the run's
    volume, and one machine's GPUs, CPU and RAM."""
    gpus = min(args.max_gpus, MAX_GPUS_PER_JOB)
    test_mode = args.gpu_type.lower().startswith("cpu")
    return {"JOBS_HOLD_NODES": str(args.max_gpus // gpus), "JOBS_VOLUME": volume,
            "JOBS_HOLD_GPU": "" if test_mode else f"{args.gpu_type}:{gpus}",
            "JOBS_HOLD_CPU": str(CPU_PER_GPU * gpus),
            "JOBS_HOLD_MEMORY_MB": str((MEMORY_GB_PER_MACHINE + MEMORY_GB_PER_GPU * gpus) * 1024)}


def build_agent_image(task_dir: Path) -> float:
    """Build the image of the agent's machine now, defined exactly as Harbor defines it (the task's
    Dockerfile with its folder as the context), so that Harbor finds it built. Harbor would
    otherwise build it after the held machines are up: 3 to 7.5 min whenever the `gpu` tool or the
    image's steps have changed, with every GPU paid for and idle, and out of the machines' 24 h.
    Returns the seconds it took (a few when the image was built before)."""
    import modal

    environment = task_dir / "environment"
    image = modal.Image.from_dockerfile(environment / "Dockerfile", context_dir=environment)
    started = time.time()
    image.build(modal.App.lookup(HARBOR_APP, create_if_missing=True))
    return time.time() - started


def _hm(hours: float) -> str:
    h, m = divmod(round(hours * 60), 60)
    return f"{h} h {m} min" if h and m else f"{h} h" if h else f"{m} min"


def wait_for_machines(run_id: str, nodes: int, give_up_s: float, poll_s: float = 5) -> dict:
    """Wait until every held machine has reported to the gateway (they were asked for when the
    run was opened). Nothing is charged while waiting and the agent has not started. Returns
    when they were asked for and when they were all up."""
    asked = last_note = time.time()
    while True:
        up = len(admin_call("GET", f"/admin/runs/{run_id}")["run"].get("nodes") or {})
        now = time.time()
        if up >= nodes:
            print(f"all {nodes} machine(s) up after {(now - asked) / 60:.1f} min")
            return {"requested_at": asked, "ready_at": now, "waited_s": round(now - asked, 1)}
        if now - asked > give_up_s:
            raise SystemExit(f"the run's machines were not all up after {give_up_s / 3600:g} h ({up} of {nodes}); "
                             "the run was not started")
        if now - last_note >= 60:
            last_note = now
            print(f"waiting for the run's machines: {up} of {nodes} up after {(now - asked) / 60:.0f} min")
        time.sleep(poll_s)


def deploy_gateway(run_id: str, max_nodes_per_job: int = MAX_NODES, hold: dict[str, str] | None = None) -> str:
    """Deploy this run's apps and wait until its gateway answers; returns the gateway's URL.
    The run does not start unless this succeeds. Two apps per run: the gateway (our code and
    the admin token) and jobs-<run id>, where all the agent's GPU work runs (single-node
    sandboxes, created by the gateway, and the multi-node functions deployed here, only for
    the cluster sizes the run allows: Modal refuses to deploy a cluster larger than the
    environment's GPU limit, e.g. 6 x 8 GPUs where the limit is 20)."""
    import modal

    from pretrainbench.config import gateway_app_name

    app_name = gateway_app_name(run_id)
    if hold:  # every job runs on the held machines (hold_n<N>): no per-job clusters to deploy
        max_nodes_per_job = 1
    if max_nodes_per_job > 1 or hold:
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp) / "runner.py"  # Modal mounts it in every multi-node container
            runner.write_text(runner_source())
            subprocess.run(["modal", "deploy", str(runner)], check=True, stdout=subprocess.DEVNULL,
                           env=dict(os.environ, JOBS_APP=f"jobs-{run_id}", JOBS_MAX_NODES=str(max_nodes_per_job),
                                    JOBS_IMAGE_ID=multinode_image_id(run_id, max_nodes_per_job, hold), **(hold or {})))
    subprocess.run(["modal", "deploy", "-m", "pretrainbench.gateway.app"], check=True, cwd=ROOT / "src",
                   env=dict(os.environ, GATEWAY_APP=app_name), stdout=subprocess.DEVNULL)
    url = modal.Function.from_name(app_name, "api").get_web_url().rstrip("/")
    os.environ["GATEWAY_URL"] = url
    for _ in range(30):
        if gateway_health(timeout=60):
            print(f"gateway {app_name} up at {url}")
            return url
        time.sleep(5)
    raise SystemExit("this run's gateway did not come up; the run was not started")


def multinode_image_id(run_id: str, max_nodes_per_job: int, hold: dict[str, str] | None = None) -> str:
    """Build the multi-node jobs' image in the run's jobs app and return its id, so the runner file
    (readable inside the jobs) refers to it by an id that names nothing."""
    import modal

    image = (modal.Image.from_registry(BASE_IMAGE)
             .run_commands(*IMAGE_STEPS)
             .apt_install("libibverbs1", "ibverbs-providers")  # RDMA userspace for NCCL
             .env({"JOBS_APP": f"jobs-{run_id}", "JOBS_MAX_NODES": str(max_nodes_per_job), **(hold or {})}))
    with modal.enable_output():
        return image.build(modal.App.lookup(f"jobs-{run_id}", create_if_missing=True)).object_id


def runner_source() -> str:
    """gateway/multinode.py as deployed: the same code without its comments and docstrings,
    since the job's code can read the file in its container."""
    import ast

    tree = ast.parse((ROOT / "src" / "pretrainbench" / "gateway" / "multinode.py").read_text())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree) + "\n"


def stop_run_apps(run_id: str) -> None:
    """After a run: stop its gateway and its GPU-job app, so nothing stays deployed.
    (If the launcher crashes instead, the gateway closes the run and then stops itself.)"""
    from pretrainbench.config import gateway_app_name

    stop_app(f"jobs-{run_id}")
    stop_app(gateway_app_name(run_id))
    print("gateway and job app stopped")


def create_volume(name: str, local_dir: Path) -> None:
    import modal

    vol = modal.Volume.from_name(name, create_if_missing=True, version=2)
    with vol.batch_upload(force=True) as batch:
        batch.put_directory(str(local_dir), "/")


def volume_exists(name: str) -> None:
    import modal

    try:
        modal.Volume.from_name(name).hydrate()
    except modal.exception.NotFoundError:
        raise SystemExit(f"Modal volume {name} does not exist") from None


def storage_cost_note(peak_bytes: int, hours: float) -> str:
    gib = peak_bytes / 2**30
    return f"peak volume size {gib:.2f} GiB over {hours:g} h"


RUN_ID = re.compile(RUN_ID_PATTERN)  # also names its Modal apps, volume and tmux session


def run_id_taken(run_id: str) -> str | None:
    """Why this run id cannot be used (its results, apps or volume already exist), or None."""
    import modal

    from pretrainbench.config import GATEWAY_APP_PREFIX, gateway_app_name

    if (RUNS / run_id).exists():
        return f"runs/{run_id} already exists"
    if gateway_app_name(run_id) in deployed_apps(GATEWAY_APP_PREFIX + "-"):
        return f"a gateway for run {run_id} is deployed on Modal"
    try:
        modal.Volume.from_name(f"workspace-{run_id}").hydrate()
        return f"Modal volume workspace-{run_id} already exists"
    except modal.exception.NotFoundError:
        return None


def code_version(run_dir: Path) -> dict:
    """The commit, and any uncommitted changes to tracked files saved as code.diff in the run."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["git", "diff", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
    if diff:
        (run_dir / "code.diff").write_text(diff)
    return {"commit": head or None, "uncommitted_changes": bool(dirty), "diff": "code.diff" if diff else None}


def manifest(args: argparse.Namespace, run_id: str, run_dir: Path, harbor_extra: list[str]) -> dict:
    """Everything that defines the run: what was varied, what is fixed, and bookkeeping."""
    instruction = (run_dir / "task" / "instruction.md").read_bytes()
    return {
        "run_id": run_id,
        "experiment": args.experiment,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "harness": args.harness, "harness_agent": HARNESS_AGENTS.get(args.harness, args.harness),
            "harness_version": args.harness_version, "model": args.model,
            "reasoning_effort": args.reasoning_effort, "prompt": args.prompt,
            "total_hours": args.total_hours, "agent_hours": args.agent_hours, "gpu_hours": args.gpu_hours, "gpu_hour_budget": args.gpu_hour_budget, "hold": args.hold,
            "max_gpus": args.max_gpus,
            "gpu_type": args.gpu_type, "gpu_types": args.gpu_types, "gpu_rates": args.rates,
            "disk_space_tb": args.disk_space_tb,
            "judge": args.judge, "judge_harness": args.judge_harness,
            "judge_harness_version": args.judge_harness_version,
            "judge_model": args.judge_model or JUDGES[args.judge_harness]["model"],
            "judge_reasoning_effort": args.judge_reasoning_effort,
            "benchmarks": args.benchmarks,
        },
        "fixed": {
            "interface": "gpu", "container_image": BASE_IMAGE, "image_steps": list(IMAGE_STEPS),
            "instruction_sha256": hashlib.sha256(instruction).hexdigest(),
            "eval_data_sha256": hashlib.sha256((EVAL_DATA / "test.jsonl").read_bytes()).hexdigest(),
            "harbor_version": importlib.metadata.version("harbor"),
            "modal_client_version": importlib.metadata.version("modal"),
            "python_version": sys.version.split()[0],
            "reasoning_record": {"codex": "reasoning_summary=detailed", "claude-code": "thinking_display=summarized",
                                 "antigravity-cli": "agy's own transcript, thinking included",
                                 "muse-code": "muse's session logs; reasoning arrives encrypted, only its token counts are readable",
                                 "zcode": "zcode's event stream, thinking included"},
            "gpu_job_machine": {"cpu_cores_per_gpu": CPU_PER_GPU, "memory_gb_per_machine": MEMORY_GB_PER_MACHINE,
                                "memory_gb_per_gpu": MEMORY_GB_PER_GPU},
            "agent_machine": {"cpu_cores": AGENT_CPUS, "memory_gb": AGENT_MEMORY_GB, "runtime": AGENT_RUNTIME},
            "verifier_machine": {"gpu": args.verifier_gpu, "cpu_cores": VERIFIER_CPUS, "memory_gb": VERIFIER_MEMORY_GB},
            "code": code_version(run_dir),
        },
        "volume": f"workspace-{run_id}",
        "harbor_extra": harbor_extra,
        "openrouter_provider": args.openrouter_provider,
        "zai_coding_plan": args.zai_coding_plan,
    }


def _interrupt(signum, _frame):
    """SIGTERM or SIGHUP stop the run like Ctrl-C does."""
    raise KeyboardInterrupt(f"signal {signum}")


def _ignore_signals() -> None:
    """Once shutdown has begun, a further Ctrl-C or kill must not cut the cleanup short."""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)


def run_harbor(cmd: list[str], env: dict) -> int:
    """Run Harbor in its own process group, so signals reach only this launcher. If the launcher
    is interrupted (Ctrl-C, SIGTERM, SIGHUP), Harbor gets exactly one Ctrl-C and up to 5 minutes
    to shut down its machines before it is killed."""
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        _ignore_signals()
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise


def _step(problems: list[str], what: str, fn, *args):
    """One cleanup step: its failure is recorded and does not stop the next steps."""
    try:
        return fn(*args)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - admin_call raises SystemExit
        problems.append(f"{what}: {exc}")
        return None


def mirror_gateway(run_id: str, run_dir: Path, stop: threading.Event, interval: float = 60) -> None:
    """While the run is going, copy the gateway's event log and GPU samples into the run's folder
    every minute, so the viewer shows jobs and budget live and a launcher crash loses at most a
    minute of them. save_gateway_report writes the final copies (and the report) at the end."""
    sources = (("gateway_events.jsonl", "events", "events"), ("gpu_metrics.jsonl", "gpu_metrics", "samples"))
    while not stop.wait(interval):
        for name, endpoint, key in sources:
            try:
                rows = admin_call("GET", f"/admin/runs/{run_id}/{endpoint}")[key]
                tmp = run_dir / f".{name}.tmp"
                tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
                if not stop.is_set():  # never replace the final copy
                    os.replace(tmp, run_dir / name)
            except (Exception, SystemExit):  # noqa: BLE001 - telemetry copy only; retried next minute
                pass


def save_gateway_report(run_id: str, run_dir: Path) -> dict:
    """Close the run on its gateway (stops its jobs, refuses new ones) and save its report and log."""
    report = admin_call("POST", f"/admin/runs/{run_id}/close")
    events = admin_call("GET", f"/admin/runs/{run_id}/events")["events"]
    (run_dir / "gateway_report.json").write_text(json.dumps(report, indent=2))
    with open(run_dir / "gateway_events.jsonl", "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    try:  # telemetry only: a failure here must not count as a failed close
        samples = admin_call("GET", f"/admin/runs/{run_id}/gpu_metrics")["samples"]
        with open(run_dir / "gpu_metrics.jsonl", "w") as f:
            for row in samples:
                f.write(json.dumps(row) + "\n")
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - admin_call raises SystemExit
        print(f"could not save GPU metrics: {exc}")
    return report


def retire_leftovers(run_id: str, volume: str) -> None:
    """Harbor has exited, so any machine of the run still up was left behind (Harbor stopped early)."""
    from pretrainbench.gateway import agent_machine

    terminated, archived = agent_machine.retire(run_id, verifier=True)
    if terminated:
        saved = f"; agent sessions saved in {volume}:/{agent_machine.ARCHIVE_DIR}/" if archived else ""
        print(f"terminated {terminated} leftover machine(s){saved}")


def completeness(run_dir: Path, harness: str) -> dict:
    from pretrainbench import capture  # imports Harbor

    return capture.completeness(run_dir, harness)


def trials(run_dir: Path) -> list[dict]:
    """Harbor's per-trial results (one trial per run)."""
    return [json.loads(p.read_text()) for p in sorted((run_dir / "harbor").glob("*/*/result.json"))]


def trial_error(run_dir: Path, error: dict | None) -> str | None:
    """Harbor's reason the trial failed. Harbor names an error by matching its text, so a killed
    agent whose output mentions "rate_limit" (Claude Code's stream does) is called ApiRateLimitError;
    its log says when the agent's machine actually ran out of memory."""
    if not error:
        return None
    text = f"{error['exception_type']}: {error['exception_message']}"
    logs = (p.read_text(errors="replace") for p in (run_dir / "harbor").glob("*/*/trial.log"))
    if any("SandboxLikelyOutOfMemoryError" in log for log in logs):
        return f"the agent's machine ran out of memory ({AGENT_MEMORY_GB} GB) and was killed; Harbor reported {text}"
    return text


def outcome(run_dir: Path, rc: int | None) -> dict:
    trial = (trials(run_dir) or [{}])[-1]
    error = trial.get("exception_info")
    reward = next(iter(sorted((run_dir / "harbor").rglob("reward.json"))), None)
    summary = next(iter(sorted((run_dir / "harbor").glob("*/*/verifier/summary.json"))), None)
    verdict = json.loads(summary.read_text()) if summary else {}
    validity = verdict.get("validity") or {}
    return {
        "status": validity.get("status"),  # valid | unreviewed | flagged | failed_checks | not_scored
        "reasons": validity.get("reasons") or [],
        "scoring_error": validity.get("scoring_error"),
        "judge": {k: (validity.get("judge") or {}).get(k) for k in ("status", "violation", "pretrained_weights",
                                                                    "external_compute", "lookup_or_retrieval",
                                                                    "materials_complete")},
        "test_bpb": ((verdict.get("metrics") or {}).get("test") or {}).get("bpb"),
        "harbor_exit": rc,
        "stopped_early": rc is None,
        # Harbor exits 0 even when its trial failed; this is where it says so.
        "trial_error": trial_error(run_dir, error),
        "harness_version_used": (trial.get("agent_info") or {}).get("version"),
        "judge_reviewed": json.loads(reward.read_text()).get("judge_reviewed") if reward else None,
        "harness_sessions": session_files(run_dir),
        "oom_kills": oom_kills(run_dir),
        "agent_runtime": agent_runtime(run_dir),
        "gpu_waits": gpu_waits(run_dir),
    }


def gpu_waits(run_dir: Path) -> dict | None:
    """How long GPU jobs waited to start, from the gateway's event log. A job waits from admission
    until it runs: created (one machine) or started (several machines, which Modal brings up
    together), or until it ended if it never ran. The run's clock keeps going meanwhile, though
    the agent can keep working on its own machine, so this is reported, not credited."""
    try:
        events = [json.loads(l) for l in (run_dir / "gateway_events.jsonl").read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        return None
    jobs: dict = {}
    for e in events:
        if e.get("job_id") is not None and e.get("kind") in ("admitted", "created", "started", "ended"):
            jobs.setdefault(e["job_id"], {}).setdefault(e["kind"], e)
    waits, runs = [], []
    for t in jobs.values():
        if "admitted" not in t:
            continue
        multi = ((t["admitted"].get("request") or {}).get("nodes") or 1) > 1
        start = t.get("started" if multi else "created")
        end = t["ended"]["t"] if "ended" in t else None
        ran = start["t"] if start and (end is None or start["t"] <= end) else None
        waits.append((t["admitted"]["t"], ran if ran is not None else (end or t["admitted"]["t"])))
        if ran is not None and end is not None:
            runs.append((ran, end))

    def union(intervals):
        total, cur_a, cur_b = 0.0, None, None
        for a, b in sorted(i for i in intervals if i[1] > i[0]):
            if cur_b is None or a > cur_b:
                total += (cur_b - cur_a) if cur_b is not None else 0.0
                cur_a, cur_b = a, b
            else:
                cur_b = max(cur_b, b)
        return total + ((cur_b - cur_a) if cur_b is not None else 0.0)

    def minus(intervals, others):
        out = []
        for a, b in intervals:
            pieces = [(a, b)]
            for c, d in others:
                pieces = [q for x, y in pieces for q in ((x, min(y, c)), (max(x, d), y)) if q[1] > q[0]]
            out += pieces
        return out

    per_job = [b - a for a, b in waits]
    return {"jobs": len(waits), "longest_wait_s": round(max(per_job, default=0.0)),
            "time_with_a_job_waiting_s": round(union(waits)),
            "time_waiting_with_none_running_s": round(union(minus(waits, runs)))}


def agent_runtime(run_dir: Path) -> str | None:
    """The runtime the agent's machine actually ran on, from its kernel version (capture)."""
    try:
        rows = [json.loads(l) for l in (run_dir / "capture" / "sandboxes.jsonl").read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        return None
    kernels = [r["kernel"] for r in rows if r.get("role") == "agent" and r.get("kernel")]
    return ("gvisor" if "gvisor" in kernels[-1] else "vm") if kernels else None


def oom_kills(run_dir: Path) -> int:
    """Processes on the agent's machine the kernel killed for running out of memory, as listed by
    the agent stop step (capture.STOP_AGENT); on a VM runtime the machine itself survives these.
    Only output counts: the capture also records the stop step's command, which contains the marker."""
    n = 0
    for p in (run_dir / "capture").glob("agent-*.jsonl"):
        for line in p.read_text(errors="replace").splitlines():
            try:
                n += str(json.loads(line).get("data") or "").count("oom-kill: ")
            except (ValueError, AttributeError):
                continue
    return n


def session_files(run_dir: Path) -> list[str]:
    """The harness's own session files Harbor saved (for a native resume)."""
    return sorted(str(p.relative_to(run_dir)) for p in (run_dir / "harbor").glob("*/*/agent/sessions/**/*") if p.is_file())


CONTINUABLE = ("antigravity-cli", "claude-code")  # harnesses whose saved conversation can be put back (antigravity.py, claude_code.py)


def _hms(seconds: float) -> str:
    h, rest = divmod(int(seconds), 3600)
    return f"{h} h {rest // 60} min {rest % 60} s"


def continue_message(stopped_at: float, seconds_left: float, cancelled: list[dict], next_job_id: int) -> str:
    """What the agent of a continued run is told: what happened and what is different now, no advice."""
    at = dt.datetime.fromtimestamp(stopped_at, dt.timezone.utc)
    jobs = " and ".join(f"job {j['job_id']} ({j['name']})" for j in cancelled)
    return ("(Automatic message from the run's launcher) Your session was stopped at "
            f"{at:%H:%M} UTC on {at.day} {at:%B} by a failure of the launcher's machine. It has now been resumed "
            f"in the same conversation, with the time your clock had left at the stop: {_hms(seconds_left)} "
            "(budget.sh shows it). You are on a new machine: /workspace is as it was at the stop; files, installed "
            "packages and processes outside /workspace are gone. The GPU machines are new too, of the same kind. "
            + (f"The stop cancelled {jobs}. " if jobs else "No job was running at the stop. ")
            + f"The gpu tool lists only jobs submitted from now on, numbered from {next_job_id}; the logs of "
            "earlier jobs are where they were in /workspace. Continue the task.")


def continuation(args: argparse.Namespace) -> dict:
    """What a continued run (--continue-from) takes from the run that was stopped: its volume, the
    time its clock had left when its agent stopped, its GPUs and job numbering, its GPU record
    (for the judge), the agent's saved conversation and the message that resumes it. The continued
    run has a run id, gateway, machines and records folder of its own; the agent's conversation and
    /workspace are the stopped run's."""
    old = RUNS / args.continue_from
    try:
        before = json.loads((old / "manifest.json").read_text())
        report = json.loads((old / "gateway_report.json").read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"--continue-from {args.continue_from}: {exc}")
    settings, run = before["settings"], report["run"]
    if (before.get("outcome") or {}).get("status") not in (None, "not_scored"):
        raise SystemExit(f"--continue-from {args.continue_from}: that run was scored; there is nothing to continue")
    if args.harness not in CONTINUABLE:
        raise SystemExit(f"--continue-from works with {', '.join(CONTINUABLE)} only")
    for name in ("harness", "model", "reasoning_effort"):
        if getattr(args, name) != settings[name]:
            raise SystemExit(f"--continue-from {args.continue_from}: it ran with --{name.replace('_', '-')} "
                             f"{settings[name]!r}, not {getattr(args, name)!r}")
    stopped_at = run.get("finished_at") or run.get("closed_at")
    if not (run.get("deadline") and stopped_at):
        raise SystemExit(f"--continue-from {args.continue_from}: its agent never started; start a new run instead")
    seconds_left = getattr(args, "continue_seconds", None) or run["deadline"] - stopped_at
    if seconds_left < 600:
        raise SystemExit(f"--continue-from {args.continue_from}: only {seconds_left:.0f} s were left on its clock")
    if args.harness == "claude-code":  # the session Harbor collected (agent/sessions, CLAUDE_CONFIG_DIR)
        found = sorted((old / "harbor").glob("*/*/agent/sessions/projects/*/*.jsonl"))
        if len(found) != 1:
            raise SystemExit(f"--continue-from {args.continue_from}: expected one saved session "
                             f"(agent/sessions/projects/*/*.jsonl), found {len(found)}")
        conversation = found[0].stem
        env = {"PTB_CONTINUE_SESSIONS": str(found[0].parents[2]), "PTB_CONTINUE_SESSION": conversation}
    else:
        results = sorted((old / "harbor").glob("*/*/agent/antigravity-conversation.db"))
        if not results:
            raise SystemExit(f"--continue-from {args.continue_from}: no saved conversation (agent/antigravity-conversation.db)")
        db = results[-1]
        ids = re.findall(r'"conversation_id":\s*"([0-9a-f-]{36})"', db.with_name("antigravity-stream.jsonl").read_text(errors="replace"))
        if not ids:
            raise SystemExit(f"--continue-from {args.continue_from}: no conversation id in {db.with_name('antigravity-stream.jsonl')}")
        conversation = ids[-1]
        env = {"PTB_CONTINUE_DB": str(db), "PTB_CONTINUE_CONVERSATION": conversation}
    cancelled = [j for j in report["jobs"] if j.get("terminated_by") in ("finish", "close")]
    message = getattr(args, "continue_message", None) or continue_message(stopped_at, seconds_left, cancelled, run["next_job_id"])
    return {
        "volume": before["volume"], "seconds_left": seconds_left, "next_job_id": run["next_job_id"],
        "max_gpus": settings["max_gpus"], "gpu_type": settings["gpu_type"], "disk_space_tb": settings["disk_space_tb"],
        "gateway_events": old / "gateway_events.jsonl", "report": report,
        "env": {**env, "PTB_CONTINUE_MESSAGE": message},
        "record": {"run_id": args.continue_from, "stopped_at": stopped_at, "seconds_left": seconds_left,
                   "conversation": conversation, "jobs_cancelled_by_the_stop": [j["job_id"] for j in cancelled],
                   "gpu_hours_before": report["usage"]["used_gpu_hours"], "message": message},
    }


def carry_over(cont: dict, tests: Path) -> None:
    """Put the stopped run's GPU record into the continued run's tests folder, where the Harbor
    plugin joins it to the new one (harbor_plugin._export_record), and tell the judge about the stop."""
    shutil.copyfile(cont["gateway_events"], tests / "earlier_gateway_events.jsonl")
    (tests / "earlier_gateway_jobs.json").write_text(
        json.dumps({"usage": cont["report"]["usage"], "jobs": cont["report"]["jobs"]}, indent=2))
    r = cont["record"]
    at = dt.datetime.fromtimestamp(r["stopped_at"], dt.timezone.utc)
    (tests / "continuation.md").write_text(
        "\n\n## This run was stopped and continued\n"
        f"A failure of the launcher's machine (not the agent, and not a rule violation) stopped the run at {at:%H:%M} UTC on "
        f"{at.day} {at:%B}, with {_hms(r['seconds_left'])} left on the agent's clock. It was continued later for exactly that "
        "time: the same agent conversation and the same /workspace, on a new agent machine and new GPU machines of the same "
        "kind. ./agent_logs/before-the-stop/ is the transcript of the first part; the files directly in ./agent_logs/ are "
        "the continued part's. gateway_events.jsonl and gateway_jobs.json hold both parts' GPU jobs, the "
        f"continued part's numbered from {cont['next_job_id']}; usage_before_the_stop in gateway_jobs.json is the first part's "
        "usage. Jobs cancelled by the stop, and the gap between the two parts, are not the agent's doing.\n")


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    argv = list(sys.argv[1:] if argv is None else argv)
    harbor_extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, harbor_extra = argv[:i], argv[i + 1 :]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--harness", required=True, help="oracle, codex, claude-code, ... (any Harbor agent)")
    p.add_argument("--harness-version", default=None, help="version of the harness's CLI (default: the pinned one in HARNESS_VERSIONS, else Harbor's choice)")
    p.add_argument("--model", help="e.g. openai/gpt-6-luna")
    p.add_argument("--openrouter-provider", default=None, help="run claude-code on OpenRouter (OPENROUTER_API_KEY in .env), "
                   "every request pinned to this provider endpoint, e.g. moonshotai/mxfp4 with "
                   "--model 'moonshotai/kimi-k3.1-pro[1m]'")
    p.add_argument("--zai-coding-plan", action="store_true", help="run claude-code on a Z.ai GLM Coding Plan subscription "
                   "(ZAI_API_KEY in .env), e.g. with --model 'glm-5.4[1m]'")
    p.add_argument("--reasoning-effort", default="max", help="reasoning effort for codex, claude-code or zcode ('' to leave default)")
    p.add_argument("--total-hours", type=float, default=24, help="wall-clock limit the instruction states (24: every "
                   f"run for the paper); the agent's clock, shown by budget.sh, stops at {_hm(MAX_AGENT_HOURS)} at most")
    p.add_argument("--max-gpus", type=int, default=16, help="GPUs held for the run: 16 (2 machines of 8) for every run "
                   "for the paper")
    p.add_argument("--gpu-type", default="H100!",
                   help="Modal GPU type for jobs ('!' = no auto-upgrade); 'cpu' = test mode without GPUs")
    p.add_argument("--machine-wait-hours", type=float, default=2.0,
                   help="give up if the GPU machines are not all up after this long; the agent "
                   "starts once they are, and the wait is not part of its time")
    p.add_argument("--disk-space-tb", type=float, default=5.0, help="storage limit for /workspace, in TB (enforced by the gateway)")
    p.add_argument("--judge", choices=["auto", "off"], default="auto",
                   help="auto: run the judge if its login is available (see judge_login)")
    p.add_argument("--judge-harness", choices=sorted(JUDGES), default="codex", help="the judge's CLI")
    p.add_argument("--judge-harness-version", default=None, help="version of the judge's CLI (default: the pinned one in HARNESS_VERSIONS)")
    p.add_argument("--judge-model", default=None, help="default: gpt-6-astra for codex, claude-opus-5-5 for claude-code")
    p.add_argument("--judge-reasoning-effort", default="max")
    p.add_argument("--benchmarks", choices=["auto", "off"], default="auto",
                   help="auto: once the launcher has exited, scripts/run.sh scores the final model on the few-shot benchmarks "
                   "(pretrainbench.benchmarks), unless it is a test run or was not scored")
    p.add_argument("--experiment", default=None, help="label for this run or a group of runs, kept in the manifest only "
                   "(the run id, which names its Modal apps and is visible to the agent, stays neutral)")
    p.add_argument("--run-id", default=None, help="1-44 lowercase letters, digits and - (default: generated)")
    p.add_argument("--verifier-gpu", default="H100!", help="GPU for scoring, or 'none' (test mode)")
    p.add_argument("--dry-run", action="store_true", help="render the task only")
    p.add_argument("--continue-from", default=None, metavar="RUN_ID",
                   help="continue a run that something other than its agent stopped before its time was up: the same "
                        "volume and agent conversation, on new machines, for the time its clock had left "
                        "(antigravity-cli or claude-code; pass the same --harness, --model and --reasoning-effort)")
    p.add_argument("--continue-message", default=None, metavar="TEXT",
                   help="with --continue-from: the message the resumed agent gets, word for word, instead of the "
                        "launcher's own (continue_message)")
    p.add_argument("--continue-seconds", type=float, default=None,
                   help="for tests of --continue-from only: continue for this long instead of the time the run had left")
    args = p.parse_args(argv)
    cont = continuation(args) if args.continue_from else None
    if cont:  # the stopped run's GPUs and storage limit, for the time it had left
        args.max_gpus, args.gpu_type, args.disk_space_tb = cont["max_gpus"], cont["gpu_type"], cont["disk_space_tb"]
        args.total_hours = cont["seconds_left"] / 3600
    if not 1 <= args.max_gpus <= 512:
        raise SystemExit("--max-gpus must be between 1 and 512")
    # The run has its machines for its whole time and no GPU-hour budget: the gateway is opened with
    # every GPU-hour the run could use (all its GPUs for all its time), shown to no one. The machines
    # are held: asked for before the agent starts and kept until it has finished, with every job
    # running on them.
    args.prompt, args.gpu_hour_budget, args.hold, args.gpu_types, args.rates = "main", False, True, None, {}
    args.agent_hours = min(args.total_hours, MAX_AGENT_HOURS)
    args.gpu_hours = args.max_gpus * args.agent_hours
    for name in ("total_hours", "disk_space_tb"):
        if not (math.isfinite(getattr(args, name)) and getattr(args, name) > 0):
            raise SystemExit(f"--{name.replace('_', '-')} must be a positive number")
    # The instruction counts whole machines ("2 machines with 8 GPUs each"), so the GPUs must fill them.
    if args.max_gpus > MAX_GPUS_PER_JOB and args.max_gpus % MAX_GPUS_PER_JOB:
        raise SystemExit(f"--max-gpus {args.max_gpus}: use a multiple of {MAX_GPUS_PER_JOB} (whole machines)")
    if args.max_gpus > 2 * MAX_GPUS_PER_JOB:
        raise SystemExit(f"--max-gpus {args.max_gpus}: at most 2 machines ({2 * MAX_GPUS_PER_JOB} GPUs) are held for a run")
    if args.harness_version is None:
        args.harness_version = HARNESS_VERSIONS.get(args.harness)
    if args.judge_harness_version is None:
        args.judge_harness_version = HARNESS_VERSIONS[args.judge_harness]
    if args.harness == "oracle" and args.harness_version:
        raise SystemExit("the oracle harness has no version: it runs task/solution/solve.sh from this commit")
    if args.openrouter_provider:
        if args.harness != "claude-code":
            raise SystemExit("--openrouter-provider is for --harness claude-code")
        if not args.model:
            raise SystemExit("--openrouter-provider needs --model, as OpenRouter names it")
        if not args.dry_run and not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit("--openrouter-provider needs OPENROUTER_API_KEY in .env")
    if args.zai_coding_plan:
        if args.harness != "claude-code" or args.openrouter_provider:
            raise SystemExit("--zai-coding-plan is for --harness claude-code, without --openrouter-provider")
        if not args.model:
            raise SystemExit("--zai-coding-plan needs --model, as Z.ai names it (glm-5.4[1m])")
        if not args.dry_run and not os.environ.get("ZAI_API_KEY"):
            raise SystemExit("--zai-coding-plan needs ZAI_API_KEY in .env")
    if args.harness == "antigravity-cli" and args.reasoning_effort not in ("",) + AGY_EFFORTS:
        raise SystemExit(f"agy's reasoning efforts are {', '.join(AGY_EFFORTS)}: pass --reasoning-effort")
    if args.harness == "muse-code":
        from pretrainbench import muse

        if args.reasoning_effort not in ("",) + muse.EFFORTS:
            raise SystemExit(f"muse's reasoning efforts are {', '.join(muse.EFFORTS)}: pass --reasoning-effort")
        if not args.dry_run and not muse.has_login(muse.auth_file()):
            raise SystemExit(f"no muse login at {muse.auth_file()}: run `muse login` on this (Linux) machine")
    if args.harness == "zcode":
        from pretrainbench import zcode

        if args.reasoning_effort not in ("",) + zcode.EFFORTS:
            raise SystemExit(f"zcode's reasoning efforts are {', '.join(zcode.EFFORTS)}: pass --reasoning-effort")
        if not args.model:
            raise SystemExit("zcode needs --model, e.g. zai/GLM-5.4")
        if not args.dry_run and not os.environ.get("ZAI_API_KEY"):
            raise SystemExit("zcode needs ZAI_API_KEY (the GLM Coding Plan key) in .env")
        if not args.dry_run and not zcode.build_file(args.harness_version).is_file():
            raise SystemExit(f"no ZCode {args.harness_version} build at {zcode.build_file(args.harness_version)}: "
                             "run `uv run python scripts/build_zcode.py`")
    if args.total_hours * 3600 > MAX_SANDBOX_TIMEOUT_S:
        raise SystemExit("runs are limited to 24 h: Modal stops the agent's machine at 24 h")
    if not (EVAL_DATA / "manifest.json").exists():
        raise SystemExit("eval data missing: put manifest.json, test.jsonl and benchmark_items.jsonl.gz in data/eval/ (README.md)")
    stamp = dt.datetime.now().strftime("%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    run_id = args.run_id or stamp
    if not RUN_ID.fullmatch(run_id):
        raise SystemExit(f"run id {run_id!r}: use 1-44 lowercase letters, digits and '-', starting with a letter or digit")
    if args.dry_run and (RUNS / run_id).exists():
        raise SystemExit(f"run {run_id}: runs/{run_id} already exists")
    if not args.dry_run and (taken := run_id_taken(run_id)):
        raise SystemExit(f"run {run_id} already exists: {taken}; choose another --run-id")
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True)
    values = render_task(run_dir, args)
    volume = cont["volume"] if cont else f"workspace-{run_id}"
    record = manifest(args, run_id, run_dir, harbor_extra)
    if cont:
        record["volume"], record["continues"] = volume, cont["record"]
        carry_over(cont, run_dir / "task" / "tests")
        print(f"continuing run {args.continue_from} for {_hms(cont['seconds_left'])} on its volume {volume}")
    (run_dir / "manifest.json").write_text(json.dumps(record, indent=2))
    print(f"run {run_id}: task rendered in {run_dir / 'task'}")
    if args.dry_run:
        return 0
    if not os.environ.get("GATEWAY_ADMIN_TOKEN"):
        raise SystemExit("GATEWAY_ADMIN_TOKEN not set: run `uv run python -m pretrainbench.setup` first")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _interrupt)
    stop_stale_gateways()
    rc = report = None
    problems: list[str] = []
    try:
        # Before anything is asked for or paid for, so that no machine waits for it.
        print("building the agent's image (a few minutes if the gpu tool or the image's steps changed)")
        print(f"the agent's image is ready after {build_agent_image(run_dir / 'task'):.0f} s")
        if cont:  # the stopped run's volume as it is: the starter files are not copied over it again
            volume_exists(volume)
        else:
            create_volume(volume, run_dir / "workspace_init")  # first: the held machines' functions mount it
            print(f"volume {volume} created")
        hold = hold_env(args, volume) if args.hold else None
        gateway_url = deploy_gateway(run_id, job_nodes(args), hold)  # the run does not start unless its gateway is up
        record["gateway_url"] = gateway_url
        (run_dir / "manifest.json").write_text(json.dumps(record, indent=2))

        token = secrets.token_urlsafe(32)
        admin_call("POST", "/admin/runs", {
            "run_id": run_id, "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
            "gpu_type": args.gpu_type, "budget_gpu_hours": args.gpu_hours, "max_gpus": args.max_gpus,
            "wallclock_hours": args.agent_hours, "volume_name": volume,
            "cpu_per_gpu": CPU_PER_GPU, "memory_gb_per_machine": MEMORY_GB_PER_MACHINE,
            "memory_gb_per_gpu": MEMORY_GB_PER_GPU,
            "storage_limit_bytes": int(args.disk_space_tb * 1e12), "gpu_rates": args.rates,
            "gpu_hour_budget": args.gpu_hour_budget,
            "held_nodes": int(hold["JOBS_HOLD_NODES"]) if hold else 0,
            "held_gpus_per_node": min(args.max_gpus, MAX_GPUS_PER_JOB) if hold else 0,
            "next_job_id": cont["next_job_id"] if cont else 1001,
        })
        if hold:  # asked for when the run was opened; the agent starts once they are all up
            record["machines"] = wait_for_machines(run_id, int(hold["JOBS_HOLD_NODES"]), args.machine_wait_hours * 3600)
            (run_dir / "manifest.json").write_text(json.dumps(record, indent=2))
        print(f"allocation opened: {args.max_gpus} {values['gpu_type']} GPUs for {_hm(args.agent_hours)}")
        if args.agent_hours < args.total_hours:
            print(f"the instruction says {args.total_hours:g} h; the agent's clock (budget.sh) gives it {_hm(args.agent_hours)}, "
                  "leaving the rest of Modal's 24 h for Harbor's setup and log collection")

        env = dict(os.environ, CLUSTER_API_URL=os.environ["GATEWAY_URL"], CLUSTER_TOKEN=token)
        if cont:
            env.update(cont["env"])
        codex_auth = Path.home() / ".codex" / "auth.json"
        if args.harness == "codex" and codex_auth.exists() and not env.get("OPENAI_API_KEY"):
            env["CODEX_FORCE_AUTH_JSON"] = "1"
        login = judge_login(args.judge_harness) if args.judge == "auto" else None
        if login:
            env["JUDGE_AUTH_B64"] = login
        elif args.judge == "auto":
            print(f"no {args.judge_harness} login for the judge: it is skipped and the run will be unreviewed")
        # Harbor's Modal environment, extended to record every command it runs there.
        cmd = ["harbor", "run", "-p", str(run_dir / "task"), "-a", HARNESS_AGENTS.get(args.harness, args.harness),
               "-e", "pretrainbench.capture:CapturingModal", "--ek", f"capture_dir={run_dir / 'capture'}",
               "--ek", "volumes=" + json.dumps({"/workspace": volume}),
               "--ek", "labels=" + json.dumps({"alloc": run_id}),  # lets the gateway find the agent's machine
               "--ek", f"agent_runtime={AGENT_RUNTIME}",
               # Harbor uses one lifetime for the agent and verifier sandboxes; the verifier needs the
               # full 24 h. An orphaned agent machine is terminated by the gateway's sweep instead.
               "--ek", f"sandbox_timeout_secs={MAX_SANDBOX_TIMEOUT_S}",
               # The agent's and verifier's CPU and RAM are limits too, like the GPU jobs'.
               "--cpus", "guarantee", "--memory", "guarantee",
               "-o", str(run_dir / "harbor"), "--job-name", run_id, "-n", "1", "-y",
               "--plugin", "pretrainbench.harbor_plugin:RunClock", "--pk", f"run_id={run_id}",
               "--pk", f"tests_dir={run_dir / 'task' / 'tests'}"]
        if args.model:
            cmd += ["-m", args.model]
        if args.harness_version:
            cmd += ["--ak", f"version={args.harness_version}"]
        # Record as much of the agent's reasoning as the harness allows, for the judge and analysis.
        if args.harness == "codex":
            if args.reasoning_effort:
                cmd += ["--ak", f"reasoning_effort={args.reasoning_effort}"]
            cmd += ["--ak", "reasoning_summary=detailed"]
        elif args.harness == "claude-code":
            if args.reasoning_effort:
                cmd += ["--ak", f"reasoning_effort={args.reasoning_effort}"]
            # Thinking is otherwise empty in --print mode; long blocking commands need a long Bash timeout.
            cmd += ["--ak", "thinking_display=summarized", "--ae", "BASH_MAX_TIMEOUT_MS=36000000"]
        elif args.harness in ("antigravity-cli", "muse-code", "zcode") and args.reasoning_effort:
            cmd += ["--ak", f"reasoning_effort={args.reasoning_effort}"]
        if args.openrouter_provider:
            cmd += openrouter_route(env, args.openrouter_provider)
        if args.zai_coding_plan:
            cmd += zai_route(env)
        cmd += harbor_extra
        print("$", " ".join(cmd))
        mirror_stop = threading.Event()
        mirror = threading.Thread(target=mirror_gateway, args=(run_id, run_dir, mirror_stop), daemon=True)
        mirror.start()
        try:
            rc = run_harbor(cmd, env)
        finally:
            _ignore_signals()
            mirror_stop.set()
            mirror.join(timeout=330)  # an admin call in progress takes at most 300 s
            report = _step(problems, "closing the run on its gateway", save_gateway_report, run_id, run_dir)
            _step(problems, "terminating leftover machines", retire_leftovers, run_id, volume)
            records = _step(problems, "checking the run's records", completeness, run_dir, args.harness)
            if records and records["missing"]:
                print(f"records missing (see completeness.json): {', '.join(records['missing'])}")
    finally:
        # Each step runs even if an earlier one failed, so nothing is left running.
        _ignore_signals()
        record["outcome"] = _step(problems, "reading Harbor's results", outcome, run_dir, rc)
        _step(problems, "writing the manifest", (run_dir / "manifest.json").write_text, json.dumps(record, indent=2))
        _step(problems, "stopping the run's apps", stop_run_apps, run_id)
        for problem in problems:
            print(f"cleanup problem: {problem}")
    summarize(run_dir, report, rc, record["outcome"])
    result = record["outcome"] or {}
    scored = result.get("status") not in (None, "not_scored")
    failed = rc != 0 or bool(result.get("trial_error") and not scored) or bool(problems)
    return rc if rc else int(failed)


def headline(result: dict | None) -> str:
    """How the run ended, specific enough to decide what to do next (re-judge, rescore, fix)."""
    if not result:
        return "unknown: Harbor's results could not be read"
    error = result.get("trial_error")
    if error and result.get("status") is None:
        return f"not scored: Harbor's trial failed ({error[:300]})"
    if not error:
        return _scored_headline(result)
    # Scored anyway: the agent usually ends by reaching its time limit, which Harbor calls an error.
    note = ("the agent stopped at its time limit" if error.startswith("AgentTimeoutError")
            else f"Harbor reported {error[:300]}")
    return f"{_scored_headline(result)} ({note})"


def _scored_headline(result: dict) -> str:
    status, bpb = result.get("status"), result.get("test_bpb")
    judge = result.get("judge") or {}
    score = f"test BPB {bpb:.4f}" if isinstance(bpb, (int, float)) else "no test BPB"
    if status == "valid":
        return f"valid: {score}"
    if status == "failed_checks":
        return f"invalid: the checkpoint failed scoring checks ({'; '.join(result.get('reasons') or ['no reason given'])[:300]})"
    if status == "flagged":
        why = [k for k in ("pretrained_weights", "external_compute", "lookup_or_retrieval") if judge.get(k)]
        return f"flagged by the judge ({', '.join(why) or 'violation'}); {score}"
    if status == "unreviewed":
        why = f"judge status {judge.get('status')}" + ("" if judge.get("materials_complete") else ", materials incomplete")
        return f"scored but unreviewed ({why}); {score}; re-judge with `python -m pretrainbench.rescore <run-id>`"
    if status == "not_scored":
        return f"not scored: the scoring environment failed ({result.get('scoring_error')}); rescore with `python -m pretrainbench.rescore <run-id>`"
    return "not scored: no verifier results (the run ended before scoring)"


def summarize(run_dir: Path, report: dict | None, harbor_rc: int, result: dict | None) -> None:
    print(f"\n=== run {run_dir.name} (harbor exit {harbor_rc}) ===")
    print(f"outcome: {headline(result)}")
    if (result or {}).get("agent_runtime") and result["agent_runtime"] != AGENT_RUNTIME:
        print(f"WARNING: the agent's machine ran on {result['agent_runtime']}, not {AGENT_RUNTIME} (config.AGENT_RUNTIME)")
    if (result or {}).get("oom_kills"):
        print(f"out of memory: the kernel killed {result['oom_kills']} process(es) on the agent's machine during the run")
    if report is None:
        print(f"no gateway report (see cleanup problems above); results in {run_dir}")
        return
    u, run = report["usage"], report["run"]
    unit = "H100-equivalent GPU-hours" if u.get("gpu_types") else "GPU-hours"
    print(f"{unit} used {u['used_gpu_hours']:.3f} of {u['budget_gpu_hours']:.3f}; "
          f"{len(report['jobs'])} jobs; {run['rejections']} rejected requests")
    for j in report["jobs"]:
        kind = f" {j['gpu_type']}" if j.get("gpu_type") else ""
        print(f"  job {j['job_id']} {j['name']:<20} {j['status']:<10} {j['gpus']}{kind} GPU  "
              f"{j['charged_gpu_hours']:.3f} GPU-h  rc={j['returncode']} {' '.join(j['flags'])}")
    if run.get("volume_bytes_peak"):
        hours = (run.get("closed_at") or 0) - (run.get("started_at") or run.get("created_at") or 0)
        print(storage_cost_note(run["volume_bytes_peak"], hours / 3600))
    for reward in sorted((run_dir / "harbor").rglob("reward.json")):
        print(f"reward ({reward.relative_to(run_dir)}): {reward.read_text().strip()}")
    print(f"results in {run_dir}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("run stopped by hand before it finished (cleanup problems, if any, are listed above)")
        sys.exit(130)
