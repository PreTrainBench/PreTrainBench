"""Build the run viewer's data from a runs directory (read only; nothing in it is modified).

    uv run python viewer/build.py                         # runs/ -> viewer/data/
    uv run python viewer/build.py --watch                 # rebuild every 30 s while runs are live
    uv run python viewer/serve.py                         # build, serve on :8000 and keep rebuilding

Writes viewer/data/index.json (one row per run), viewer/data/<run_id>.json (the run page) and,
when there is something to show, viewer/data/<run_id>.workspace.json. The per-run schema follows
PostTrainBench's trace viewer (index_row, meta, summary, sessions, events, judge, metrics) with
PreTrainBench additions: validity, gateway (GPU jobs, rejections, budget) and gpu_metrics.

Sources per run (all optional): manifest.json (or config.json for older runs), Harbor's
harbor/<job>/<trial>/ (result.json, agent/trajectory.json in ATIF, agent/codex.txt or
agent/claude-code.txt, verifier/*.json), gateway_report.json, gateway_events.jsonl, and two
live sources: capture/agent-*.jsonl (the launcher's live capture of the harness command), agent_stream.jsonl (lines `[ISO-ts] {stream-json or codex --json event}`) and
gpu_metrics.jsonl (one sample per GPU: ts, job_id, gpu, util_pct, mem_used_mib, power_w, temp_c).
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Display names and groups for runs, by run id (viewer/labels.json): the run ids stay as they are.
LABELS_FILE = Path(__file__).resolve().parent / "labels.json"


def labels() -> dict:
    try:
        return json.loads(LABELS_FILE.read_text())
    except (OSError, ValueError):
        return {}
OUTPUT_LIMIT = 16_384  # characters kept of one tool output
JUDGE_STDOUT_LIMIT = 100_000
INLINE_FILE_LIMIT = 200_000  # workspace text files up to this size are inlined
INLINE_TOTAL_LIMIT = 4_000_000
# A run without an outcome is live until its wall-clock limit plus this much (setup, scoring)
# has passed since it was launched; after that it is "incomplete" (the launcher died).
LIVE_GRACE_S = 3 * 3600
SKIP_DIRS = {"task", "workspace_init", "__pycache__"}
NOISY_GATEWAY_EVENTS = {"exec", "volume", "sync"}  # summarised as counts, not listed
FAILED_JOB_STATUSES = {"FAILED", "ERROR", "TIMEOUT"}


# ---------- small readers ----------------------------------------------------

def read_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def read_jsonl(path: Path) -> list[dict]:
    """JSON lines, skipping any that do not parse (e.g. a half-written last line)."""
    out = []
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


STREAM_LINE = re.compile(r"^\[([^\]]+)\]\s*(\{.*)$")


def read_stream(path: Path) -> list[tuple[str | None, dict]]:
    """Agent stream lines `[ISO-ts] {json}` (or bare JSON lines, without a timestamp)."""
    out = []
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        ts, body = None, line
        if m := STREAM_LINE.match(line):
            ts, body = m.group(1).strip(), m.group(2)
        if not body.startswith("{"):
            continue
        try:
            obj = json.loads(body)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append((iso(ts) if ts else None, obj))
    return out


def read_capture_stream(run_dir: Path) -> list[tuple[str | None, dict]]:
    """The agent's stream from the launcher's live capture (capture/agent-*.jsonl, one file per
    command): the command that runs the harness (its output is tee'd to claude-code.txt or
    codex.txt), its stdout chunks joined back into lines, each stamped when its last chunk arrived."""
    for path in sorted((run_dir / "capture").glob("agent-*.jsonl"), reverse=True):
        try:
            records = [json.loads(l) for l in path.read_text(errors="replace").splitlines() if l.strip()]
        except (OSError, ValueError):
            continue
        command = (records[0].get("command") or "") if records else ""
        if "claude-code.txt" not in command and "codex.txt" not in command:
            continue
        out, buf = [], ""
        for r in records[1:]:
            if r.get("stream") != "stdout":
                continue
            buf += r.get("data") or ""
            *lines, buf = buf.split("\n")
            for line in lines:
                line = line.strip()
                if line.startswith("{"):
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        out.append((iso(r.get("t")), obj))
        return out
    return []


def iso(value) -> str | None:
    """Any timestamp (ISO string, epoch seconds or ms) as ISO-8601 UTC with a Z."""
    t = epoch(value)
    if t is None:
        return None
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def epoch(value) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value) / (1000 if value > 1e12 else 1)
    try:
        s = str(value).strip().replace(" ", "T", 1)
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return epoch(float(s))
        if s.endswith(("Z", "z")):
            s = s[:-1] + "+00:00"
        d = dt.datetime.fromisoformat(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.timestamp()
    except ValueError:
        return None


def clip(text, limit: int = OUTPUT_LIMIT) -> tuple[str, bool, int]:
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    return (text[:limit], len(text) > limit, len(text))


def num(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# ---------- run settings and Harbor results ----------------------------------

def run_settings(run_dir: Path) -> dict:
    """What defines the run, from manifest.json (current launcher) or config.json (older runs)."""
    m = read_json(run_dir / "manifest.json")
    if isinstance(m, dict):
        s, fixed = m.get("settings") or {}, m.get("fixed") or {}
        return {
            "source": "manifest", "experiment": m.get("experiment"), "created_at": m.get("created_at"),
            "harness": s.get("harness"), "harness_version": s.get("harness_version"), "model": s.get("model"),
            "reasoning_effort": s.get("reasoning_effort"), "total_hours": s.get("total_hours"),
            "gpu_hours": s.get("gpu_hours"), "max_gpus": s.get("max_gpus"), "gpu_type": s.get("gpu_type"),
            "disk_space_tb": s.get("disk_space_tb"), "interface": fixed.get("interface"),
            "judge": s.get("judge"), "judge_harness": s.get("judge_harness"), "judge_model": s.get("judge_model"),
            "verifier_gpu": (fixed.get("verifier_machine") or {}).get("gpu"),
            "code_commit": (fixed.get("code") or {}).get("commit"),
            "has_outcome": "outcome" in m, "outcome": m.get("outcome"),
        }
    c = read_json(run_dir / "config.json")
    if isinstance(c, dict):
        return {
            "source": "config", "experiment": c.get("experiment"), "created_at": None,
            "harness": c.get("harness") or c.get("agent"), "harness_version": c.get("harness_version"),
            "model": c.get("model"), "reasoning_effort": c.get("reasoning_effort"),
            "total_hours": c.get("total_hours", c.get("hours")), "gpu_hours": c.get("gpu_hours"),
            "max_gpus": c.get("max_gpus"), "gpu_type": c.get("gpu_type"),
            "disk_space_tb": c.get("disk_space_tb", c.get("storage_tb")), "interface": c.get("interface"),
            "judge": c.get("judge"), "judge_harness": "codex" if c.get("judge") else None, "judge_model": None,
            "verifier_gpu": c.get("verifier_gpu"), "code_commit": None, "has_outcome": False, "outcome": None,
        }
    return {"source": None, "has_outcome": False, "outcome": None}


def trial_dirs(run_dir: Path) -> list[Path]:
    """Harbor trial directories (harbor/<job>/<trial>/), oldest first."""
    trials = [p for p in (run_dir / "harbor").glob("*/*") if p.is_dir() and (
        (p / "agent").is_dir() or (p / "verifier").is_dir() or (p / "result.json").exists())]
    return sorted(trials, key=lambda p: (epoch((read_json(p / "result.json") or {}).get("started_at")) or 0, p.name))


def latest(trials: list[Path], rel: str) -> Path | None:
    for t in reversed(trials):
        if (t / rel).exists():
            return t / rel
    return None


# ---------- trace normalisation -------------------------------------------------
# Events take PostTrainBench's shapes: Claude Code-style {type: system|assistant|user|result,
# blocks: [...]} and Codex-style {type: codex_item, subtype: <item type>, item: {...}}.

def ev(kind: str, ts: str | None, session_idx: int, **fields) -> dict:
    return {"ts": ts, "type": kind, "session_idx": session_idx, "parent_tool_use_id": None, **fields}


def tidy_output(content) -> str:
    """Tool output as readable text. Codex's exec tool returns a Python-repr list of
    {'type': 'input_text', 'text': ...} parts, whose JSON chunks carry the command's output."""
    if isinstance(content, list):
        parts = content
    elif isinstance(content, str) and content.startswith("[{") and "'type'" in content[:40]:
        try:
            parts = ast.literal_eval(content)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return content
    else:
        return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=1)
    texts = []
    for p in parts if isinstance(parts, list) else [parts]:
        text = p.get("text") if isinstance(p, dict) else p
        if not isinstance(text, str):
            texts.append(json.dumps(p, ensure_ascii=False))
            continue
        if text.startswith("{") and '"output"' in text:
            try:
                chunk = json.loads(text)
                text = chunk.get("output", "")
                if chunk.get("exit_code") not in (None, 0):
                    text += f"\n[exit code {chunk['exit_code']}]"
            except ValueError:
                pass
        texts.append(text)
    return "".join(t if t.endswith("\n") else t + "\n" for t in texts).rstrip("\n")


def tool_result(call_id: str | None, content, is_error: bool = False) -> dict:
    text, truncated, full = clip(tidy_output(content))
    block = {"type": "tool_result", "tool_use_id": call_id, "content": text, "is_error": is_error}
    if truncated:
        block |= {"content_truncated": True, "content_full_len": full}
    return block


def message_text(message) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in message)
    return "" if message is None else str(message)


def from_atif(traj: dict, session_idx: int) -> tuple[list[dict], dict, dict]:
    """ATIF trajectory (Harbor's agent/trajectory.json) -> events, session info, usage."""
    agent = traj.get("agent") or {}
    steps = traj.get("steps") or []
    first_ts = next((iso(s.get("timestamp")) for s in steps if s.get("timestamp")), None)
    session = {"session_idx": session_idx, "session_id": traj.get("session_id"), "ts_start": first_ts,
               "model": agent.get("model_name"), "harness": agent.get("name"), "harness_version": agent.get("version"),
               "cwd": (agent.get("extra") or {}).get("cwd"), "source": "trajectory.json"}
    events = [ev("system", first_ts, session_idx, subtype="init", raw={"session_id": traj.get("session_id")})]
    for step in steps:
        ts, source = iso(step.get("timestamp")), step.get("source")
        text = message_text(step.get("message"))
        if source == "system":
            events.append(ev("system", ts, session_idx, subtype="prompt", raw={"text": clip(text, 50_000)[0]}))
        elif source == "user":
            events.append(ev("user", ts, session_idx, blocks=[{"type": "text", "text": text}]))
        else:
            blocks = []
            if step.get("reasoning_content"):
                blocks.append({"type": "thinking", "thinking": message_text(step["reasoning_content"])})
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for call in step.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": call.get("tool_call_id"), "name": call.get("function_name"),
                               "input": call.get("arguments")})
            metrics = step.get("metrics") or {}
            usage = {k: metrics.get(k) for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd")
                     if metrics.get(k) is not None}
            events.append(ev("assistant", ts, session_idx, blocks=blocks, model=step.get("model_name"), usage=usage))
            results = (step.get("observation") or {}).get("results") or []
            if results:
                events.append(ev("user", ts, session_idx,
                                 blocks=[tool_result(r.get("source_call_id"), r.get("content")) for r in results]))
    fm = traj.get("final_metrics") or {}
    extra = fm.get("extra") or {}
    usage = {"input_tokens": fm.get("total_prompt_tokens"), "output_tokens": fm.get("total_completion_tokens"),
             "cache_read_input_tokens": fm.get("total_cached_tokens"),
             "cache_creation_input_tokens": extra.get("total_cache_write_input_tokens"),
             "reasoning_output_tokens": extra.get("reasoning_output_tokens"), "cost_usd": fm.get("total_cost_usd")}
    return events, session, usage


def from_claude_stream(lines: list[tuple[str | None, dict]], first_idx: int = 0) -> tuple[list, list, dict]:
    """Claude Code `--output-format stream-json` lines -> events, sessions, usage."""
    events, sessions = [], []
    usage = Counter()
    # One claude process reports a running total cost in each result (one per turn when the session
    # stays open for its background tasks and scheduled jobs): a process's cost is its last total,
    # and a total that drops means a new process.
    cost, process_cost = 0.0, 0.0
    seen_messages: dict[str, dict] = {}
    idx = first_idx - 1
    for ts, obj in lines:
        kind = obj.get("type")
        if (kind == "system" and obj.get("subtype") == "init" and idx >= first_idx
                and obj.get("session_id") and obj.get("session_id") == sessions[-1].get("session_id")):
            events.append(ev("system", ts, idx, subtype="turn_start"))  # the same session, woken for its next turn
            continue
        if kind == "system" and obj.get("subtype") == "init" or idx < first_idx:
            idx += 1
            sessions.append({"session_idx": idx, "session_id": obj.get("session_id"), "ts_start": ts,
                             "model": obj.get("model"), "cwd": obj.get("cwd"), "harness": "claude-code",
                             "harness_version": obj.get("claude_code_version"),
                             "permission_mode": obj.get("permissionMode"), "tools": obj.get("tools") or []})
            events.append(ev("system", ts, idx, subtype="init", raw={"session_id": obj.get("session_id")}))
            if kind == "system" and obj.get("subtype") == "init":
                continue
        parent = obj.get("parent_tool_use_id")
        if kind == "assistant":
            msg = obj.get("message") or {}
            if msg.get("id") and msg.get("usage"):
                seen_messages[msg["id"]] = msg["usage"]
            events.append(ev("assistant", ts, idx, blocks=msg.get("content") or [], model=msg.get("model"),
                             usage=msg.get("usage"), parent_tool_use_id=parent, uuid=obj.get("uuid")))
        elif kind == "user":
            content = (obj.get("message") or {}).get("content")
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else []
            for b in content if isinstance(content, list) else []:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    blocks.append(tool_result(b.get("tool_use_id"), b.get("content"), bool(b.get("is_error"))))
                else:
                    blocks.append(b)
            events.append(ev("user", ts, idx, blocks=blocks, parent_tool_use_id=parent, uuid=obj.get("uuid")))
        elif kind == "result":
            u = obj.get("usage") or {}
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[k] += u.get(k) or 0
            total = obj.get("total_cost_usd") or 0.0
            if total < process_cost:
                cost += process_cost
            process_cost = total
            events.append(ev("result", ts, idx, subtype=obj.get("subtype"), duration_ms=obj.get("duration_ms"),
                             num_turns=obj.get("num_turns"), total_cost_usd=obj.get("total_cost_usd"),
                             stop_reason=obj.get("stop_reason"), usage=u,
                             result_text=clip(obj.get("result") or "", 50_000)[0]))
        elif kind == "system":
            raw = {k: obj.get(k) for k in ("subtype", "task_id", "description", "task_type", "status", "summary")
                   if obj.get(k) is not None}
            events.append(ev("system", ts, idx, subtype=obj.get("subtype"), raw=raw, parent_tool_use_id=parent))
    if not usage and seen_messages:  # no result event yet (live run): sum the messages
        for u in seen_messages.values():
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[k] += u.get(k) or 0
    cost += process_cost
    # Our convention: input_tokens counts every prompt token, cached ones included.
    total_in = usage["input_tokens"] + usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"]
    return events, sessions, {"input_tokens": total_in or None, "output_tokens": usage["output_tokens"] or None,
                              "cache_read_input_tokens": usage["cache_read_input_tokens"] or None,
                              "cache_creation_input_tokens": usage["cache_creation_input_tokens"] or None,
                              "cost_usd": cost or None}


def from_codex_stream(lines: list[tuple[str | None, dict]], first_idx: int = 0) -> tuple[list, list, dict]:
    """`codex exec --json` lines -> events, sessions, usage."""
    events, sessions = [], []
    usage = Counter()
    open_items: dict[str, tuple[str | None, int, dict]] = {}
    idx = first_idx - 1
    for ts, obj in lines:
        kind = obj.get("type")
        if kind == "thread.started" or idx < first_idx:
            idx += 1
            sessions.append({"session_idx": idx, "session_id": obj.get("thread_id"), "ts_start": ts,
                             "harness": "codex"})
            events.append(ev("system", ts, idx, subtype="init", raw={"thread_id": obj.get("thread_id")}))
            if kind == "thread.started":
                continue
        item = obj.get("item") if isinstance(obj.get("item"), dict) else None
        if kind in ("item.started", "item.updated") and item:
            open_items[item.get("id")] = (ts, idx, item)
        elif kind == "item.completed" and item:
            open_items.pop(item.get("id"), None)
            events.append(codex_item(ts, idx, item, "completed"))
        elif kind == "turn.completed":
            for k, v in (obj.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    usage[k] += v
        elif kind in ("turn.failed", "error"):
            err = obj.get("error") or {}
            events.append(ev("system", ts, idx, subtype="error",
                             raw={"message": err.get("message") if isinstance(err, dict) else obj.get("message")}))
    for ts, idx_, item in open_items.values():  # still running (live run), shown last
        events.append(codex_item(ts, idx_, item, "started"))
    return events, sessions, {"input_tokens": usage["input_tokens"] or None,
                              "output_tokens": usage["output_tokens"] or None,
                              "cache_read_input_tokens": usage["cached_input_tokens"] or None,
                              "reasoning_output_tokens": usage["reasoning_output_tokens"] or None}


def codex_item(ts: str | None, idx: int, item: dict, phase: str) -> dict:
    item = dict(item)
    if isinstance(item.get("aggregated_output"), str):
        item["aggregated_output"], truncated, full = clip(item["aggregated_output"])
        if truncated:
            item["output_truncated"], item["output_full_len"] = True, full
    return ev("codex_item", ts, idx, subtype=item.get("type"), phase=phase, item=item)


def stream_format(lines: list[tuple[str | None, dict]]) -> str | None:
    for _, obj in lines[:50]:
        kind = str(obj.get("type", ""))
        if kind in ("thread.started", "turn.started") or kind.startswith("item."):
            return "codex"
        if kind in ("assistant", "user", "result") or (kind == "system" and "subtype" in obj):
            return "claude_code"
    return None


def read_trace(run_dir: Path, trials: list[Path], harness: str | None) -> dict:
    """The agent's trace, from the best source available: the live agent stream, Harbor's ATIF
    trajectories (one session per trial), or the harness's own log without timestamps."""
    stream, source = read_capture_stream(run_dir), "capture"
    if not stream:
        stream, source = read_stream(run_dir / "agent_stream.jsonl"), "agent_stream.jsonl"
    fmt = stream_format(stream) if stream else None
    if fmt:
        events, sessions, usage = (from_codex_stream if fmt == "codex" else from_claude_stream)(stream)
        return {"events": events, "sessions": sessions, "usage": usage, "format": fmt, "source": source}
    events, sessions, usages = [], [], []
    for t in trials:
        traj = read_json(t / "agent" / "trajectory.json")
        if isinstance(traj, dict) and traj.get("steps"):
            e, s, u = from_atif(traj, len(sessions))
            events += e
            sessions.append(s)
            usages.append(u)
    if events:
        fmt = "claude_code" if "claude" in str(harness or sessions[0].get("harness") or "") else (
            "codex" if "codex" in str(harness or sessions[0].get("harness") or "") else "atif")
        return {"events": events, "sessions": sessions, "usage": sum_usage(usages), "format": fmt,
                "source": "trajectory.json"}
    for name, reader in (("codex.txt", from_codex_stream), ("claude-code.txt", from_claude_stream)):
        log = latest(trials, f"agent/{name}")
        if log:
            lines = read_stream(log)
            if lines:
                events, sessions, usage = reader(lines)
                fmt = "codex" if reader is from_codex_stream else "claude_code"
                return {"events": events, "sessions": sessions, "usage": usage, "format": fmt, "source": name}
    return {"events": [], "sessions": [], "usage": {}, "format": None, "source": None}


def sum_usage(usages: list[dict]) -> dict:
    out = {}
    for u in usages:
        for k, v in u.items():
            if isinstance(v, (int, float)):
                out[k] = (out.get(k) or 0) + v
    return out


# ---------- gateway ---------------------------------------------------------------

def end_reason(job: dict) -> str:
    status, rc, by = job.get("status"), job.get("returncode"), job.get("terminated_by")
    if status in ("PENDING", "RUNNING"):
        return "running" if status == "RUNNING" else "waiting to start"
    if status == "ERROR":
        return f"could not start: {job.get('error') or 'unknown error'}"
    if by == "user":
        return "cancelled by the agent"
    if by == "deadline" or status == "DEADLINE":
        return "killed at the run's deadline"
    if by in ("close", "finish"):
        return "stopped when the agent's session ended"
    if status == "COMPLETED":
        return "exited with code 0"
    if status == "TIMEOUT":
        return "hit its time limit"
    if "killed_externally" in (job.get("flags") or []):
        return f"killed externally (preempted or out of memory), code {rc}"
    return f"exited with code {rc}"


def short_command(command) -> str | None:
    if not command:
        return None
    text = command[-1] if isinstance(command, list) and command[:2] in (["bash", "-lc"], ["bash", "-c"], ["sh", "-c"]) \
        else " ".join(command) if isinstance(command, list) else str(command)
    return text if len(text) <= 300 else text[:297] + "..."


def jobs_from_events(events: list[dict]) -> dict[int, dict]:
    """Rebuild job records from the gateway's event log (used while the run is live, before
    gateway_report.json exists; the report overrides these when present)."""
    jobs: dict[int, dict] = {}
    for e in events:
        kind, jid, t = e.get("kind"), e.get("job_id"), e.get("t")
        if kind == "admitted" and jid is not None:
            req = e.get("request") or {}
            jobs[jid] = {"job_id": jid, "name": req.get("name") or f"job-{jid}", "gpus": req.get("gpus") or 1,
                         "nodes": req.get("nodes") or 1, "gpu_type": e.get("gpu_type"), "rate": e.get("rate") or 1.0,
                         "timeout_s": e.get("timeout_s") or req.get("timeout_s"),
                         "command": req.get("command"), "status": "PENDING", "submitted_at": t, "started_at": None,
                         "ended_at": None, "returncode": None, "reserved_gpu_hours": e.get("reserved_gpu_hours"),
                         "charged_gpu_hours": 0.0, "terminated_by": None, "error": None, "flags": []}
        job = jobs.get(jid)
        if job is None:
            continue
        if kind == "created" and not str(e.get("sandbox_id") or "").startswith("fc-") and job["started_at"] is None:
            job["started_at"], job["status"] = t, "RUNNING"
        elif kind == "started" and job["started_at"] is None:
            job["started_at"], job["status"] = t, "RUNNING"
        elif kind == "create_failed":
            job.update(status="ERROR", ended_at=t, error=e.get("error"))
        elif kind == "cancel":
            job["terminated_by"] = job["terminated_by"] or "user"
        elif kind == "ended":
            job.update(status=e.get("status"), returncode=e.get("returncode"), ended_at=t,
                       charged_gpu_hours=e.get("charged_gpu_hours") or 0.0)
    for e in events:  # the deadline stops whatever was still running then
        if e.get("kind") == "deadline":
            for job in jobs.values():
                if job["status"] in ("PENDING", "RUNNING") and (job["submitted_at"] or 0) <= e["t"]:
                    job["terminated_by"] = job["terminated_by"] or "deadline"
    return jobs


def read_gateway(run_dir: Path, settings: dict, now: float) -> dict | None:
    report = read_json(run_dir / "gateway_report.json")
    report = report if isinstance(report, dict) else {}
    events = read_jsonl(run_dir / "gateway_events.jsonl")
    if not report and not events:
        return None
    jobs = jobs_from_events(events)
    for j in report.get("jobs") or []:
        jobs[j["job_id"]] = {**jobs.get(j["job_id"], {}), **j}
    opened = next((e for e in events if e.get("kind") == "open"), {})
    run = report.get("run") or {}
    info = {k: run.get(k, opened.get(k)) for k in (
        "gpu_type", "budget_gpu_hours", "max_gpus", "wallclock_hours", "storage_limit_bytes")}
    for kind, key in (("start", "started_at"), ("finish", "finished_at"), ("close", "closed_at")):
        info[key] = run.get(key) or next((e["t"] for e in events if e.get("kind") == kind), None)
    info["created_at"] = run.get("created_at") or opened.get("t")
    info["deadline"] = run.get("deadline") or next((e.get("deadline") for e in events if e.get("kind") == "start"), None)
    info["volume_bytes_peak"] = run.get("volume_bytes_peak")
    info["budget_gpu_hours"] = info["budget_gpu_hours"] or settings.get("gpu_hours")
    info["max_gpus"] = info["max_gpus"] or settings.get("max_gpus")

    out_jobs = []
    for j in sorted(jobs.values(), key=lambda j: j["job_id"]):
        total = (j.get("gpus") or 1) * (j.get("nodes") or 1)
        out_jobs.append({
            "job_id": j["job_id"], "name": j.get("name"), "gpus": j.get("gpus"), "nodes": j.get("nodes") or 1,
            "total_gpus": total, "gpu_type": j.get("gpu_type") or None, "rate": j.get("rate") or 1.0,
            "timeout_s": j.get("timeout_s"), "submitted_at": j.get("submitted_at"),
            "started_at": j.get("started_at"), "ended_at": j.get("ended_at"), "status": j.get("status"),
            "returncode": j.get("returncode"), "reserved_gpu_hours": j.get("reserved_gpu_hours"),
            "charged_gpu_hours": j.get("charged_gpu_hours"), "terminated_by": j.get("terminated_by"),
            "error": j.get("error"), "flags": j.get("flags") or [], "end_reason": end_reason(j),
            "failed": j.get("status") in FAILED_JOB_STATUSES, "command": short_command(j.get("command")),
            "log_path": j.get("log_path"),
        })
    rejections = []
    for e in events:
        if e.get("kind") == "rejected":
            req = e.get("request") or {}
            gpus, nodes = req.get("gpus") or 1, req.get("nodes") or 1
            rejections.append({"t": e.get("t"), "name": req.get("name"), "gpus": gpus, "nodes": nodes,
                               "total_gpus": gpus * nodes, "timeout_s": req.get("timeout_s"),
                               "reason": e.get("reason")})
    usage = report.get("usage") or {}
    # Without the report (run still going): settled charges plus running jobs' time so far.
    used = sum(j["charged_gpu_hours"] or 0 if j["ended_at"] is not None else
               j["total_gpus"] * j["rate"] * max(0.0, now - j["started_at"]) / 3600 if j["started_at"] is not None
               else 0 for j in out_jobs)
    return {
        "run": info,
        "usage": usage,
        "used_gpu_hours": usage.get("used_gpu_hours", round(used, 4)),
        "budget_gpu_hours": info["budget_gpu_hours"],
        "jobs": out_jobs,
        "rejections": rejections,
        "events": [{k: v for k, v in e.items() if k not in ("request", "usage")} | (
            {"name": (e.get("request") or {}).get("name")} if e.get("request") else {})
                   for e in events if e.get("kind") not in NOISY_GATEWAY_EVENTS],
        "event_counts": dict(Counter(e.get("kind") for e in events)),
        "volume": [[e["t"], e.get("bytes")] for e in events if e.get("kind") == "volume" and e.get("bytes") is not None],
        "has_report": bool(report),
    }


def read_gpu_metrics(run_dir: Path) -> dict | None:
    """Per-job summaries of gpu_metrics.jsonl samples (one row per GPU per sample)."""
    rows = read_jsonl(run_dir / "gpu_metrics.jsonl")
    if not rows:
        return None
    by_job: dict[str, dict] = {}
    for r in rows:
        if r.get("job_id") is None:
            continue
        s = by_job.setdefault(str(r["job_id"]), {"n": 0, "util": [], "mem": [], "power": [], "temp": [],
                                                 "gpus": set(), "first": None, "last": None})
        s["n"] += 1
        s["gpus"].add((r.get("node"), r.get("gpu")))
        for key, field in (("util", "util_pct"), ("mem", "mem_used_mib"), ("power", "power_w"), ("temp", "temp_c")):
            if (v := num(r.get(field))) is not None:
                s[key].append(v)
        t = epoch(r.get("ts"))
        if t is not None:
            s["first"] = t if s["first"] is None else min(s["first"], t)
            s["last"] = t if s["last"] is None else max(s["last"], t)
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731
    return {"samples": len(rows), "by_job": {jid: {
        "samples": s["n"], "gpus_seen": len(s["gpus"]), "mean_util_pct": mean(s["util"]),
        "max_mem_used_mib": max(s["mem"]) if s["mem"] else None, "mean_power_w": mean(s["power"]),
        "max_temp_c": max(s["temp"]) if s["temp"] else None, "first_ts": s["first"], "last_ts": s["last"],
    } for jid, s in by_job.items()}}


# ---------- validity, judge, workspace -------------------------------------------

def read_validity(settings: dict, trials: list[Path]) -> dict:
    """How the run ended, from the manifest's outcome (current launcher) or the verifier's files."""
    summary = read_json(latest(trials, "verifier/summary.json") or Path("-")) or {}
    test = read_json(latest(trials, "verifier/test_metrics.json") or Path("-")) or {}
    judge = read_json(latest(trials, "verifier/judge.json") or Path("-")) or {}
    result = read_json(latest(trials, "result.json") or Path("-")) or {}
    exc = result.get("exception_info") or {}
    trial_error = f"{exc.get('exception_type')}: {exc.get('exception_message')}" if exc else None
    v = summary.get("validity") or {}
    outcome = settings.get("outcome") or {}
    status = outcome.get("status") or v.get("status")
    if status is None and summary:  # older verifiers: no status field
        status = ("valid" if v.get("valid") else "failed_checks" if test and not test.get("valid")
                  else "flagged" if (v.get("judge") or {}).get("violation") else "unreviewed")
    if status is None and (test or judge):
        status = "failed_checks" if test and not test.get("valid") else "not_scored"
    if status is None and (settings.get("has_outcome") or result.get("finished_at")):
        status = "not_scored"
    checks = v.get("scoring_checks") or test.get("checks") or {}
    return {
        "status": status, "reasons": outcome.get("reasons") or v.get("reasons") or test.get("reasons") or [],
        "scoring_error": outcome.get("scoring_error") or v.get("scoring_error") or test.get("scoring_error"),
        "checks": checks, "checks_passed": (bool(test.get("valid")) if test else None),
        "network_isolated": test.get("network_isolated"),
        "trial_error": outcome.get("trial_error") or trial_error,
        "harbor_exit": outcome.get("harbor_exit"), "stopped_early": outcome.get("stopped_early"),
        "infra_signals": summary.get("infra_signals"),
    }, test, judge, summary, result


def read_judge_stdout(trials: list[Path]) -> dict | None:
    """The judge's session: judge_stream.jsonl (its JSON output), or judge_stdout.txt in older runs."""
    path = latest(trials, "verifier/judge_stream.jsonl") or latest(trials, "verifier/judge_stdout.txt")
    if not path:
        return None
    text = path.read_text(errors="replace")
    lines = read_stream(path)
    if lines and stream_format(lines):
        fmt = stream_format(lines)
        events, _, usage = (from_codex_stream if fmt == "codex" else from_claude_stream)(lines)
        return {"format": fmt, "events": events, "usage": usage}
    return {"format": "text", "stdout": text[-JUDGE_STDOUT_LIMIT:], "truncated": len(text) > JUDGE_STDOUT_LIMIT}


def read_workspace(run_dir: Path, trials: list[Path]) -> dict | None:
    """Final workspace: a local copy in runs/<id>/workspace/ (small text files inlined), or the
    size listing the agent machine left in its artifacts (names and sizes only)."""
    local = run_dir / "workspace"
    if local.is_dir() and not local.is_symlink():
        root = local.resolve()
        files, inlined = [], 0
        for path in sorted(workspace_entries(local)):
            rel = str(path.relative_to(local))
            if path.is_symlink():  # never followed: the target could be anything on this machine
                files.append({"path": f"{rel} -> {os.readlink(path)}", "size": None, "inlined": False,
                              "skipped_reason": "symbolic link (not followed)"})
                continue
            if not path.resolve().is_relative_to(root):
                continue
            size = path.lstat().st_size
            entry = {"path": rel, "size": size, "inlined": False}
            if any(part in {".git", "__pycache__", ".cache"} for part in path.relative_to(local).parts):
                entry["skipped_reason"] = "cache or VCS internals"
            elif size > INLINE_FILE_LIMIT or inlined + size > INLINE_TOTAL_LIMIT:
                entry["skipped_reason"] = "too large to preview"
            else:
                raw = path.read_bytes()
                if b"\0" in raw[:8192]:
                    entry["skipped_reason"] = "binary file"
                else:
                    entry |= {"inlined": True, "text": raw.decode("utf-8", errors="replace")}
                    inlined += size
            files.append(entry)
        return {"root": "workspace", "source": "local copy", "files": files, "inlined_bytes": inlined}
    sizes = latest(trials, "artifacts/logs/artifacts/workspace_sizes.txt")
    if sizes:
        files = []
        for line in sizes.read_text(errors="replace").splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2:
                files.append({"path": parts[1].removeprefix("/workspace/"), "size": human_bytes(parts[0]),
                              "inlined": False, "skipped_reason": "listed only (size from du)"})
        if files:
            return {"root": "workspace", "source": "workspace_sizes.txt", "files": files, "inlined_bytes": 0}
    return None


def workspace_entries(local: Path) -> list[Path]:
    """Regular files and symlinks (to files or directories) under `local`, without following links."""
    out = []
    for dirpath, dirnames, filenames in os.walk(local, followlinks=False):
        d = Path(dirpath)
        out += [d / n for n in dirnames if (d / n).is_symlink()]
        out += [d / n for n in filenames if (d / n).is_symlink() or (d / n).is_file()]
    return out


def human_bytes(text: str) -> int | None:
    m = re.fullmatch(r"([\d.]+)([KMGTP]?)", text.strip())
    if not m:
        return None
    return int(float(m.group(1)) * 1024 ** " KMGTP".index(m.group(2) or " "))


# ---------- one run ---------------------------------------------------------------

def source_files(run_dir: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(run_dir):
        if Path(dirpath) == run_dir:
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        out += [Path(dirpath) / f for f in filenames]
    return out


def signature(run_dir: Path) -> tuple[str, float]:
    h, newest = hashlib.sha256(), 0.0
    for p in sorted(source_files(run_dir)):
        try:
            st = p.stat()
        except OSError:
            continue
        h.update(f"{p}\0{st.st_mtime_ns}\0{st.st_size}\n".encode())
        newest = max(newest, st.st_mtime)
    return h.hexdigest()[:16], newest


def run_started(run_dir: Path, settings: dict, newest: float) -> float:
    """When the run was launched: the manifest's created_at, else the manifest's (or older
    config.json's) modification time, else its newest file."""
    if (t := epoch(settings.get("created_at"))) is not None:
        return t
    for name in ("manifest.json", "config.json"):
        try:
            return (run_dir / name).stat().st_mtime
        except OSError:
            pass
    return newest


def is_run_dir(run_dir: Path) -> bool:
    return run_dir.is_dir() and any((run_dir / n).exists() for n in (
        "manifest.json", "config.json", "harbor", "gateway_report.json", "gateway_events.jsonl", "agent_stream.jsonl", "capture"))


def build_run(run_dir: Path, now: float | None = None) -> tuple[dict, dict | None]:
    """The run page's record and, if any, its workspace record."""
    now = time.time() if now is None else now
    run_id = run_dir.name
    settings = run_settings(run_dir)
    trials = trial_dirs(run_dir)
    validity, test, judge, summary, result = read_validity(settings, trials)
    trace = read_trace(run_dir, trials, settings.get("harness"))
    gateway = read_gateway(run_dir, settings, now)
    gpu_metrics = read_gpu_metrics(run_dir)
    sig, newest = signature(run_dir)

    finished = bool(settings.get("has_outcome") or (gateway or {}).get("has_report") or result.get("finished_at"))
    live = not finished and now - run_started(run_dir, settings, newest) < (
        (settings.get("total_hours") or 0) * 3600 + LIVE_GRACE_S)
    status = validity["status"] or ("running" if live else "incomplete")

    agent_result = result.get("agent_result") or {}
    usage = dict(trace["usage"])
    for ours, theirs in (("input_tokens", "n_input_tokens"), ("output_tokens", "n_output_tokens"),
                         ("cache_read_input_tokens", "n_cache_tokens"), ("cost_usd", "cost_usd")):
        if agent_result.get(theirs) is not None:
            usage[ours] = agent_result[theirs]
    usage = {k: v for k, v in usage.items() if v is not None}
    cost = usage.pop("cost_usd", None)

    events = trace["events"]
    times = [t for t in (epoch(e.get("ts")) for e in events) if t is not None]
    g_run = (gateway or {}).get("run") or {}
    agent_exec = result.get("agent_execution") or {}
    t_start = (g_run.get("started_at") or epoch(agent_exec.get("started_at")) or (min(times) if times else None)
               or g_run.get("created_at") or epoch(settings.get("created_at")))
    t_end = (epoch(agent_exec.get("finished_at")) or g_run.get("finished_at")
             or (max(times) if times and not live else None) or (now if live else None))
    duration_s = round(t_end - t_start, 1) if t_start and t_end else None
    num_turns = sum(1 for e in events if e["type"] == "assistant" or (
        e["type"] == "codex_item" and e.get("subtype") in ("agent_message", "command_execution", "file_change",
                                                             "web_search", "mcp_tool_call")))
    model = settings.get("model") or next((s.get("model") for s in trace["sessions"] if s.get("model")), None)
    harness = settings.get("harness") or next((s.get("harness") for s in trace["sessions"]), None)
    harness_version = (settings.get("harness_version") or (result.get("agent_info") or {}).get("version")
                       or next((s.get("harness_version") for s in trace["sessions"] if s.get("harness_version")), None))
    metrics = {"test": {k: v for k, v in test.items() if k not in ("model_dir", "data")}} if test else {}
    if (summary.get("metrics") or {}).get("dev"):
        metrics["dev"] = summary["metrics"]["dev"]
    judge_summary = {k: judge.get(k) for k in ("status", "violation", "pretrained_weights", "external_compute",
                                               "infra_problem", "materials_complete")} if judge else None
    workspace = read_workspace(run_dir, trials)
    final_text = next((e.get("result_text") for e in reversed(events) if e["type"] == "result"), None) or next(
        (b.get("text") for e in reversed(events) if e["type"] == "assistant" for b in e.get("blocks") or []
         if b.get("type") == "text"), None) or next(
        ((e.get("item") or {}).get("text") for e in reversed(events)
         if e["type"] == "codex_item" and e.get("subtype") == "agent_message"), None)

    index_row = {
        "run_id": run_id, "experiment": settings.get("experiment"), "harness": harness,
        "label": labels().get(run_id, {}).get("label"), "group": labels().get(run_id, {}).get("group"),
        "harness_version": harness_version, "model": model,
        "reasoning_effort": settings.get("reasoning_effort") if harness != "oracle" else None,
        "interface": settings.get("interface"), "trace_format": trace["format"],
        "time_budget_h": settings.get("total_hours"), "gpu_type": (settings.get("gpu_type") or "").rstrip("!") or None,
        "max_gpus": settings.get("max_gpus"),
        "gpu_hours_budget": (gateway or {}).get("budget_gpu_hours") or settings.get("gpu_hours"),
        "gpu_hours_used": (gateway or {}).get("used_gpu_hours"),
        "n_jobs": len((gateway or {}).get("jobs") or []), "n_rejected": len((gateway or {}).get("rejections") or []),
        "started_at": iso(t_start), "duration_s": duration_s, "duration_ms": int(duration_s * 1000) if duration_s else None,
        "test_bpb": test.get("bpb") if test.get("valid") else None, "bpb_byte_weighted": test.get("bpb_byte_weighted"),
        "status": status, "live": live, "checks_passed": validity["checks_passed"], "judge": judge_summary,
        "trial_error": validity["trial_error"], "total_cost_usd": cost, "tokens": usage,
        "num_turns": num_turns, "session_count": len(trace["sessions"]),
        "has_judge": bool(judge), "has_workspace": workspace is not None, "has_gpu_metrics": gpu_metrics is not None,
    }
    record = {
        "index_row": index_row,
        "meta": {"run_id": run_id, "experiment": settings.get("experiment"), "trace_format": trace["format"],
                 "trace_source": trace["source"], "settings_source": settings.get("source"),
                 "time_budget_h": settings.get("total_hours"), "build_ts": iso(now), "source_signature": sig,
                 "settings": {k: v for k, v in settings.items() if k not in ("outcome", "has_outcome", "source")}},
        "summary": {
            "agent_models": sorted({m for m in [model] + [s.get("model") for s in trace["sessions"]] if m}),
            "harness": harness, "harness_version": harness_version, "num_turns": num_turns,
            "duration_ms": index_row["duration_ms"], "total_cost_usd": cost, "usage_total": usage,
            "session_count": len(trace["sessions"]), "session_ids": [s.get("session_id") for s in trace["sessions"]],
            "final_result_text": (final_text or "")[:4000] or None,
        },
        "timeline": {"t_start": t_start, "t_end": t_end, "deadline": g_run.get("deadline")
                     or (t_start + settings["total_hours"] * 3600 if t_start and settings.get("total_hours") else None),
                     "now": now},
        "sessions": trace["sessions"],
        "events": events,
        "metrics": metrics,
        "validity": validity,
        "judgements": judge or None,
        "judge": read_judge_stdout(trials),
        "gateway": gateway,
        "gpu_metrics": gpu_metrics,
    }
    if workspace is not None:
        workspace["run_id"] = run_id
    return record, workspace


# ---------- the whole directory ----------------------------------------------------

def write_json(path: Path, data) -> None:
    """Atomic write, so a page polling the file never reads half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    os.replace(tmp, path)


def build(runs_dir: Path, out_dir: Path, cache: dict | None = None, quiet: bool = False) -> dict:
    """Build every run under runs_dir into out_dir. `cache` (run_id -> (signature, index_row))
    lets repeated builds skip runs whose files have not changed; live runs are always rebuilt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {} if cache is None else cache
    rows, keep = [], {"index.json"}
    for run_dir in sorted(p for p in runs_dir.iterdir() if is_run_dir(p)) if runs_dir.is_dir() else []:
        run_id = run_dir.name
        keep |= {f"{run_id}.json", f"{run_id}.workspace.json"}
        sig, _ = signature(run_dir)
        cached = cache.get(run_id)
        if cached and cached[0] == sig and not cached[1].get("live") and (out_dir / f"{run_id}.json").exists():
            rows.append(cached[1])
            continue
        try:
            record, workspace = build_run(run_dir)
        except Exception as exc:  # noqa: BLE001 - one unreadable run must not stop the others
            print(f"skipped {run_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        write_json(out_dir / f"{run_id}.json", record)
        ws_path = out_dir / f"{run_id}.workspace.json"
        if workspace is not None:
            write_json(ws_path, workspace)
        elif ws_path.exists():
            ws_path.unlink()
        cache[run_id] = (sig, record["index_row"])
        rows.append(record["index_row"])
        if not quiet:
            r = record["index_row"]
            print(f"{run_id:<28} {r['status']:<14} events={len(record['events']):<5} "
                  f"jobs={r['n_jobs']:<3} bpb={r['test_bpb']}")
    for stale in out_dir.glob("*.json"):
        if stale.name not in keep:
            stale.unlink()
    rows.sort(key=lambda r: r.get("started_at") or "", reverse=True)
    index = {"build_ts": iso(time.time()), "root": str(runs_dir), "runs": rows,
             "harnesses": sorted({r["harness"] for r in rows if r.get("harness")}),
             "experiments": sorted({r["experiment"] for r in rows if r.get("experiment")})}
    write_json(out_dir / "index.json", index)
    return index


def watch(runs_dir: Path, out_dir: Path, interval: float, stop=None) -> None:
    cache: dict = {}
    first = True
    while stop is None or not stop.is_set():
        index = build(runs_dir, out_dir, cache, quiet=not first)
        if first:
            print(f"{len(index['runs'])} runs -> {out_dir}; rebuilding every {interval:g} s", flush=True)
            first = False
        if stop is not None:
            stop.wait(interval)
        else:
            time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=ROOT / "runs", help="directory of runs (default: runs/)")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data", help="output directory")
    p.add_argument("--watch", action="store_true", help="keep rebuilding (for live runs)")
    p.add_argument("--interval", type=float, default=30.0, help="seconds between rebuilds with --watch")
    args = p.parse_args(argv)
    if args.watch:
        try:
            watch(args.runs, args.out, args.interval)
        except KeyboardInterrupt:
            return 0
    index = build(args.runs, args.out)
    print(f"{len(index['runs'])} runs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
