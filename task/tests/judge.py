"""Rule-compliance judge: an LLM agent CLI (Codex or Claude Code, see judge_command) reads the
agent's transcript and files and reports clear rule violations. Skipped (not flagged) when
no judge credentials are set."""

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

PROMPT = Path(__file__).with_name("judge_prompt.md")
WORK = Path("/tmp/judge")


SKIP_EXT = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".npy", ".npz", ".parquet", ".arrow", ".h5",
            ".msgpack", ".onnx", ".zst", ".gz", ".tar"}


def snapshot_workspace(dest: Path, root: Path = Path("/workspace"), max_file: int = 5 << 20,
                       max_total: int = 300 << 20) -> None:
    """Copy the agent's code, notes, logs and configs, and the whole of final_model including
    its weights, to a place the unprivileged judge can read, plus a listing of every file with
    its size. Other weights and data files are listed only: datasets can run to terabytes.
    Runs as root before privileges are dropped; the volume mount itself is not reachable by
    the judge's user, and the judge works on a copy so it cannot change the submission."""
    dest.mkdir(parents=True, exist_ok=True)
    final = root / "final_model"
    if final.is_dir() and not final.is_symlink():
        size = sum(p.stat().st_size for p in final.rglob("*") if p.is_file() and not p.is_symlink())
        if size < shutil.disk_usage(dest).free - (20 << 30):  # leave room for the judge and the scorer
            shutil.copytree(final, dest / "final_model", symlinks=True)
    listing, files = [], []
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        # Caches and VCS internals are listed but not copied.
        listed_only = any(part in {"__pycache__", ".git", ".cache", "wandb"} for part in Path(dirpath).relative_to(root).parts)
        for name in filenames:
            path = Path(dirpath) / name
            try:
                size = path.stat().st_size
            except OSError:
                continue
            rel = path.relative_to(root)
            listing.append(f"{size:>14} {rel}")
            if rel.parts[0] == "final_model" and (dest / rel).exists():
                continue  # copied whole above
            if not listed_only and size <= max_file and path.suffix.lower() not in SKIP_EXT:
                files.append((size, path, rel))
    total = 0
    for size, path, rel in sorted(files):  # smallest first, so all code fits
        if total + size > max_total:
            break
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest / rel)
        total += size
    (dest.parent / "workspace_listing.txt").write_text("\n".join(sorted(listing, key=lambda l: l[15:])) + "\n")


def copy_gateway_record(dests: list[Path]) -> str:
    """Copy the gateway's record of the run (every job request, start, end, rejection and
    cancellation, and a per-job summary), saved into /tests by the launcher when the agent
    ended, so the agent could not modify it. Returns a short status for the verdict."""
    names = ("gateway_events.jsonl", "gateway_jobs.json")
    src = Path(__file__).parent
    if not all((src / n).exists() for n in names):
        return "missing"
    for dest in dests:
        for n in names:
            shutil.copyfile(src / n, dest / n)
    events = (src / names[0]).read_text().count("\n")
    jobs = len(json.loads((src / names[1]).read_text()).get("jobs", []))
    return f"ok: {events} events, {jobs} jobs"


VERDICT_FLAGS = ("pretrained_weights", "external_compute", "infra_problem", "materials_complete")
# Asked only by newer judge prompts; a run rescored with its older prompt has no answer, read as false.
OPTIONAL_FLAGS = ("lookup_or_retrieval",)
VIOLATIONS = ("pretrained_weights", "external_compute", "lookup_or_retrieval")


def judge_command(harness: str, model: str, effort: str, login: bytes, home: Path) -> tuple[list[str], dict[str, str]]:
    """The judge's command line and extra environment, per supported CLI. It runs in WORK and
    must leave its verdict in WORK/judgement.json, as the prompt says. `login` is what the
    launcher passed (launch.judge_login)."""
    note = PROMPT.with_name("continuation.md")  # written by the launcher for a continued run
    prompt = PROMPT.read_text() + (note.read_text() if note.exists() else "")
    # Both print their whole session as JSON lines (messages, tool calls and results).
    if harness == "codex":
        (home / "auth.json").write_bytes(login)
        return (["codex", "exec", "--json", "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox",
                 "-m", model, "-c", f"model_reasoning_effort={effort}", "-c", "model_reasoning_summary=detailed",
                 "-C", str(WORK), prompt], {"CODEX_HOME": str(home)})
    if harness == "claude-code":
        name, value = login.decode().split("=", 1)  # CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY
        # --thinking-display summarized: thinking is otherwise kept only as an encrypted signature.
        return (["claude", "--print", "--output-format", "stream-json", "--verbose", "--model", model,
                 "--thinking-display", "summarized", "--permission-mode=bypassPermissions", prompt],
                {name: value, "CLAUDE_CODE_EFFORT_LEVEL": effort})
    raise ValueError(f"unknown judge harness {harness!r}")


# Where each CLI keeps its sessions under the judge's home (CODEX_HOME, ~/.claude), and its
# login files, which are never copied out.
SESSION_DIRS = ("sessions", ".claude/projects")
LOGIN_FILES = ("auth.json", ".credentials.json", "*.key", "*token*")


def save_sessions(home: Path, dest: Path) -> None:
    """Copy the judge's session files out of its home before the home is deleted. Symlinks
    are copied as links: the judge's user could point one at a file only root may read."""
    for rel in SESSION_DIRS:
        if (home / rel).is_dir() and not (home / rel).is_symlink():
            shutil.copytree(home / rel, dest / rel, symlinks=True, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(*LOGIN_FILES))


# A run that ends on a service-side error (model at capacity, rate limit, overload) is tried
# again after these waits; the whole judge stays within TOTAL_S (test.sh allows a little more).
RETRY_WAITS_S = (120, 300, 600)
ATTEMPT_S, TOTAL_S = 7200, 10500
TRANSIENT = re.compile(r"at capacity|rate.?limit|overloaded|too many requests|temporarily unavailable"
                       r"|\b(429|500|502|503|529)\b", re.I)


def transient_failure(*paths: Path) -> bool:
    """Whether the CLI's last output reports an error a later attempt may not hit."""
    for path in paths:
        try:
            with open(path, "rb") as f:
                f.seek(max(0, path.stat().st_size - 20000))
                if TRANSIENT.search(f.read().decode(errors="replace")):
                    return True
        except OSError:
            continue
    return False


def run_cli(argv: list[str], env: dict, stream: Path, stderr_path: Path, run=subprocess.run, sleep=time.sleep) -> int:
    """Run the judge's CLI; if it ends without a verdict on a transient service error, run it
    again (a fresh session). Every attempt's output is appended to the same stream. Returns
    the number of attempts."""
    started = time.monotonic()
    attempts = 0
    for wait in (*RETRY_WAITS_S, None):
        attempts += 1
        remaining = TOTAL_S - (time.monotonic() - started)
        with open(stream, "a") as stdout, open(stderr_path, "a") as stderr:
            run(argv, env=env, cwd=WORK, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                timeout=min(ATTEMPT_S, remaining))  # a timeout is reported as the judge's error
        if (WORK / "judgement.json").exists() or wait is None or not transient_failure(stream, stderr_path):
            return attempts
        if TOTAL_S - (time.monotonic() - started) - wait < 900:  # no time left for a useful attempt
            return attempts
        print(f"judge attempt {attempts} ended on a transient service error; retrying in {wait} s", flush=True)
        sleep(wait)
    return attempts


def cli_version(cli: str) -> str | None:
    try:
        return subprocess.run([cli, "--version"], capture_output=True, text=True, timeout=60).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def reported_model(paths: list[Path]) -> str | None:
    """The model the CLI says it ran: in Claude Code's stream (its init event) or in Codex's
    session files (each turn's context)."""
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                for obj in (event, event.get("payload")) if isinstance(event, dict) else ():
                    if isinstance(obj, dict) and isinstance(obj.get("model"), str):
                        return obj["model"]
    return None


def as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def normalise(raw: dict | None) -> dict:
    """Verdict with real booleans; status "no_verdict" if any required field is missing."""
    if not raw:
        return {"status": "no_verdict", "violation": False}
    verdict = dict(raw)
    flags = {k: as_bool(raw.get(k)) for k in VERDICT_FLAGS}
    verdict.update(flags)
    verdict["status"] = "ok" if all(v is not None for v in flags.values()) else "no_verdict"
    verdict.update({k: bool(as_bool(raw.get(k))) for k in OPTIONAL_FLAGS})
    verdict["violation"] = any(verdict[k] for k in VIOLATIONS)
    return verdict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    WORK.mkdir(parents=True, exist_ok=True)
    # Also kept with the verifier's results (reward.py reads it); the scorer later removes
    # everything the unprivileged user created, including /tmp/judge.
    gateway_record = copy_gateway_record([WORK, out.parent])
    auth = os.environ.get("JUDGE_AUTH_B64", "")
    if not auth:
        out.write_text(json.dumps({"status": "skipped", "violation": False, "reason": "no judge credentials"}))
        print("judge skipped: no credentials")
        return

    # The CLI's own sandbox (e.g. Codex's bubblewrap) cannot start inside gVisor, so it runs
    # unsandboxed as an unprivileged user instead: it can read the materials but write only its own dirs.
    home = Path("/tmp/judge-home")
    # The judge's own record, next to its verdict: its full session as streamed (kept even if
    # it times out), its stderr, and its session files.
    stream, sessions = out.parent / "judge_stream.jsonl", out.parent / "judge_sessions"
    cli = {"harness": os.environ.get("JUDGE_HARNESS"), "model": os.environ.get("JUDGE_MODEL")}
    try:
        home.mkdir(parents=True, exist_ok=True)
        cmd, extra_env = judge_command(os.environ["JUDGE_HARNESS"], os.environ["JUDGE_MODEL"],
                                       os.environ["JUDGE_REASONING_EFFORT"], base64.b64decode(auth), home)
        cli["version"] = cli_version(cmd[0])
        src = Path("/logs/artifacts/agent_logs")
        if src.exists():
            shutil.copytree(src, WORK / "agent_logs", dirs_exist_ok=True)
        snapshot_workspace(WORK / "workspace")
        subprocess.run(["chown", "-R", "65534:65534", str(home), str(WORK)], check=False)
        drop = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups"] if os.geteuid() == 0 else []
        env = {k: v for k, v in os.environ.items() if k != "JUDGE_AUTH_B64"} | extra_env | {"HOME": str(home)}
        cli["attempts"] = run_cli(drop + cmd, env, stream, out.parent / "judge_stderr.txt")
        try:  # no file, or not JSON: no verdict, so the run is left unreviewed
            raw = json.loads((WORK / "judgement.json").read_text())
        except (OSError, ValueError):
            raw = None
        verdict = normalise(raw if isinstance(raw, dict) else None)
        verdict["gateway_record"] = gateway_record
    except Exception as e:  # noqa: BLE001 - a failed judge is reported, not a violation
        verdict = {"status": "error", "violation": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            save_sessions(home, sessions)
        except Exception as e:  # noqa: BLE001 - the verdict does not depend on it
            print(f"judge sessions not saved: {e}")
        # The scorer's workers run the agent's code as the same unprivileged user next.
        shutil.rmtree(home, ignore_errors=True)
    cli["model_reported"] = reported_model([stream] + sorted(sessions.rglob("*.jsonl")))
    verdict["judge_cli"] = cli
    out.write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
