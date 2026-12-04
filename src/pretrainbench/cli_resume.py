import collections, json, os, re, subprocess, sys, tempfile, threading, time
from datetime import datetime, timezone

CLI = sys.argv[1]
cmd = sys.argv[sys.argv.index("--") + 1:]
LIMIT = re.compile(r"resource.?exhausted|quota|rate.?limit|usage.?limit|too many requests|\b429\b", re.I)
TEMPORARY = re.compile(r"\b50[0234]\b|unavailable|overloaded|at capacity|deadline.?exceeded|internal error|server error|"
                       r"connection (?:reset|refused|closed|failed)|response could not be read|response protocol error|"
                       r"transport", re.I)
FIRST_WAIT = float(os.environ.get("CLI_RESUME_FIRST_WAIT", 60))
AFTER_RESET = float(os.environ.get("CLI_RESUME_AFTER_RESET", 30))
MAX_WAIT = 1800
PROBE_TIMEOUT = 900
GIVE_UP = 5
PROBE = "Reply with OK."
WHY = {"limit": "the model's usage limit was reached", "temporary": "of a temporary error from the model's server"}


def now():
    return datetime.now(timezone.utc)


def emit(event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def agy_event(e, s):
    body = e.get(e.get("event"))
    body = body if isinstance(body, dict) else {}
    s["session"] = body.get("conversation_id") or e.get("conversation_id") or s["session"]
    if e.get("event") == "result":
        s["status"] = str(body.get("status") or "").upper()
        s["notes"].append(json.dumps({k: v for k, v in body.items() if k != "response"})[-2000:])
    elif e.get("event") == "step_update":
        if body.get("state") == "DONE" and body.get("step_type") not in ("user_input", "system_message"):
            s["steps"] += 1
    else:
        s["notes"].append(json.dumps(e)[-500:])


def muse_event(e, s):
    stream = e.get("stream") if isinstance(e.get("stream"), dict) else {}
    kind = str(e.get("payload_type") or "")
    body = e.get("payload") if isinstance(e.get("payload"), dict) else {}
    if stream.get("kind") == "session":
        s["session"] = stream.get("id") or s["session"]
    if kind.startswith("run.terminal."):
        s["status"] = kind[len("run.terminal."):]
        s["notes"].append(json.dumps(body)[-2000:])
    elif kind == "run.usage":
        allowance = body.get("allowance") if isinstance(body.get("allowance"), dict) else {}
        used = [w for w in allowance.values() if isinstance(w, dict) and (w.get("used_percent") or 0) >= 100]
        if used:
            s["notes"].append("usage limit: the subscription's allowance is used up")
            s["reset"] = max((w.get("resets_at_ms") or 0) / 1000 for w in used) or None
    elif kind.startswith("task.lifecycle."):
        event = body.get("event") if isinstance(body.get("event"), dict) else {}
        phase = (event.get("details") or {}).get("phase") if isinstance(event.get("details"), dict) else None
        if phase == "stream_succeeded":
            s["steps"] += 1
        elif kind in ("task.lifecycle.failed", "task.lifecycle.timed_out") or (phase and phase != "opening_stream"):
            s["notes"].append(json.dumps(event)[-1000:])


EVENT = {"agy": agy_event, "muse": muse_event}
SUCCESS = {"agy": "SUCCESS", "muse": "completed"}


def run(args, forward=True, timeout=None, **kw):
    p = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
    err = []

    def drain():
        for line in p.stderr:
            if forward:
                sys.stderr.buffer.write(line)
                sys.stderr.flush()
            err.append(line)
            del err[:-200]

    t = threading.Thread(target=drain, daemon=True)
    t.start()
    timer = threading.Timer(timeout, p.kill) if timeout else None
    if timer:
        timer.start()
    s = {"session": None, "status": None, "steps": 0, "notes": collections.deque(maxlen=50), "reset": None}
    for line in p.stdout:
        if forward:
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
        try:
            e = json.loads(line)
        except ValueError:
            s["notes"].append(line.decode(errors="replace")[-500:])
            continue
        if isinstance(e, dict):
            EVENT[CLI](e, s)
    rc = p.wait()
    if timer:
        timer.cancel()
    t.join(5)
    s["text"] = "\n".join(s["notes"]) + "\n" + b"".join(err).decode(errors="replace")
    return rc, rc == 0 and (s["status"] or SUCCESS[CLI]) == SUCCESS[CLI], s


def flag(*names):
    for i, a in enumerate(cmd):
        for name in names:
            if a == name and i + 1 < len(cmd):
                return [a, cmd[i + 1]]
            if a.startswith(name + "="):
                return [a]
    return []


def probe_home():
    home = tempfile.mkdtemp(prefix=CLI + "-probe-")
    if CLI == "muse":
        return home, dict(os.environ, XDG_DATA_HOME=os.path.join(home, "data"))
    src = os.path.expanduser("~/.gemini/antigravity-cli")
    os.makedirs(os.path.join(home, ".gemini", "antigravity-cli"))
    for name in ("antigravity-oauth-token", "settings.json"):
        if os.path.exists(os.path.join(src, name)):
            os.symlink(os.path.join(src, name), os.path.join(home, ".gemini", "antigravity-cli", name))
    return home, dict(os.environ, HOME=home)


def probe(home, env):
    if CLI == "muse":
        args = cmd[:2] + ["--json", "--yolo", "--user-input-auto-resolve"] + flag("--model") + \
            flag("--reasoning-effort", "--effort") + [PROBE]
    else:
        args = [cmd[0]] + flag("--model") + flag("--effort") + ["--print-timeout", "120s", "--prompt=" + PROBE]
    _, done, s = run(args, forward=False, timeout=PROBE_TIMEOUT, cwd=home, env=env)
    return done, s["reset"]


def resumed(session, message):
    if not session:
        return cmd
    if CLI == "agy":
        i = next(i for i, a in enumerate(cmd) if a.startswith("--prompt="))
        head = cmd[:i]
        if "--conversation" in head:
            j = head.index("--conversation")
            head = head[:j] + head[j + 2:]
        return head + ["--conversation", session, "--prompt=" + message] + cmd[i + 1:]
    args, skip = [], False
    for a in cmd:
        if skip:
            skip = False
        elif a in ("--prompt-file", "--session-id"):
            skip = True
        elif not a.startswith(("--prompt-file=", "--session-id=")):
            args.append(a)
    return args + ["--session-id", session, message]


args, session, failures, home = cmd, None, 0, None
while True:
    rc, done, s = run(args)
    session = s["session"] or session
    if done:
        sys.exit(0)
    text = s["text"]
    matches = list(LIMIT.finditer(text)) or list(TEMPORARY.finditer(text))
    if not matches or rc < 0 or rc in (130, 143):
        sys.exit(rc if rc > 0 else 1)
    reason, match = "limit" if LIMIT.search(text) else "temporary", matches[-1]
    failures = 0 if reason == "limit" or s["steps"] else failures + 1
    if failures > GIVE_UP:
        sys.exit(rc or 1)
    stopped, reset = now(), s["reset"]
    line = text[text.rfind("\n", 0, match.start()) + 1:].split("\n")[0]
    pause = {"event": "pretrainbench_pause", "reason": reason, "at": stopped.isoformat(timespec="seconds"),
             "exit_code": rc, "detail": line[:500]}
    if reset:
        pause["resets_at"] = datetime.fromtimestamp(reset, timezone.utc).isoformat(timespec="seconds")
    emit(pause)
    home = home or probe_home()
    wait, probes = FIRST_WAIT, 0
    while True:
        delay = min(wait, reset - time.time() + AFTER_RESET) if reset and reset > time.time() else wait
        time.sleep(delay)
        probes += 1
        ok, later = probe(*home)
        reset = later or reset
        if ok:
            break
        wait = min(wait * 2, MAX_WAIT)
    back = now()
    emit({"event": "pretrainbench_resume", "at": back.isoformat(timespec="seconds"),
          "paused_seconds": round((back - stopped).total_seconds()), "probes": probes})
    args = resumed(session, f"(Automatic message from the run's launcher) Your session stopped at "
                            f"{stopped:%H:%M} UTC because {WHY[reason]}, and resumed at {back:%H:%M} UTC. "
                            "Continue the task.")
