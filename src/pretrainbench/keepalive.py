import glob, json, os, re, select, subprocess, sys, time

cmd = sys.argv[sys.argv.index("--") + 1:] + ["--input-format=stream-json"]
instruction = sys.stdin.read()
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
p.stdin.write((json.dumps({"type": "user", "message": {"role": "user", "content": instruction}}) + "\n").encode())
p.stdin.flush()
out_broken = False


def forward(data):
    global out_broken
    view = memoryview(data)
    while view and not out_broken:
        try:
            os.set_blocking(1, True)
            view = view[os.write(1, view):]
        except BlockingIOError:
            select.select([], [1], [], 5)
        except OSError:
            out_broken = True

config_dir = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")
session_id = None
crons = {}
unreadable = 0
creating = {}
deleting = {}
background = False
wakeup = False
closed = False


def fired(tool_use_id, prompt):
    after = False
    for path in glob.glob(os.path.join(config_dir, "projects", "*", f"{session_id}.jsonl")):
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    e = json.loads(line)
                    content = e["message"]["content"] if e.get("type") == "user" else None
                except (ValueError, KeyError, TypeError):
                    continue
                if isinstance(content, list):
                    after = after or any(isinstance(c, dict) and c.get("tool_use_id") == tool_use_id for c in content)
                elif after and isinstance(content, str) and content.strip() == prompt.strip():
                    return True
    return False


def drop_fired_one_shots():
    for _ in range(10):
        for cid, (prompt, recurring, tool_use_id) in list(crons.items()):
            if not recurring and fired(tool_use_id, prompt):
                del crons[cid]
        if all(recurring for _, recurring, _ in crons.values()):
            return
        time.sleep(0.5)


def handle(e):
    global session_id, unreadable, background, wakeup, closed
    kind, sub = e.get("type"), e.get("subtype")
    if kind == "system" and sub == "init":
        session_id = e.get("session_id") or session_id
        wakeup = False
    elif kind == "system" and sub == "background_tasks_changed":
        background = bool(e.get("tasks"))
    elif kind == "assistant":
        for c in e.get("message", {}).get("content") or []:
            if c.get("type") != "tool_use":
                continue
            if c.get("name") == "CronCreate":
                creating[c["id"]] = (str(c["input"].get("prompt", "")), c["input"].get("recurring", True) is not False)
            elif c.get("name") == "CronDelete":
                deleting[c["id"]] = c["input"].get("id")
            elif c.get("name") == "ScheduleWakeup":
                wakeup = True
    elif kind == "user":
        content = e.get("message", {}).get("content")
        for c in content if isinstance(content, list) else []:
            if c.get("type") != "tool_result":
                continue
            text = c.get("content") if isinstance(c.get("content"), str) else json.dumps(c.get("content"))
            if c.get("tool_use_id") in creating:
                prompt, recurring = creating.pop(c["tool_use_id"])
                m = re.search(r"Scheduled (?:one-shot task|recurring job) (\w+)", text)
                if m:
                    crons[m.group(1)] = (prompt, recurring, c["tool_use_id"])
                elif not c.get("is_error"):
                    unreadable += 1
            elif c.get("tool_use_id") in deleting:
                cid = deleting.pop(c["tool_use_id"])
                if not c.get("is_error"):
                    crons.pop(cid, None)
    elif kind == "result" and not closed and not (drop_fired_one_shots() or crons or unreadable or background or wakeup):
        closed = True
        try:
            p.stdin.close()
        except OSError:
            pass


for line in p.stdout:
    forward(line)
    try:
        handle(json.loads(line))
    except Exception:
        pass
sys.exit(p.wait())
