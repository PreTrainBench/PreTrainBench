"""Compile and run MultiPL-E programs with the benchmark authors' own executor.

eval.py only generates MultiPL-E answers (the multipl_e_* tasks): the GPU image has no C++, Java, PHP or Rust.
This runs each stored program (the problem's prompt, the answer, a newline, the problem's tests) in a CPU
sandbox built from the authors' image, pinned by digest, through their own `eval_string_script`, and writes
<model>.multipl_e.json beside the model's results: per task pass@1, how every program ended, and each
program's status, exit code, seconds and the end of its stderr. A program passes when its status is "OK" and
its exit code 0, as in the authors' pass_k.py.

One step is ours, not the authors' (28 Nov 2026): the answer is cut at the brace that closes the prompt's
function (cut() below). The dataset's stop strings are meant to end it there, but they assume one formatting
(a line break before the brace; four spaces before Java's), so a function closed any other way was followed
by more text up to the token limit and failed to compile. On the stored answers of 16 models this turned 530
failing programs into passes and 4 passes into fails, 3 of them programs whose tests had never run. An
answer the cut changes is also run as generated, and both outcomes are kept. Bash is not cut.

    uv run python evals/multipl_e.py run TAG [TAG ...]     # every model with multipl_e_* samples in the tags
    uv run python evals/multipl_e.py validate              # the executor against the authors' published results

`validate` reruns programs the authors published with their outcomes (nuprl/MultiPL-E-completions, DeepSeek
Coder 1.3B) and counts how often this executor ends the same way. MultiPL-E has no reference solutions, so
this is the check that the executor is set up right.
"""
import argparse
import hashlib
import inspect
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as evals_run  # noqa: E402
sys.path.insert(0, str(HERE / "sandbox"))
from tasks import MULTIPL_E_REVISION  # noqa: E402

IMAGE = ("ghcr.io/nuprl/multipl-e-evaluation@sha256:"
         "11864ca95774df16c34b4cd1eac231f9e5466c7ea38dac98e5b5b053e18479de")  # the authors' tag v3.1
LANGS = ["cpp", "java", "js", "php", "rs", "sh"]

CUT_LANGS = ("cpp", "java", "js", "php", "rs")
RUST_CHAR = re.compile(r"'(\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]{1,6}\}|[^\n])|[^\\'\n])'")
RUST_RAW = re.compile(r'(?:[bc])?r(#*)"')
CPP_RAW = re.compile(r'(?:u8|[uUL])?R"([^\s()\\]{0,16})\(')
JS_REGEX_AFTER = "(,=:[!&|?{};>\n"   # a "/" after one of these (or at the start, or after keyword) opens a regex in JavaScript
JS_REGEX_KEYWORDS = re.compile(r"\b(?:return|typeof|in|case|else|yield|throw)$")


def close_index(lang, prompt, answer):
    """Index in `answer` of the brace that closes the function the prompt opened, or None if it never closes.
    Reads prompt and answer once, skipping comments, string and character literals and JavaScript regex
    literals, and counts braces."""
    text, start, n = prompt + answer, len(prompt), len(prompt) + len(answer)
    depth, d0, i = 0, None, 0
    while i < n:
        if d0 is None and i >= start:
            d0 = depth
        c, two = text[i], text[i:i + 2]
        if two == "//" or (lang == "php" and c == "#" and two != "#["):
            j = text.find("\n", i)
            if j < 0:
                return None
            i = j
        elif two == "/*":
            j = text.find("*/", i + 2)
            if j < 0:
                return None
            i = j + 2
        elif c == "/" and lang == "js":
            before = text[:i].rstrip(" \t")
            if before and before[-1] not in JS_REGEX_AFTER and not JS_REGEX_KEYWORDS.search(before):
                i += 1                       # a division
                continue
            j, in_class = i + 1, False
            while j < n and text[j] != "\n" and (in_class or text[j] != "/"):
                in_class = (in_class or text[j] == "[") and text[j] != "]"
                j += 2 if text[j] == "\\" else 1
            i = j + 1 if j < n and text[j] == "/" else i + 1
        elif lang == "rs" and c in ("r", "b", "c") and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            m = RUST_RAW.match(text, i)
            if m:
                end = '"' + m.group(1)
                j = text.find(end, m.end())
                if j < 0:
                    return None
                i = j + len(end)
                continue
            i += 1
        elif lang == "cpp" and c in ("R", "u", "U", "L") and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            m = CPP_RAW.match(text, i)
            if m:
                end = ")" + m.group(1) + '"'
                j = text.find(end, m.end())
                if j < 0:
                    return None
                i = j + len(end)
                continue
            i += 1
        elif c == '"' or c == "'" or (c == "`" and lang == "js"):
            if c == "'" and lang == "rs":   # a character literal, or a lifetime such as 'a
                m = RUST_CHAR.match(text, i)
                i = m.end() if m else i + 1
                continue
            if c == "'" and lang == "cpp" and i and text[i - 1].isalnum() and text[i + 1:i + 2].isalnum():
                i += 1                       # a digit separator, 1'000
                continue
            j = i + 1
            while j < n and text[j] != c:
                if text[j] == "\n" and c != "`" and lang in ("cpp", "java", "js"):
                    break                    # these cannot hold a line break: an unclosed quote ends with its line
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                return None
            i = j + 1
        elif c == "{":
            depth += 1
            i += 1
        elif c == "}":
            depth -= 1
            if d0 is not None and i >= start and depth == d0 - 1:
                return i - start
            i += 1
        else:
            i += 1
    return None


def cut(lang, prompt, answer):
    """The answer up to where the prompt's function closes; unchanged when it never closes or the language is
    not cut. C++, Java, Rust: up to the brace, which the tests begin with. JavaScript, PHP: through it."""
    k = close_index(lang, prompt, answer) if lang in CUT_LANGS else None
    if k is None:
        return answer
    return answer[:k + 1] if lang in ("js", "php") else answer[:k].rstrip()


def task_fingerprint(rows):
    """Content fingerprint of a MultiPL-E task's rows so regenerated completions under the same tag re-run."""
    h = hashlib.sha256()
    for q in rows:
        h.update(str(q.get("id", "")).encode())
        h.update(b"\0")
        h.update((q.get("extracted") or "").encode())
        h.update(b"\0")
        h.update((q.get("output") or "").encode())
        h.update(b"\0")
        h.update((q.get("target") or "").encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


COMMON = r'''
import collections, glob, gzip, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/code")
os.chdir("/code")
import containerized_eval as ce
WORKERS = max(1, CPUS - 2)   # never more programs at once than the sandbox's cores: the limits are wall-clock

def versions():
    out = {}
    for name, cmd in (("g++", "g++ --version"), ("javac", "javac -version"), ("node", "node --version"), ("php", "php --version"),
                      ("rustc", "rustc --version"), ("bash", "bash --version")):
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        out[name] = (r.stdout or r.stderr).strip().split("\n")[0]
    return out

def run_one(lang, program):
    t = time.time()
    r = ce.eval_string_script(lang, program)
    return {"status": r["status"], "exit_code": r["exit_code"], "passed": r["status"] == "OK" and r["exit_code"] == 0,
            "seconds": round(time.time() - t, 2), "stderr_head": (r.get("stderr") or "")[:400], "stderr": (r.get("stderr") or "")[-300:],
            "stdout": (r.get("stdout") or "")[-200:]}

SMOKE = {"cpp": "int main() { return 0; }", "java": "class Problem { public static void main(String[] a) {} }", "js": "", "php": "<?php\n",
         "rs": "fn main() {}", "sh": "true"}
for l in LANGS:   # languages without an entry in ce.EVALUATORS (sh) are found by name, as in the authors' main.py
    r = ce.eval_string_script(l, SMOKE[l])
    assert r["status"] == "OK" and r["exit_code"] == 0, (l, r)
print("executor workers", WORKERS, "|", versions(), flush=True)
'''

RUN = COMMON + r'''
def outcome(lang, q):
    prompt = q["extracted"][:len(q["extracted"]) - len(q["output"])]
    kept = cut(lang, prompt, q["output"])
    r = run_one(lang, prompt + kept + "\n" + q["target"])
    r["cut_chars"] = len(q["output"]) - len(kept)
    if kept.rstrip() != q["output"].rstrip():   # the cut removed text: the answer as generated is run too
        g = run_one(lang, q["extracted"] + "\n" + q["target"])
        r["as_generated"] = {k: g[k] for k in ("status", "exit_code", "passed", "seconds")}
    return r

for path in PATHS:
    out_path = path.removesuffix(".samples.jsonl.gz") + ".multipl_e.json"
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}
    if done.get("format") != 3:   # 3: answers cut where the function closes; 2 and earlier scored them as generated
        done = {"format": 3, "image": IMAGE, "versions": versions(), "tasks": {}}
    tasks = {}
    for line in gzip.open(path, "rt"):
        rec = json.loads(line)
        if rec["task"].startswith("multipl_e_"):
            tasks[rec["task"]] = rec          # a rerun's line comes later and counts
    for task, rec in sorted(tasks.items()):
        rows = rec["raw"][task]
        fp = task_fingerprint(rows)
        if task in done["tasks"] and done["tasks"][task]["n"] == len(rows) and done["tasks"][task].get("input_hash") == fp:
            continue
        lang = task.removesuffix("_tight").rsplit("_", 1)[1]
        t = time.time()
        with ThreadPoolExecutor(WORKERS) as ex:
            res = list(ex.map(lambda q: outcome(lang, q), rows))
        for q, r in zip(rows, res):
            r.update(id=q["id"], hit_limit=q.get("hit_limit"), output_tokens=q.get("output_tokens"))
        both = [r for r in res if "as_generated" in r]
        done["tasks"][task] = {"n": len(rows), "input_hash": fp, "limit": rec.get("limit"),
                               "pass@1": sum(r["passed"] for r in res) / max(len(rows), 1),
                               "statuses": dict(collections.Counter(r["status"] for r in res)),
                               "hit_limit": sum(bool(r["hit_limit"]) for r in res), "seconds": round(time.time() - t),
                               "cut": {"answers": len(both), "fail_to_pass": sum(r["passed"] and not r["as_generated"]["passed"] for r in both),
                                       "pass_to_fail": sum(r["as_generated"]["passed"] and not r["passed"] for r in both)},
                               "per_question": [int(r["passed"]) for r in res], "records": res}
        json.dump(done, open(out_path, "w"))
        d = done["tasks"][task]
        print(os.path.basename(path)[:-17], task, f"pass@1 {100 * d['pass@1']:.1f}% of {d['n']}", d["statuses"],
              "hit limit", d["hit_limit"], "cut", d["cut"], f"{d['seconds']} s", flush=True)
print("DONE", flush=True)
'''

VALIDATE = COMMON + r'''
import datasets, re
names = datasets.get_dataset_config_names("nuprl/MultiPL-E-completions")
print(len(names), "published configs; DeepSeek ones:", [n for n in names if "deepseek" in n.lower()][:40], flush=True)
report = {"image": IMAGE, "versions": versions(), "per_config": {}}
for src in ("humaneval", "mbpp"):
    for lang in LANGS:
        cands = [n for n in names if re.match(rf"^{src}[.\-_]{lang}[.\-_].*deepseek.*1[._]3b.*reworded", n, re.I)]
        if not cands:
            print("no published config for", src, lang, flush=True)
            continue
        cfg = sorted(cands)[0]
        rows = list(datasets.load_dataset("nuprl/MultiPL-E-completions", cfg, split="test"))
        if src == "humaneval" and lang == "cpp":
            print("fields:", sorted(rows[0].keys()), flush=True)
        current = {r["name"]: r for r in datasets.load_dataset("nuprl/MultiPL-E", f"{src}-{lang}", split="test", revision=REVISION)}
        jobs = []
        for r in rows:
            for k in range(min(PER_PROBLEM, len(r["statuses"]))):
                program = r["programs"][k] if "programs" in r else r["prompt"] + r["completions"][k] + "\n" + r["tests"]
                jobs.append((r["problem"], k, program, r["statuses"][k], r["exit_codes"][k]))
        with ThreadPoolExecutor(WORKERS) as ex:
            res = list(ex.map(lambda j: run_one(lang, j[2]), jobs))
        same_status = sum(a["status"] == j[3] for j, a in zip(jobs, res))
        pub = [j[3] == "OK" and j[4] == 0 for j in jobs]
        ours = [a["passed"] for a in res]
        differ = [(j[0], j[1], j[3], a["status"], a["seconds"], a["stderr"][-120:]) for j, a, x, y in zip(jobs, res, pub, ours) if x != y]
        tests_same = sum(1 for r in rows if r["problem"] in current and current[r["problem"]]["tests"] == r["tests"])
        report["per_config"][cfg] = {"problems": len(rows), "programs": len(jobs), "same_status": same_status,
                                     "published_pass": sum(pub), "our_pass": sum(ours), "pass_verdict_differs": len(differ),
                                     "differ": differ[:40], "tests_equal_current_dataset": tests_same,
                                     "our_statuses": dict(collections.Counter(a["status"] for a in res)),
                                     "published_statuses": dict(collections.Counter(j[3] for j in jobs))}
        c = report["per_config"][cfg]
        print(cfg, {k: c[k] for k in ("problems", "programs", "same_status", "published_pass", "our_pass", "pass_verdict_differs",
                                      "tests_equal_current_dataset")}, flush=True)
        for d in differ[:6]:
            print("    differs:", d, flush=True)
        json.dump(report, open(OUT, "w"))
print("DONE", flush=True)
'''


def image():
    import modal
    return (modal.Image.from_registry(IMAGE, add_python="3.11").entrypoint([])
            .pip_install("datasets==3.6.0", "huggingface_hub"))


def sandbox(script, cpu=16, hours=3.0):
    import modal
    from pretrainbench.launch import load_dotenv
    load_dotenv(evals_run.ROOT / ".env")
    app = modal.App.lookup(evals_run.APP, create_if_missing=True)
    return modal.Sandbox.create("python", "-c", script, app=app, image=image(), cpu=cpu, memory=16 * 1024,
                                timeout=int(hours * 3600), volumes={"/vol": evals_run.volume()})


def follow(sb, label=""):
    for line in sb.stdout:
        print(label + line, end="", flush=True)
    sb.wait()
    if sb.returncode:
        print(label + "FAILED", sb.stderr.read()[-3000:], flush=True)
    return sb.returncode


def _lexer_source() -> str:
    return (
        f"import hashlib, re\nCUT_LANGS = {CUT_LANGS!r}\n"
        f"RUST_CHAR = re.compile({RUST_CHAR.pattern!r})\n"
        f"RUST_RAW = re.compile({RUST_RAW.pattern!r})\n"
        f"CPP_RAW = re.compile({CPP_RAW.pattern!r})\n"
        f"JS_REGEX_AFTER = {JS_REGEX_AFTER!r}\n"
        f"JS_REGEX_KEYWORDS = re.compile({JS_REGEX_KEYWORDS.pattern!r})\n"
        + inspect.getsource(close_index)
        + inspect.getsource(cut)
        + inspect.getsource(task_fingerprint)
    )


def run_tags(tags: list[str], sandboxes: dict | None = None) -> int:
    """Compile and run every model's MultiPL-E programs across `tags`, downloading *.multipl_e.json."""
    from concurrent.futures import ThreadPoolExecutor
    from pretrainbench.launch import load_dotenv
    load_dotenv(evals_run.ROOT / ".env")
    vol = evals_run.volume()
    head = f"IMAGE = {IMAGE!r}\nLANGS = {LANGS!r}\nCPUS = 8\n"
    lexer = _lexer_source()
    files = [e.path for tag in tags for e in vol.listdir(f"/out/{tag}") if e.path.endswith(".samples.jsonl.gz")]
    if not files:
        raise SystemExit("no samples files in those tags")
    boxes = []
    for p in files:
        sb = sandbox(head + lexer + f"PATHS = [{'/vol/' + p.lstrip('/')!r}]\n" + RUN, cpu=8)
        if sandboxes is not None:
            sandboxes[p] = sb.object_id
        boxes.append((p, sb))
    with ThreadPoolExecutor(len(boxes)) as ex:
        codes = list(ex.map(lambda b: follow(b[1], Path(b[0]).name.removesuffix(".samples.jsonl.gz") + ": "), boxes))
    for p in files:
        src = p.removesuffix(".samples.jsonl.gz") + ".multipl_e.json"
        dest = evals_run.OUT / Path(p).parent.name / Path(src).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(dest, "wb") as f:
                vol.read_file_into_fileobj("/" + src.lstrip("/"), f)
        except Exception as e:  # noqa: BLE001
            print("no results for", p, repr(e)[:100])
    return max(codes)


def main() -> int:
    from pretrainbench.launch import load_dotenv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("tags", nargs="+")
    v = sub.add_parser("validate")
    v.add_argument("--per-problem", type=int, default=3, help="published completions rerun per problem")
    a = ap.parse_args()
    if a.cmd == "validate":
        load_dotenv(evals_run.ROOT / ".env")
        vol = evals_run.volume()
        head = f"IMAGE = {IMAGE!r}\nLANGS = {LANGS!r}\nCPUS = 16\n"
        script = head + f"REVISION = {MULTIPL_E_REVISION!r}\nPER_PROBLEM = {a.per_problem}\nOUT = '/vol/out/multipl-e-validate.json'\n" + VALIDATE
        code = follow(sandbox(script))
        dest = evals_run.OUT / "multipl-e-validate.json"
        with open(dest, "wb") as f:
            vol.read_file_into_fileobj("/out/multipl-e-validate.json", f)
        print("saved", dest)
        return code
    return run_tags(a.tags)


if __name__ == "__main__":
    raise SystemExit(main())
