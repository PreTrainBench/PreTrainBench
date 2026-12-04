"""The benchmarks scripts/run.sh runs after every run (pretrainbench.benchmarks), with Modal faked."""

import copy
import json
import signal
from pathlib import Path

import modal
import pytest

from pretrainbench import benchmarks
from tasks import MULTIPL_E, OLMES, SUITES, TASKS  # evals/sandbox/tasks.py, on the path once benchmarks is imported

ROOT = Path(__file__).resolve().parents[1]


def manifest(**changes) -> dict:
    """A scored run whose model is on an earlier run's volume, as a continued run's is."""
    m = {"run_id": "r1", "experiment": "neon-2", "volume": "workspace-older",
         "settings": {"benchmarks": "auto", "gpu_type": "H100!"}, "fixed": {"verifier_machine": {"gpu": "H100!"}},
         "outcome": {"status": "valid", "test_bpb": 0.77, "harbor_exit": 0}}
    for key, value in changes.items():
        section, _, name = key.partition("__")
        if name:
            m[section][name] = value
        elif value is None:
            m.pop(section)
        else:
            m[section] = value
    return m


def fake_task_entry(t: str) -> dict:
    if t in OLMES:
        if t == "basic_skills_olmes":
            pq = {"rc_acc_per_token": [1, 1, 1, 0, 0] * 6, "mc_acc_raw": [0, 0, 1, 0, 0] * 6, "_parts": [5] * 6}
            res = {"acc,none": 0.6, "used": "rc", "rc_primary": "acc_per_token", "mc_primary": "acc_raw"}
        else:
            pq = {"rc_acc_per_char": [1, 1, 1, 0, 0], "mc_acc_raw": [0, 1, 0, 0, 0]}
            res = {"acc,none": 0.6, "used": "rc", "rc_primary": "acc_per_char", "mc_primary": "acc_raw"}
        return {"shots": 5, "limit": None, "results": {t: res}, "per_question": pq, "seconds": 10}
    if t.startswith("multipl_e_"):
        return {"shots": 0, "limit": None, "results": {t: {"not_run_yet,program": 0.0}},
                "per_question": {t: [0, 0, 0, 0, 0]}, "seconds": 10}
    return {"shots": 5, "limit": None, "results": {t: {TASKS[t]["metric"]: 0.6}},
            "per_question": {t: [1, 1, 1, 0, 0]}, "seconds": 10}


class Fake:
    """Stand-ins for evals/run.py's start/watch, evals/multipl_e.py's run_tags, and Modal sandboxes/volumes."""

    def __init__(self, tmp_path, monkeypatch, run, has_model=True):
        self.out, self.run_dir = tmp_path / "out", tmp_path / "runs" / run["run_id"]
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "manifest.json").write_text(json.dumps(run, indent=2))
        self.starts, self.multipl_e_calls, self.terminated, self.finished, self.model_checks = [], [], [], set(), []
        self.files = {}  # tag -> what its sandbox wrote, by task (default: every task done)
        self.start_fails_at = self.watch_raises = None
        self.has_model = has_model
        monkeypatch.setattr(benchmarks, "RUNS", tmp_path / "runs")
        monkeypatch.setattr(benchmarks.evals_run, "OUT", self.out)
        monkeypatch.setattr(benchmarks.evals_run, "start", self.start)
        monkeypatch.setattr(benchmarks.evals_run, "watch", self.watch)
        monkeypatch.setattr(benchmarks.multipl_e, "run_tags", self.run_multipl_e)
        monkeypatch.setattr(benchmarks, "has_final_model", self.has_final_model)
        monkeypatch.setattr(benchmarks, "lookups", lambda: [])  # no evals volume here; it has a test of its own
        monkeypatch.setattr(modal.Sandbox, "from_id", self.sandbox)
        monkeypatch.setattr(signal, "signal", lambda *a: None)  # leave this test process's signals alone

    def has_final_model(self, volume):
        self.model_checks.append(volume)
        return self.has_model

    def start(self, a, sandboxes):
        self.starts.append(a)
        sandboxes[a.model[0].partition("=")[0]] = f"sb-{a.tag}"
        if len(self.starts) == self.start_fails_at:
            raise RuntimeError("Modal refused the sandbox")
        (self.out / a.tag).mkdir(parents=True, exist_ok=True)
        return 0

    def watch(self, a):
        if self.watch_raises:
            raise self.watch_raises
        tasks = next(s.tasks for s in self.starts if s.tag == a.tag)
        done = {t: fake_task_entry(t) for t in tasks}
        written = self.files.get(a.tag, done)
        (self.out / a.tag / "neon-2.json").write_text(json.dumps(
            {"model": "/src/final_model", "start_token_id": 1, "lm_eval": "0.4.13", "decode_check": "48/48",
             "tasks": written, "seconds": 900}))

    def run_multipl_e(self, tags, sandboxes=None):
        self.multipl_e_calls.append(list(tags))
        for tag in tags:
            if sandboxes is not None:
                sandboxes[tag] = f"sb-me-{tag}"
            f = self.out / tag / "neon-2.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            me_tasks = {t: {"n": 5, "pass@1": 0.4, "per_question": [1, 1, 0, 0, 0]}
                        for t, v in d["tasks"].items() if t.startswith("multipl_e_") and "error" not in v}
            if me_tasks:
                (self.out / tag / "neon-2.multipl_e.json").write_text(json.dumps({"format": 3, "tasks": me_tasks}))
        return 0

    def sandbox(self, sandbox_id):
        fake = self

        class Sandbox:
            def poll(self):
                return 0 if sandbox_id in fake.finished else None

            def terminate(self):
                fake.terminated.append(sandbox_id)
        return Sandbox()

    def manifest(self):
        return json.loads((self.run_dir / "manifest.json").read_text())


def test_splits_cover_the_suite_once_each():
    flat = sum(benchmarks.SPLITS, [])
    assert [len(s) for s in benchmarks.SPLITS] == [17, 3, 14, 13]
    assert len(flat) == len(set(flat)) == 47
    assert set(flat) == set(SUITES["default"]) == set(TASKS) == set(benchmarks.ORDER)
    assert benchmarks.SPLITS[1] == ["gsm8k_cot_number", "gsm_symbolic_cot_number", "triviaqa_f1"]
    assert benchmarks.SPLITS[2] == ["mbpp_plus_tests", "humaneval_plus", *MULTIPL_E]
    assert benchmarks.SPLITS[3] == ["humaneval_plus_tight", *[t + "_tight" for t in MULTIPL_E]]


@pytest.mark.parametrize("changes,has_model,reason", [
    ({"settings__benchmarks": "off"}, True, "the run was launched with --benchmarks off"),
    ({"settings__gpu_type": "cpu"}, True, "a test run (--gpu-type cpu or --verifier-gpu none)"),
    ({"fixed__verifier_machine": {"gpu": "none"}}, True, "a test run (--gpu-type cpu or --verifier-gpu none)"),
    ({"outcome": {"status": "not_scored"}}, True, "the run was not scored"),
    ({"outcome": None}, True, "the run was not scored"),  # the launcher stopped before reading an outcome
    ({}, False, "no final model in workspace-older"),
])
def test_skipped_with_one_line_saying_why(tmp_path, monkeypatch, capsys, changes, has_model, reason):
    fake = Fake(tmp_path, monkeypatch, manifest(**changes), has_model=has_model)
    assert benchmarks.main(["r1"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("benchmarks:")]
    assert lines == [f"benchmarks: skipped: {reason}"]
    assert fake.manifest()["benchmarks"]["status"] == "skipped" and fake.manifest()["benchmarks"]["reason"] == reason
    assert fake.starts == [] and not (fake.run_dir / "benchmarks").exists()
    assert fake.model_checks == ([] if has_model else ["workspace-older"])  # only Modal is asked last


def test_no_manifest_no_run(tmp_path, monkeypatch, capsys):
    """The launcher refused its options, so the run never began and has no folder."""
    monkeypatch.setattr(benchmarks, "RUNS", tmp_path)
    assert benchmarks.main(["r9"]) == 0
    assert capsys.readouterr().out.startswith("benchmarks: skipped: no ")


def test_dry_run_names_the_model_and_touches_nothing(tmp_path, monkeypatch, capsys):
    fake = Fake(tmp_path, monkeypatch, manifest(experiment=None))
    assert benchmarks.main(["r1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "benchmarks for r1 from modal:workspace-older/final_model: 47 tasks in 4 sandboxes" in out
    assert "  r1-b: gsm8k_cot_number, gsm_symbolic_cot_number, triviaqa_f1\n" in out and "would run" in out
    assert fake.starts == fake.model_checks == [] and "benchmarks" not in fake.manifest()


def test_results_are_merged_into_the_run(tmp_path, monkeypatch, capsys):
    run = manifest()
    fake = Fake(tmp_path, monkeypatch, copy.deepcopy(run))
    assert benchmarks.main(["r1"]) == 0
    # Four GPU sandboxes, plus MultiPL-E CPU execution on the two code splits
    assert [(a.tag, a.tasks, a.suite, a.gpu) for a in fake.starts] == [
        (f"r1-{p}", s, "default", "H100") for p, s in zip("abcd", benchmarks.SPLITS)]
    assert fake.multipl_e_calls == [["r1-c", "r1-d"]]
    assert {a.model[0] for a in fake.starts} == {"neon-2=modal:workspace-older/final_model"}
    dest = fake.run_dir / "benchmarks"
    merged = json.loads((dest / "neon-2.json").read_text())
    assert list(merged["tasks"]) == benchmarks.ORDER and merged["seconds"] == 3600
    assert (dest / "neon-2.multipl_e.json").exists()
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["suite"] == "default"
    assert summary["failed"] == {} and summary["problems"] == [] and summary["h100_hours"] == 1.0
    assert summary["test_bpb"] == 0.77 and summary["tags"] == ["r1-a", "r1-b", "r1-c", "r1-d"]
    assert summary["scores"]["hellaswag_olmes"] == 60.0 and summary["scores"]["multipl_e_humaneval_cpp"] == 40.0
    assert len(summary["scores"]) == 47 and 0 < summary["combined"] < 100
    assert set(summary["groups"]) == {"Language and commonsense", "Knowledge and science", "Math", "Code"}
    # evals/table.py reads the folder as one model: summary and multipl_e.json are not taken for results files
    assert list(benchmarks.table.load([dest])[0]) == ["neon-2"]
    m = fake.manifest()
    assert m["benchmarks"]["status"] == "done" and m["benchmarks"]["results"] == "benchmarks/neon-2.json"
    assert m["benchmarks"]["summary"] == "benchmarks/summary.json" and m["benchmarks"]["combined"] == summary["combined"]
    assert {k: v for k, v in m.items() if k != "benchmarks"} == run
    assert fake.terminated == []
    assert capsys.readouterr().out.splitlines()[-1].startswith(f"benchmarks: combined {summary['combined']}, ")


def test_a_failed_task_leaves_the_results_incomplete(tmp_path, monkeypatch):
    fake = Fake(tmp_path, monkeypatch, manifest())
    error = "Traceback (most recent call last):\n  ...\ntorch.OutOfMemoryError: CUDA out of memory\n"
    split_a_done = {t: fake_task_entry(t) for t in benchmarks.SPLITS[0]}
    split_a_done["hellaswag_olmes"] = {"shots": 5, "error": error}
    fake.files = {"r1-a": split_a_done,
                  "r1-b": {"gsm8k_cot_number": fake_task_entry("gsm8k_cot_number"),
                           "triviaqa_f1": fake_task_entry("triviaqa_f1")}}
    assert benchmarks.main(["r1"]) == 1
    summary = json.loads((fake.run_dir / "benchmarks" / "summary.json").read_text())
    assert summary["failed"] == {
        "hellaswag_olmes": "torch.OutOfMemoryError: CUDA out of memory",
        "gsm_symbolic_cot_number": "not run, or its sandbox stopped first (evals/out/r1-b/neon-2.log)",
    }
    assert summary["combined"] is None
    assert summary["results"] is None and not (fake.run_dir / "benchmarks" / "neon-2.json").exists()
    entry = fake.manifest()["benchmarks"]
    assert entry["status"] == "incomplete" and entry["problems"] == ["missing hellaswag_olmes, gsm_symbolic_cot_number"]


def test_a_failure_stops_the_sandboxes_and_leaves_the_run_alone(tmp_path, monkeypatch, capsys):
    run = manifest()
    fake = Fake(tmp_path, monkeypatch, copy.deepcopy(run))
    fake.start_fails_at = 3  # the third sandbox exists, then the step fails
    fake.finished = {"sb-r1-b"}  # one had already stopped on its own
    assert benchmarks.main(["r1"]) == 1
    assert fake.terminated == ["sb-r1-a", "sb-r1-c"]
    m = fake.manifest()
    assert m["benchmarks"]["status"] == "failed" and "RuntimeError: Modal refused the sandbox" in m["benchmarks"]["error"]
    assert {k: v for k, v in m.items() if k != "benchmarks"} == run  # the outcome and everything else as they were
    assert capsys.readouterr().out.splitlines()[-1].startswith("benchmarks: failed (RuntimeError")


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), KeyboardInterrupt("signal 15")])
def test_an_interrupt_stops_the_sandboxes(tmp_path, monkeypatch, interrupt):
    fake = Fake(tmp_path, monkeypatch, manifest())
    fake.watch_raises = interrupt
    assert benchmarks.main(["r1"]) == 130
    assert fake.terminated == ["sb-r1-a", "sb-r1-b", "sb-r1-c", "sb-r1-d"]
    assert fake.manifest()["benchmarks"]["status"] == "stopped"
    assert fake.manifest()["benchmarks"]["error"] == (str(interrupt) or "Ctrl-C")


def test_lookup_files_come_from_the_volume_or_are_built(tmp_path, monkeypatch, capsys):
    """A new launcher has neither lookup file: they are read from the evals volume, or built if it has none."""
    files = benchmarks.prepare.FILES
    monkeypatch.setattr(benchmarks.evals_run, "OUT", tmp_path / "out")

    class Volume:
        def read_file_into_fileobj(self, path, f):
            assert path == f"/out/prepare/{Path(path).name}"
            f.write(b"{}")

    monkeypatch.setattr(benchmarks.evals_run, "volume", lambda: Volume())
    monkeypatch.setattr(benchmarks.prepare, "main", lambda: pytest.fail("built, though the volume has them"))
    assert benchmarks.lookups() == [] and all((tmp_path / "out" / n).exists() for n in files)
    assert benchmarks.lookups() == []  # there already: the volume is not asked again

    def absent(self, path, f):
        raise FileNotFoundError(path)

    def build() -> int:
        for n in files:
            (tmp_path / "out2" / n).write_text("{}")
        return 0

    monkeypatch.setattr(benchmarks.evals_run, "OUT", tmp_path / "out2")
    monkeypatch.setattr(Volume, "read_file_into_fileobj", absent)
    monkeypatch.setattr(benchmarks.prepare, "main", build)
    assert benchmarks.lookups() == [] and not list((tmp_path / "out2").glob("*.part"))

    def broken() -> int:
        raise RuntimeError("no Modal")

    monkeypatch.setattr(benchmarks.evals_run, "OUT", tmp_path / "out3")
    monkeypatch.setattr(benchmarks.prepare, "main", broken)
    assert benchmarks.lookups() == list(files)  # the score still comes out, and the summary says what it lacked
    assert "could not build the lookup files" in capsys.readouterr().out


def test_final_model_is_looked_for_on_the_volume(monkeypatch):
    files = {"workspace-a": ["/final_model/config.json"], "workspace-b": []}

    class Volume:
        def __init__(self, name):
            self.name = name

        def listdir(self, path):
            if self.name not in files:
                raise modal.exception.NotFoundError(f"volume {self.name} not found")
            if path not in files[self.name]:
                raise FileNotFoundError(path)
            return [path]

    monkeypatch.setattr(modal.Volume, "from_name", Volume)
    assert benchmarks.has_final_model("workspace-a")
    assert not benchmarks.has_final_model("workspace-b") and not benchmarks.has_final_model("workspace-gone")


def test_run_sh_runs_them_after_the_launcher_and_its_notice():
    """The launcher's exit code goes to the Slack notice and the log before the benchmarks start, so
    nothing they do can change it, and its held machines are released by then."""
    line = next(l for l in (ROOT / "scripts" / "run.sh").read_text().splitlines() if l.startswith("tmux new-session"))
    assert line.index("$launch") < line.index("$notify \\$rc") < line.index('launcher exit \\$rc') < line.index("$bench")
    assert line.rstrip('"').endswith('echo \\"benchmarks exit \\${PIPESTATUS[0]}\\" >> $qlog')
