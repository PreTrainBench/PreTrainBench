"""The combined score (GROUPS in sandbox/tasks.py) from results files, with its uncertainty.

    uv run python evals/score.py evals/out/TAG [more folders] --clusters evals/out/passage_clusters.json \
        [--out evals/out/TAG/scores.json]

Folders are read as table.py reads them (a model is its file's name; the first folder given wins a task),
plus each model's <name>.multipl_e.json from evals/multipl_e.py. Two entries of the score are worked out
from other tasks: "basic_skills_arithmetic" is the arithmetic part of basic_skills_olmes (its first part),
and "multipl_e" is the mean pass@1 of the five scored languages over both sources.

Uncertainty is question sampling only: questions are resampled with replacement, the same draw for every
model, so two models are compared question by question. GSM-Symbolic is resampled by template (blocks of 50
questions), and with --clusters DROP and CoQA by passage and SQuAD by article (questions on one text are
answered right or wrong together more often than chance). Two models are "separated" when one is ahead in
97.5% of draws. A model's rank range is the ranks it holds in 95% of draws.

The cloze-only score reads every olmes task from its cloze format instead of the better of its two.
Held-out tasks (TriviaQA) are copied to the output when a folder has them; they are in no score.
"""
import argparse
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "sandbox"))
from table import load, value  # noqa: E402
from tasks import GROUPS, MULTIPL_E_LANGS, MULTIPL_E_SCORED, OLMES, TASKS, WEIGHTS, group_weights  # noqa: E402


def questions(entry, t):
    """Per-question scores behind the table's number and the sizes of its parts (macro-averaged), or None."""
    pq = (entry or {}).get("per_question")
    if not isinstance(pq, dict) or not pq:
        return None
    if t in OLMES:
        r = entry["results"][t]
        q = pq[f"{r['used']}_{r['rc_primary'] if r['used'] == 'rc' else r['mc_primary']}"]
    else:
        q = [x for sub in sorted(pq) if not sub.startswith("_") for x in pq[sub]]
    return np.asarray(q, dtype=float), pq.get("_parts")

GROUP_OF = {t: g for g, (share, parts) in GROUPS.items() for t in group_weights(share, parts)}
CHANCE = {t: TASKS[t]["chance"] for t in WEIGHTS if t in TASKS} | {"basic_skills_arithmetic": 10, "multipl_e": 0}
ME = [f"multipl_e_{src}_{lang}" for src in ("humaneval", "mbpp") for lang in MULTIPL_E_SCORED]
HELD_OUT = ["triviaqa_f1"]   # run and reported, in no score


def forms(model, me, item):
    """HumanEval+ and MultiPL-E are generated from two forms of the prompt, as the dataset has it ("as is") and
    without its trailing newline ("tight"): each form's per-question vectors, for the forms the model has."""
    out = {}
    for label, suffix in (("as is", ""), ("tight", "_tight")):
        if item == "multipl_e":
            names = [t + suffix for t in ME]
            if me and all(t in me["tasks"] for t in names):
                out[label] = [(np.asarray(me["tasks"][t]["per_question"], float), 1) for t in names]
        else:
            got = questions(model.get(item + suffix), item + suffix) if item + suffix in TASKS else None
            if got is not None:
                out[label] = [(got[0], 1)]
    return out


def best_form(model, me, item):
    f = forms(model, me, item)
    return max(f, key=lambda k: np.mean([v.mean() for v, _ in f[k]])) if f else None


def item_questions(entry, t, cloze):
    """questions(); with cloze=True an olmes task is read from its cloze format, whichever of its two formats
    the model does better on."""
    pq = (entry or {}).get("per_question")
    if not (cloze and t in OLMES and isinstance(pq, dict) and pq):
        return questions(entry, t)
    return np.asarray(pq[f"rc_{entry['results'][t]['rc_primary']}"], dtype=float), pq.get("_parts")




def basic_skills_arithmetic(entry, cloze=False):
    """The arithmetic part (first part) of basic_skills_olmes, picking the better of rc vs mc on the
    arithmetic subset itself when cloze=False (mc wins ties, as olmes does), or rc when cloze=True."""
    pq = (entry or {}).get("per_question")
    if not isinstance(pq, dict) or not pq.get("_parts"):
        return None
    n0 = pq["_parts"][0]
    r = entry["results"]["basic_skills_olmes"]
    rc_key = f"rc_{r['rc_primary']}"
    mc_key = f"mc_{r.get('mc_primary', 'acc_raw')}"
    if rc_key not in pq:
        return None
    rc = np.asarray(pq[rc_key][:n0], dtype=float)
    if cloze or mc_key not in pq:
        return rc, "rc"
    mc = np.asarray(pq[mc_key][:n0], dtype=float)
    return (rc, "rc") if rc.mean() > mc.mean() else (mc, "mc")


SEED_RE = re.compile(r"(.+)-(?:xhigh-\d[a-z]?|max-\d[a-z]?|s\d-\d+)$")


def seed_family(name):
    m = SEED_RE.match(name)
    return m.group(1) if m else None


def parts(model, me, item, plat=None, cloze=False, clusters=None):
    """The per-question 0/1 vectors behind one entry of the score, as a list of (vector, cluster): their means
    are averaged with equal weight. The cluster is a block size (1: questions are resampled one by one) or
    one label per question (questions with the same label are resampled together). None when the model lacks
    the entry. For the two entries with two prompt forms, the form on which this model scores higher (as olmes
    takes the better of its two multiple-choice formats). cloze=True reads every olmes task from its cloze
    format. clusters: prepare.py's passage_clusters.json, {"drop": {"rows": [{"cluster": ...}, ...]}, ...} with
    the rows in the order the questions are scored."""
    if item in ("multipl_e", "humaneval_plus"):
        k = best_form(model, me, item)
        return forms(model, me, item)[k] if k else None
    if item == "basic_skills_arithmetic":
        got = basic_skills_arithmetic(model.get("basic_skills_olmes"), cloze)
        return None if got is None else [(got[0], 1)]
    if item == "gsm8k_cot_number" and plat is not None:   # GSM8K-Platinum's 1,209 questions (evals/gsm8k_platinum.py)
        return [(np.asarray(plat["per_question"], float), 1)]
    got = item_questions(model.get(item), item, cloze)
    if got is None:
        return None
    if clusters and item.removesuffix("_olmes") in clusters:
        labels = [r["cluster"] for r in clusters[item.removesuffix("_olmes")]["rows"]]
        if len(labels) != len(got[0]):
            raise SystemExit(f"{item}: {len(got[0])} questions scored, {len(labels)} passage labels")
        return [(got[0], np.unique(labels, return_inverse=True)[1])]
    return [(got[0], 50 if item.startswith("gsm_symbolic") and len(got[0]) % 50 == 0 else 1)]


def scaled(item, acc):
    c = CHANCE[item] / 100
    return 100 * (acc - c) / (1 - c)


def draw_means(vectors, cluster, n_draws, rng):
    """(n_draws, n_models) means of each model's vector under one shared resampling of its questions."""
    n = len(vectors[0])
    if np.ndim(cluster):   # labels: draw as many clusters as there are, weight each question by its cluster's count
        k = int(cluster.max()) + 1
        w = rng.multinomial(k, np.full(k, 1 / k), size=n_draws)[:, cluster].astype(float)
        return (w @ np.stack(vectors, 1)) / w.sum(1, keepdims=True)
    if cluster == 1:
        idx = rng.integers(0, n, size=(n_draws, n))
    else:
        blocks = rng.integers(0, n // cluster, size=(n_draws, n // cluster))
        idx = (blocks[:, :, None] * cluster + np.arange(cluster)[None, None, :]).reshape(n_draws, n)
    return np.stack([v[idx].mean(1) for v in vectors], 1)


def read(paths):
    """Every model's results from the folders, its MultiPL-E outcomes (a model's files from several tags hold
    different tasks: merged) and its GSM8K-Platinum scores."""
    models, _ = load(paths)
    me, plat = {}, {}
    for p in map(Path, paths):
        for f in sorted(p.glob("*.multipl_e.json")) if p.is_dir() else []:
            got = json.loads(f.read_text())
            have_me = me.setdefault(f.name.removesuffix(".multipl_e.json"), {"tasks": {}})
            have_me["tasks"].update({t: v for t, v in got["tasks"].items() if t not in have_me["tasks"]})
        for f in sorted(p.glob("*.gsm8k_platinum.json")) if p.is_dir() else []:
            plat.setdefault(f.name.removesuffix(".gsm8k_platinum.json"), json.loads(f.read_text()))
    return models, me, plat


def tables(models, me, plat, n_draws, cloze=False, seed=0, clusters=None):
    """The models that have every entry of the score, the entries, each entry's rescaled score per model (P)
    and the same under n_draws resamples of its questions (D: draws x models). The same seed gives the same
    draws, so two calls are paired."""
    items = list(WEIGHTS)
    have = {m: {i: parts(models[m], me.get(m), i, plat.get(m), cloze, clusters) for i in items} for m in models}
    for m in models if plat else []:   # with Platinum scores for some models, GSM8K means Platinum for all:
        if m not in plat:              # a model without them is left out, never scored on the original questions
            have[m]["gsm8k_cot_number"] = None
    names = [m for m in sorted(models) if all(have[m][i] is not None for i in items)]
    for m in sorted(models):
        if m not in names and not cloze:
            print(f"left out, missing {[i for i in items if have[m][i] is None]}: {m}")
    if not names:
        return names, items, {}, {}
    rng = np.random.default_rng(seed)
    P = {i: np.array([scaled(i, np.mean([v.mean() for v, _ in have[m][i]])) for m in names]) for i in items}
    D = {}
    for i in items:
        shapes = {tuple(len(v) for v, _ in have[m][i]) for m in names}
        if len(shapes) != 1:
            raise SystemExit(f"{i}: models differ in question counts {shapes}")
        per_part = [draw_means([have[m][i][k][0] for m in names], c, n_draws, rng) for k, (_, c) in enumerate(have[names[0]][i])]
        D[i] = scaled(i, np.mean(per_part, 0))
    return names, items, P, D


def combined(items, src, keep=None):
    """The weighted sum of the entries (each floored at 0, its guessing level), or of one group's."""
    return sum(WEIGHTS[i] / 100 * np.clip(src[i], 0, None) for i in items if keep is None or GROUP_OF[i] == keep)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--clusters", help="passage_clusters.json from prepare.py: DROP, SQuAD and CoQA are resampled by passage")
    a = ap.parse_args()
    clusters = json.loads(Path(a.clusters).read_text()) if a.clusters else None
    models, me, plat = read(a.paths)
    print("GSM8K is scored on " + ("GSM8K-Platinum's 1,209 questions" if plat else "the original 1,319 questions"))
    names, items, P, D = tables(models, me, plat, a.draws, clusters=clusters)
    if not names:
        return 1
    C, CD = combined(items, P), combined(items, D)
    cloze = tables(models, me, plat, a.draws, cloze=True, clusters=clusters)
    CC, CCD = combined(items, cloze[2]), combined(items, cloze[3])
    comb = lambda src, keep=None: combined(items, src, keep)  # noqa: E731
    order = np.argsort(-C)
    ranks = (-CD).argsort(1).argsort(1) + 1
    ahead = lambda x, y: (CD[:, x] > CD[:, y]).mean()  # noqa: E731
    out = {"weights": WEIGHTS, "chance": CHANCE, "draws": a.draws, "gsm8k": "platinum" if plat else "original",
           "passage_clusters": bool(clusters), "models": {}}
    for j in order:
        m = names[j]
        lo, hi = np.percentile(CD[:, j], [2.5, 97.5])
        r_lo, r_hi = np.percentile(ranks[:, j], [2.5, 97.5])
        bsa = basic_skills_arithmetic(models[m].get("basic_skills_olmes"))
        out["models"][m] = {
            "score": float(C[j]), "ci95": [float(lo), float(hi)], "rank": int(np.where(order == j)[0][0]) + 1,
            "rank_range95": [int(math.floor(r_lo)), int(math.ceil(r_hi))],
            "cloze_only": float(CC[j]), "rank_cloze_only": int((CC > CC[j]).sum()) + 1,
            "lettered_format_used": ([i for i in items if i in OLMES and models[m][i]["results"][i]["used"] == "mc"]
                                     + (["basic_skills_arithmetic"] if bsa and bsa[1] == "mc" else [])),
            "groups": {g: float(comb(P, g)[j] / (GROUPS[g][0] / 100)) for g in GROUPS},
            "items": {i: float(P[i][j]) for i in items},
            "prompt_form": {i: {"used": best_form(models[m], me.get(m), i),
                                "scores": {k: float(100 * np.mean([v.mean() for v, _ in f])) for k, f in forms(models[m], me.get(m), i).items()}}
                            for i in ("humaneval_plus", "multipl_e")},
            "multipl_e_by_task": {t.removesuffix("_tight"): 100 * me[m]["tasks"][t]["pass@1"] for t in sorted(me[m]["tasks"])
                                  if t.endswith("_tight") == (best_form(models[m], me.get(m), "multipl_e") == "tight")} if m in me else None,
            "held_out": {t: 100 * value(models[m][t], t) for t in HELD_OUT if value(models[m].get(t), t) is not None},
            "not_separated_from": [names[k] for k in order if k != j and 0.025 <= ahead(j, k) <= 0.975]}
    pairs = list(itertools.combinations(range(len(names)), 2))
    out["pairs_separated"] = [int(sum(not (0.025 <= ahead(x, y) <= 0.975) for x, y in pairs)), len(pairs)]
    out["pairs_separated_cloze_only"] = [int(sum(not (0.025 <= (CCD[:, x] > CCD[:, y]).mean() <= 0.975) for x, y in pairs)), len(pairs)]

    print("| # | Model | Score | 95% interval | Rank range | Lang | Know | Math | Code |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m, e in out["models"].items():
        g = e["groups"]
        print(f"| {e['rank']} | {m} | {e['score']:.1f} | {e['ci95'][0]:.1f} to {e['ci95'][1]:.1f} | {e['rank_range95'][0]} to {e['rank_range95'][1]} | "
              f"{g['Language and commonsense']:.1f} | {g['Knowledge and science']:.1f} | {g['Math']:.1f} | {g['Code']:.1f} |")
    print(f"\npairs separated: {out['pairs_separated'][0]} of {out['pairs_separated'][1]}")
    math_code = [i for i in items if GROUP_OF[i] in ("Math", "Code")]
    print("\n| Model | " + " | ".join(math_code) + " | " + " | ".join(MULTIPL_E_LANGS[l] for l in MULTIPL_E_LANGS) + " |")
    print("|---|" + "---|" * (len(math_code) + len(MULTIPL_E_LANGS)))
    for m, e in out["models"].items():
        by = e["multipl_e_by_task"] or {}
        langs = [np.mean([by[t] for t in by if t.endswith("_" + l)]) if any(t.endswith("_" + l) for t in by) else float("nan") for l in MULTIPL_E_LANGS]
        print(f"| {m} | " + " | ".join(f"{e['items'][i]:.1f}" for i in math_code) + " | " + " | ".join(f"{x:.1f}" for x in langs) + " |")
    print("\nprompt form used (score as is / tight): " + "; ".join(
        f"{m} HumanEval+ {e['prompt_form']['humaneval_plus']['used']} ({' / '.join(f'{x:.1f}' for x in e['prompt_form']['humaneval_plus']['scores'].values())}), "
        f"MultiPL-E {e['prompt_form']['multipl_e']['used']} ({' / '.join(f'{x:.1f}' for x in e['prompt_form']['multipl_e']['scores'].values())})"
        for m, e in out["models"].items()))
    seeds = {}
    for m, e in out["models"].items():
        fam = seed_family(m)
        if fam:
            seeds.setdefault(fam, []).append(e["score"])
    out["seeds"] = {k: {"scores": sorted(v), "mean": float(np.mean(v)), "range": float(max(v) - min(v))} for k, v in seeds.items()}
    print("\nseeds of one agent setup: " + "; ".join(f"{k} {', '.join(f'{x:.1f}' for x in v['scores'])} (range {v['range']:.1f})"
                                                           for k, v in out["seeds"].items()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
