# Results

The data behind the leaderboard at https://pretrainbench.org.

| Path | What it holds |
| --- | --- |
| `runs/<run id>.json` | One file per run on the leaderboard, up to three for each agent, numbered by `seed`: the agent and its settings, the budget, the scores and the verdict, GPU use, the model it trained, its training recipe and data, and notes on what happened. `ANALYSIS_SCHEMA.md` lists the fields |
| `references/<model>.json` | Public base models scored on the same held-out test set with the same scorer, for comparison |
| `benchmarks.json` | Few-shot benchmark scores for every run and reference model: each task's score, the combined score and its 95% interval. Keyed by run id or model name |
| `models.json` | Display names, makers and release dates of the agents' models |
| `tools/score_reference.py` | How the reference models were scored. It needs the private test set |

In a run file, `score.test_bpb` is the plain average of bits per byte over the five kinds of test text and `score.domains` has each kind. `score.verdict` says whether the run counts. The leaderboard's bits per byte weights science, code, encyclopedia, news and fiction 30, 30, 20, 10 and 10 percent.

Nothing here comes from inside the private test set: there are no per-document scores, document ids or text.
