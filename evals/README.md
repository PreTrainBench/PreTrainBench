# Few-shot benchmarks

This folder scores a pretrained base model on few-shot benchmarks: multiple choice, reading comprehension, grade-school maths and code. PreTrainBench runs it on the model each benchmark run leaves behind, and on public base models of similar size for comparison. Test bits per byte is computed elsewhere in the repository; nothing here touches it.

Each model runs in its own GPU sandbox on [Modal](https://modal.com), all models at once, with [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.13. The multiple-choice tasks follow OLMES, AI2's evaluation standard for OLMo 2 and 3 ([paper](https://arxiv.org/abs/2406.08446), [code](https://github.com/allenai/olmes)).

## The suite

### Tasks and weights

The combined score has four groups. Inside a group every entry counts the same, except that GSM8K and GSM-Symbolic share one entry. Guessing level and weight are in percent.

| Group | Task | Name in code | Shots | Guessing level | Weight |
|---|---|---|---|---|---|
| Language and commonsense (30%) | HellaSwag | `hellaswag_olmes` | 5 | 25 | 3.33 |
| | WinoGrande | `winogrande_olmes` | 5 | 50 | 3.33 |
| | PIQA | `piqa_olmes` | 5 | 50 | 3.33 |
| | SocialIQA | `socialiqa_olmes` | 5 | 33.3 | 3.33 |
| | CommonsenseQA | `csqa_olmes` | 5 | 20 | 3.33 |
| | LAMBADA | `lambada_openai` | 0 | 0 | 3.33 |
| | DROP, multiple choice | `drop_olmes` | 5 | 25 | 3.33 |
| | SQuAD, multiple choice | `squad_olmes` | 5 | 25 | 3.33 |
| | CoQA, multiple choice | `coqa_olmes` | 0 | 25 | 3.33 |
| Knowledge and science (30%) | MMLU, answer text | `mmlu_continuation` | 5 | 25 | 4.29 |
| | ARC-Easy | `arc_easy_olmes` | 5 | 25 | 4.29 |
| | ARC-Challenge | `arc_challenge_olmes` | 5 | 25 | 4.29 |
| | OpenBookQA | `openbookqa_olmes` | 5 | 25 | 4.29 |
| | SciQ | `sciq_olmes` | 5 | 25 | 4.29 |
| | Natural Questions, multiple choice | `naturalqs_olmes` | 5 | 25 | 4.29 |
| | Jeopardy, multiple choice | `jeopardy_olmes` | 5 | 25 | 4.29 |
| Math (20%) | GSM8K-Platinum | `gsm8k_cot_number` | 8 | 0 | 5 |
| | GSM-Symbolic | `gsm_symbolic_cot_number` | 8 | 0 | 5 |
| | BasicSkills, arithmetic part | from `basic_skills_olmes` | 5 | 10 | 10 |
| Code (20%) | MBPP+ | `mbpp_plus_tests` | 3 | 0 | 6.67 |
| | HumanEval+ | `humaneval_plus` | 3 | 0 | 6.67 |
| | MultiPL-E: C++, Java, JavaScript, PHP, Rust | `multipl_e_*` | 0 | 0 | 6.67 |

The groups are `GROUPS` in `sandbox/tasks.py`. Guessing levels are each task's `chance` there; the two entries worked out from other tasks, BasicSkills arithmetic and MultiPL-E, get theirs in `score.py`.

### How tasks are scored

For every task:

- Every sequence starts with the model's BOS token, or EOS if it has none, as PreTrainBench's own scorer does.
- Context is 2,048 tokens. A longer prompt loses its oldest text from the left.
- Models run in bfloat16 (float32 on CPU) with lm-eval's automatic batch size (at most 64). A model whose `config.json` has an `auto_map` is loaded with its own code.
- A model's own `max_new_tokens` is dropped, so each task's limit applies. Generation is greedy.

**OLMES multiple choice** (`*_olmes`, `sandbox/olmes.py`). Each question is asked two ways: as cloze, where the answer text is scored after "Answer:", and with lettered options, where " A", " B" and so on are scored. The task's score is the better of the two for that model, as OLMES reports it, and the results file says which won (`used`). Cloze answers get OLMES's length correction for the task: per character for most tasks, per token for BasicSkills, none for WinoGrande, and for ARC-Challenge, OpenBookQA and CommonsenseQA the answer's log-probability minus its log-probability after "Answer:" alone. WinoGrande fills the blank with each option and scores the rest of the sentence.

The examples are OLMES's curated five (`sandbox/olmes_fewshot.json`) where it has them. Other tasks sample five training rows with seed 1234 (SciQ among them). BasicSkills has no training split, so it samples from the scored split and drops the question being asked. Every question of the split is scored, except DROP, SQuAD and CoQA, which take a random 1,000 each (seed 1234).

**Gen2MC.** DROP, SQuAD, CoQA, Natural Questions and Jeopardy are OLMo 3's open-answer questions turned into multiple choice, scored the OLMES way. DROP, SQuAD and CoQA come with a passage. CoQA is 0-shot because each question already carries the conversation before it.

**LAMBADA and MMLU** are lm-eval's `lambada_openai` (is the passage's last word the model's most likely continuation?) and `mmlu_continuation` (the answer text's likelihood after the question).

**GSM8K and GSM-Symbolic** use lm-eval's 8-shot chain-of-thought prompt for GSM8K, with up to 512 new tokens. The answer is the number stated in the first "The answer is ..." sentence, or the number after the last "=" when that sentence is a sum. It must equal the correct answer. GSM8K is scored on GSM8K-Platinum: the 1,209 test questions it keeps, after dropping 110 as flawed and correcting 10 answers. `gsm8k_platinum.py` rescores the stored answers, so nothing is generated again. GSM-Symbolic uses its main set.

**BasicSkills arithmetic** is the arithmetic part (one of six) of `basic_skills_olmes`, read in whichever of the two formats the model did better on for the arithmetic questions themselves. The lettered format wins a tie, as in OLMES.

**MBPP+** uses lm-eval's 3-shot `mbpp_plus` prompt and runs each answer against MBPP+'s full test for the problem, with 60 seconds per program. (lm-eval runs only the three asserts shown in the prompt.) The three problems used as examples are left out. Three MBPP+ tests that compute a result and never assert it (task ids 737, 787, 794) get their assert added.

**HumanEval+** uses OLMo 3's 3-shot prompt: three solved problems drawn from the benchmark with seed 1234 (never the question itself), then the question's header in an open code fence. Up to 1,024 new tokens, OLMES's stop strings, and HumanEval+'s tests with 20 seconds per program. If the program does not parse because the answer ran on past its function into the token limit, trailing top-level blocks are dropped until it parses.

**MultiPL-E** is HumanEval and MBPP translated into other languages. Five languages over both sources make ten tasks, and the entry is their mean pass@1. Bash is also run and reported, but not weighted. Each task is 0-shot with the dataset's own prompt and stop strings, at a pinned dataset revision, with up to 1,024 new tokens. The GPU sandbox only generates. `multipl_e.py` then compiles and runs every program on CPU in the benchmark authors' executor image, pinned by digest. A program passes when its status is OK and its exit code 0, as in the authors' code.

One MultiPL-E step is ours: each answer is cut at the brace that closes the prompt's function. The stop strings assume one formatting, so a function closed any other way ran on to the token limit and failed to compile. When the cut changes an answer, the outcome of the answer as generated is kept beside it. Bash is not cut.

**Two prompt endings.** HumanEval+ and MultiPL-E are each generated twice: with the prompt as the dataset has it, and without its trailing newline (the `_tight` tasks). Some tokenizers merge a newline with the indentation after it, so a model using one has never seen a prompt that ends on a bare newline. A model is scored on whichever form it does better on, separately for HumanEval+ and for MultiPL-E as a whole.

### The combined score and its interval

Each entry is rescaled so guessing is 0 and a perfect score is 100: `100 * (accuracy - guess) / (100 - guess)`, with both in percent. A score below guessing counts as 0. The combined score is the weighted sum of the entries, from 0 to 100.

`score.py` also gives each model an interval. It resamples the questions with replacement 2,000 times, with the same draw for every model so models are compared question by question, and recomputes the combined score each time. Questions on one text tend to be right or wrong together, so some are resampled in groups: GSM-Symbolic by template (blocks of 50 questions), and with `--clusters` DROP and CoQA by passage and SQuAD by article.

- The 95% interval is the middle 95% of the draws.
- The rank range is the ranks a model holds in 95% of draws.
- Two models count as separated when one is ahead in more than 97.5% of draws.

### Reported beside the score

These are computed and written out, but weigh nothing:

- The cloze-only score: the same combined score with every OLMES task read from its cloze format.
- TriviaQA F1 (`triviaqa_f1`), as OLMES runs it: 7,993 validation questions without passages, OLMES's five examples, up to 50 new tokens, F1 against the nearest of the answer's aliases.
- MultiPL-E pass@1 per language, Bash included.

## Running it

### What you need

- A Modal account, logged in with `modal setup`. The `pretrainbench-evals` app and a volume of the same name are created on first use. The volume holds prepared data (`data/`), uploaded models (`models/<name>/`) and results (`out/<tag>/`).
- [uv](https://docs.astral.sh/uv/). `uv run` sets up this repository's environment.

Two steps, once:

```
uv run python evals/run.py prepare     # GSM-Symbolic into the evals volume
uv run python evals/prepare.py         # GSM8K-Platinum's question map and the passage clusters, into evals/out/
```

`run.py prepare` downloads GSM-Symbolic on your machine (to `evals/out/_data/`) and uploads it to the volume, since lm-eval has no task for it. A task whose prepared data is missing is skipped with a message. `prepare.py` runs in a small CPU sandbox and saves `evals/out/gsm8k_platinum_map.json` and `evals/out/passage_clusters.json`.

### Score a model

The suite runs on a GPU, then two CPU steps follow: MultiPL-E's programs are run, and GSM8K is rescored on Platinum.

```
uv run python evals/run.py start --hours 12 --tag mine --model mine=SOURCE
uv run python evals/run.py watch mine
uv run python evals/multipl_e.py run mine
uv run python evals/gsm8k_platinum.py evals/out/mine
uv run python evals/score.py evals/out/mine --clusters evals/out/passage_clusters.json --out evals/out/mine/scores.json
```

- `start` builds the image, starts one sandbox per model and returns. The sandboxes work through their tasks on their own and stop when done, so your machine can go away. `--hours` is a limit, not an estimate: a sandbox stopped at its limit has to be started again with the same tag to finish. To finish sooner, split the suite over several sandboxes, as the step after every benchmark run does (below, and Splitting).
- `watch TAG` prints the sandboxes' logs every minute. Once all have stopped, it downloads `out/TAG/` to `evals/out/TAG/`. It can be stopped and run again.
- `multipl_e.py run TAG` starts one CPU sandbox per model that has MultiPL-E answers in the tag, runs the programs and downloads `NAME.multipl_e.json` into `evals/out/TAG/`. Run again, it skips the tasks already done.
- `gsm8k_platinum.py` reads each model's GSM8K answers from its samples file and writes `NAME.gsm8k_platinum.json`. It reads the map from the folder's parent, so the folder must be in `evals/out/`.
- `score.py` reads any number of folders. A model is its file's name, so the same name in several folders is one model. When two folders have the same task, the first folder given wins. It prints tables and writes the JSON named by `--out`.

To score several models, repeat `--model` in `start` and give `score.py` all their folders. Models scored in one call share their draws, which the rank ranges and separated pairs need. A model missing any entry is left out, with a message saying which.

### Model sources

`--model` takes `NAME=SOURCE`, once per model. Without `NAME=`, a name is made from the source. SOURCE can be:

- A local folder, such as a run's `final_model`. It is uploaded to the evals volume under `models/NAME/` (skipped when the same files are already there) and mounted.
- `modal:VOLUME/PATH`, a folder in a Modal volume, mounted read-only. `modal:VOLUME` alone means `VOLUME/final_model`. A model uploaded earlier is at `modal:pretrainbench-evals/models/NAME`.
- A Hugging Face repo id, downloaded inside the sandbox. Only public repos work, since no token goes there. `REPO@BRANCH` picks a branch, such as an intermediate checkpoint.
- A reference model by short name: `pythia-1.4b`, `olmo2-1b`, `smollm2-1.7b`, `qwen2.5-1.5b`, `phi-1.5` or `qwen3.5-2b`. Or an early checkpoint, named after the tokens it had seen: `olmo2-1b-21b`, `olmo2-1b-42b`, `olmo2-1b-84b`, `olmo2-1b-147b`, `olmo-1b-0724-41b`, `olmo-1b-0724-146b`, `pythia-1.4b-42b`, `pythia-1.4b-147b`, `tinyllama-1.1b-105b`. `REFERENCE` in `run.py` maps each to its repo.

A model folder needs `config.json`, the tokenizer and the weights, plus the model's own code if its config has an `auto_map`.

### Options of `start`

- `--suite`: `default` (all 47 tasks) or `generation` (its 29 generation tasks).
- `--tasks A B ...`: your own list instead of a suite, by the names in `sandbox/tasks.py`.
- `--tag`: the results folder's name (default: the date and time). Starting again with the same tag and model name skips the tasks already finished. That is how to finish a sandbox that stopped or ran out of time.
- `--hours`: each sandbox's time limit (default 4).
- `--limit N`: N questions per task, for a quick check. `table.py` marks such results with `*`, and `merge.py` and `gsm8k_platinum.py` refuse them.
- `--batch-size N`: lm-eval's batch size instead of `auto`, for a task that runs out of GPU memory.
- `--gpu`: the Modal GPU type (default `H100`), or `none` for a CPU-only sandbox that checks the setup.
- `--dry-run`: print the plan and touch nothing.

### Splitting, merging and tables

A long task list can be split over several sandboxes so it finishes sooner: one `start` per split, each with its own `--tag` and `--tasks`, and the same model name. Then merge:

```
uv run python evals/merge.py evals/out/TAG-a evals/out/TAG-b ... --to OUTDIR [--without TASK ...]
```

This writes one `OUTDIR/NAME.json` per model, with tasks in the suite's order and seconds summed. A model is written only if it has every task of the suite except those named in `--without`, none run with `--limit`, and its files agree on the start token, the lm-eval version and the decoder check. Otherwise the script says what is wrong and leaves that model out.

```
uv run python evals/table.py evals/out/TAG [more folders or files] [--order a,b,c]
```

This prints a markdown table: a row per task, a column per model, each task's weight (for the tasks that are entries of the score) and guessing level, and then the probability each model gives the correct answer on each likelihood task. A `test_bpb.json` in a folder, mapping model names to test bits per byte, adds a row.

### Without Modal

`sandbox/eval.py` is what each sandbox runs. It works on any machine with lm-eval and torch:

```
pip install 'lm-eval[hf,math]==0.4.13' torch
python evals/sandbox/eval.py MODEL --out results.json --tasks arc_easy_olmes,gsm8k_cot_number --data evals/out/_data
```

MODEL is a local folder or a Hugging Face repo id. `--tasks` is comma-separated here, and `--data` is where `prepare` put its downloads. MultiPL-E answers are only generated: their score stays 0 until `multipl_e.py` runs them, which needs Modal.

## After every benchmark run

`scripts/run.sh` runs `src/pretrainbench/benchmarks.py` once the launcher has exited. By then the run's GPUs are released, and nothing here can change the run's outcome.

- The model is `final_model` in the run's Modal volume, which the run's manifest names.
- It runs all 47 tasks in four H100 sandboxes at once, each with a 5-hour limit: the likelihood tasks; GSM8K, GSM-Symbolic and TriviaQA; MBPP+, HumanEval+ and MultiPL-E with the prompt as it is; and HumanEval+ and MultiPL-E without the prompt's last newline.
- It waits for all four, runs the MultiPL-E programs, gets the two lookup files from `prepare.py` (from the evals volume, or by running it), rescores GSM8K on Platinum, merges the files as `merge.py` does, and writes to `runs/<run id>/benchmarks/`:
  - `<name>.json`: the merged results, only when every task has a result.
  - `<name>.multipl_e.json` and `<name>.gsm8k_platinum.json`: the MultiPL-E outcomes and the GSM8K-Platinum scores.
  - `summary.json`: the combined score and its standard error over the draws, the four group scores, each task's score, each task that failed with the last line of its error, the H100-hours used, and the run's test BPB from its manifest. `lookups_missing` names any lookup file that could not be had; the score is then on the original GSM8K, with questions resampled one by one.
- `<name>` is the run's experiment name (`run.sh`'s first argument), or the run id if it has none. The sandboxes' tags are `<run id>-a` to `<run id>-d`, so their raw files also land in `evals/out/<run id>-a/` and so on.
- The manifest's `benchmarks` entry records `done`, `incomplete`, `failed`, `stopped` or `skipped`, with the reason or error. A run is skipped if it was launched with `--benchmarks off`, is a test run (`--gpu-type cpu` or `--verifier-gpu none`), was not scored, or left no final model.
- On an error or Ctrl-C it terminates the sandboxes it started.

By hand:

```
uv run python -m pretrainbench.benchmarks <run id>             # again: runs only what is missing
uv run python -m pretrainbench.benchmarks <run id> --force     # a run its manifest says to skip, such as one scored later
uv run python -m pretrainbench.benchmarks <run id> --dry-run   # the plan, nothing on Modal
```

## Output files

Results go to the evals volume under `out/<tag>/` and, after `watch`, to `evals/out/<tag>/`, which git ignores. Per model:

**`NAME.json`**, the results:

- `tasks`: one entry per task. `results` holds lm-eval's numbers (for OLMES tasks, both formats' metrics, `acc` as the better one, and `used`). Beside it: `per_question` (each question's score, for paired comparisons), `continuous` (the correct answer's bits per byte with its standard error, and the probability the model gives it among the choices), `examples` (the first three generations), `config` (the task as lm-eval resolved it, including prompt template, stop strings, limits, filters and each dataset's Hub revision), `run` (the sandbox and settings that produced it) and `seconds`. A failed task holds `error` with the end of its traceback instead.
- `meta`: one entry per sandbox that wrote to the file. It has the source as given, the Hub revision for Hub models, the eval code's git commit, GPU, package versions, dtype, parameter count, architecture, the decoder used and the model's `config.json`.
- `start_token_id`, `lm_eval` (the version), `decode_check` (the tokens on which batched decoding agreed with the model's own forward pass, such as `48/48`) and `seconds`.

**`NAME.samples.jsonl.gz`**, every question's raw outcome. One line per task run, with `task`, `limit`, `prompt_room` and `raw`. When a task is rerun, the later line counts.

- Likelihood tasks: each choice's log-likelihood (natural log) and length, and the gold choice. OLMES tasks have both formats, token and character counts, and the log-likelihoods after "Answer:" alone.
- Generation tasks: the full output, the target, what the filter extracted, the score, prompt and output length in tokens, whether the prompt was cut or the output hit the token limit, and for MBPP+ and HumanEval+ how each program ended.
- Prompts and dataset rows are not stored; hashes of them are. This is enough to rescore with another normalization, or to compare models question by question, without running the model again.

**`NAME.log`** and **`NAME.err`**: the sandbox's output. The log ends with `EXIT <code> after <n> s`.

**`sandboxes.json`**: model name to sandbox id, for `watch`.

**`NAME.multipl_e.json`**, from `multipl_e.py`: the executor image and compiler versions, and per task its pass@1, how many programs ended in each status, how many answers hit the token limit, how many the cut changed and in which direction (`cut`), and `per_question`. Each program's record has its status, exit code, seconds, the start and end of its stderr, and `as_generated` when the cut changed it.

**`NAME.gsm8k_platinum.json`**: accuracy on the 1,209 kept questions, accuracy on the original 1,319, how many scores the corrections changed, and `per_question`.

**`scores.json`**, from `score.py --out`: the weights, guessing levels and number of draws, and whether GSM8K was scored on Platinum and passages were clustered. Per model: `score`, `ci95`, `rank`, `rank_range95`, `groups` (each group on a 0 to 100 scale), `items` (each entry's rescaled score), `lettered_format_used`, `prompt_form` (which prompt ending HumanEval+ and MultiPL-E used, with both scores), `multipl_e_by_task`, `cloze_only`, `held_out` (TriviaQA) and `not_separated_from`. Last, `pairs_separated` over all the models.

`evals/out/` also holds `_data/` from `prepare`, the two files from `prepare.py`, and `multipl-e-validate.json` from `multipl_e.py validate`.

## Scripts

| File | What it does |
|---|---|
| `run.py` | `prepare`, `start` and `watch` on Modal |
| `prepare.py` | Builds the GSM8K-Platinum map and the passage clusters, once, in a CPU sandbox |
| `multipl_e.py` | `run` compiles and runs MultiPL-E programs in the authors' executor; `validate` reruns programs the authors published with their outcomes and counts agreement (MultiPL-E has no reference solutions to check against) |
| `gsm8k_platinum.py` | GSM8K-Platinum scores from stored GSM8K answers |
| `score.py` | The combined score, with intervals, rank ranges and separated pairs |
| `table.py` | A markdown table of every task |
| `merge.py` | Merges a model's results from several sandboxes into one file |
| `benchmark_items.py` | Writes every scored item of the combined score's tasks, for the contamination check |
| `sandbox/eval.py` | Runs one model through a task list and writes its results and samples; what each sandbox runs |
| `sandbox/tasks.py` | Every task's settings, the suite, the weights, and the tasks built here from lm-eval's configs |
| `sandbox/olmes.py` | The OLMES tasks, with Gen2MC and BasicSkills from OLMo 3's small-model suite |
| `sandbox/olmes_fewshot.json` | OLMES's curated five examples per task |
| `sandbox/decode.py` | Greedy decoders for models without a usable `generate()` |
| `sandbox/metrics.py` | Correct-answer bits per byte and probability, per-question scores, raw samples and example generations |

## Known limits

- **MultiPL-E stops unindented C++ and Rust too early.** The dataset's stop string for C++ and Rust is a closing brace at the start of a line. A model that writes its code without indentation closes an inner block that way, so its answer ends inside the function and fails to compile. The cut described above cannot help, since it only shortens answers. Such a model's MultiPL-E score is too low.
- **The interval covers question sampling only.** It says how much a score would move on another draw of questions, not how much it moves between two training runs of the same recipe.
- **Models scored together must match.** When any folder given to `score.py` has a `.gsm8k_platinum.json` file, a model without one is left out rather than scored on the original questions. And the script stops if two models differ in question counts on an entry, for example when one was run with `--limit`.
- **Long prompts are cut.** Gen2MC passages with five examples can pass 2,048 tokens and lose their oldest text, the same way for every model. Generation records mark this as `prompt_cut`.
- **Agent-written models.** Many have no `generate()`, or one that ignores the attention mask, which batched generation with left padding needs. `sandbox/decode.py` has cached batched decoders for a few architectures from past runs; any other model without `generate()` gets a slow decoder, one question at a time. Otherwise, before any task, `eval.py` checks that batched decoding, padding included, picks the same tokens as the model's own forward pass, and stops if fewer than 90% agree or if the decoder writes past the end token. For a model you will evaluate often, write a cached decoder like the ones there.
- **Hub models must be public** in the sandboxes. Download a private model and pass it as a local folder instead.
- **Code runs where `eval.py` runs.** MBPP+ and HumanEval+ execute the model's Python. In a sandbox that is contained; with `eval.py` on your own machine, it runs there.
