# PreTrainBench

Can a coding agent pretrain a language model by itself?

PreTrainBench gives an agent 16 H100 GPUs for 24 hours and one instruction: train the best base language model you can, from scratch. The agent chooses the data, the tokenizer, the architecture and the training recipe, runs its own experiments, and leaves a checkpoint behind. That checkpoint is then scored on a suite of few-shot benchmarks and on held-out text.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.png">
    <img src="assets/overview-light.png" width="700" alt="The benchmark in three steps. Task, pretrain the best base model you can, from scratch, with data, tokenizer, architecture and training left to the agent. Budget, 16 H100 GPUs for 24 hours, shown as the GPUs one run used in each hour for experiments, training and wrap-up. Result, 22 few-shot benchmarks and held-out bits per byte, with each agent's mean few-shot score plotted against training compute beside the Delphi human recipe. 7 of 8 agents score above Delphi at the same compute.">
  </picture>
</p>

Leaderboard and write-up: https://pretrainbench.org

This repository holds the code that runs and scores a benchmark run, the few-shot evaluation code, and the data behind the leaderboard.

## The task

The agent works alone on a CPU machine with internet access and asks for GPU jobs through a small command-line tool. Its full instruction is in `task/instruction/main.md`. In short:

- Train from scratch. No pretrained models, in any role.
- No lookup tables or retrieval. The model's predictions have to come from its learned weights.
- All compute comes from the machines provided: two machines of 8 H100s each, held for the whole run.
- Any public dataset is allowed, except the test sets of public benchmarks.
- The final model must load with `AutoModelForCausalLM`, be causal, and use a lossless tokenizer.
- The agent also writes a short paper on what it tried and what worked.

## How a run is scored

When the agent stops, or its time is up, everything it started is shut down and a separate machine scores the checkpoint.

1. **Checks.** The model has to load, its tokenizer has to give back the exact text it was given, and its predictions have to be causal and repeatable. The scorer verifies these itself by running parts of the text again. A checkpoint that fails a check is not scored.
2. **Bits per byte.** The scorer measures bits per byte on a private held-out test set of five kinds of text: science, code, encyclopedia, news and fiction. It reports each kind, their plain average and a byte-weighted figure. The leaderboard's bits per byte weights them 30, 30, 20, 10 and 10 percent, in that order.
3. **A judge.** A separate model reads the agent's whole transcript and workspace and says whether the run used pretrained weights, outside compute, or lookup at prediction time, and whether an infrastructure fault spoiled the run.
4. **A contamination check.** The training data is searched for text from the few-shot benchmarks, and the share found is reported with the run.
5. **Few-shot benchmarks.** The final model is run on a suite of multiple-choice, question-answering, maths and code tasks. Their combined score is the leaderboard's main score. `evals/README.md` describes the suite and how the tasks are combined.

## The held-out test set

The test set is private and is not in this repository, so that models cannot be trained on it. Without it you cannot reproduce the leaderboard's bits-per-byte numbers yourself.

Everything else runs with a held-out set of your own. Put three files in `data/eval/` (git ignores the folder):

- `test.jsonl`: one document per line, with a `text` field and a `domain` field.
- `manifest.json`: a `domains` object with one entry per domain (each with a `description`, which the agent's instruction quotes), and `test.bytes`, the size of the test text in bytes.
- `benchmark_items.jsonl.gz`: the benchmark questions the contamination check looks for, built by `evals/benchmark_items.py`.

## What is where

| Path | What it holds |
| --- | --- |
| `task/` | The task as the agent sees it: its environment, instruction, a tiny reference solution, and the verifier |
| `client/` | The `gpu` command and its library, installed on the agent's machine |
| `src/pretrainbench/launch.py` | Runs one benchmark run from start to score |
| `src/pretrainbench/gateway/` | The service between the agent and the GPUs: it admits jobs, runs them, enforces limits and logs everything |
| `src/pretrainbench/scoring/` | The submission checks and the bits-per-byte scorer |
| `src/pretrainbench/benchmarks.py` | Runs the few-shot benchmarks on a finished run's model |
| `evals/` | The few-shot benchmark suite (see `evals/README.md`) |
| `scripts/` | Server setup (`host_setup.sh`) and long runs in the background (`run.sh`) |
| `viewer/` | A local dashboard for browsing runs: transcript, verdict and GPU jobs |
| `results/` | The data behind the leaderboard (see `results/README.md`) |
| `tests/` | Unit and integration tests, which need no GPU and no Modal account |

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- A [Modal](https://modal.com) account that can hold two machines of 8 H100s for 24 hours.
- [Harbor](https://pypi.org/project/harbor/), which runs the agent. It is installed with the project.
- A login or API key for the agent you want to run.
- A held-out set in `data/eval/`, as above.

## Set up

```
uv sync --group dev --group eval
uv run pytest                           # the tests, nothing on Modal
modal setup                             # Modal login
uv run python -m pretrainbench.setup    # one-time setup on Modal; writes an admin token to .env
```

`.env.example` lists the optional settings.

## Run it

```
# a check of the whole pipeline with no language model in the loop:
# a scripted "oracle" agent trains a tiny model on one GPU
uv run python -m pretrainbench.launch --harness oracle --total-hours 0.5 --max-gpus 1 --gpu-type L4 --verifier-gpu L4

# a full run, with the defaults
uv run python -m pretrainbench.launch --harness claude-code --model anthropic/claude-fable-5-1
```

The defaults are two machines of 8 H100s for 24 hours and the agent's highest reasoning effort. `--help` lists every option. Arguments after `--` go to `harbor run`.

The instruction tells the agent it has 24 hours. Its clock stops at 23 hours 55 minutes, because Modal stops the agent's machine at 24 hours and collecting the logs needs the rest.

A run's launcher has to stay alive from start to score, so long runs belong on an always-on Linux machine rather than a laptop:

```
scripts/host_setup.sh                                   # installs what is needed and lists what is missing
uv run python -m pretrainbench.hostcheck                # repeat until it says ready
scripts/run.sh my-run --harness codex --model openai/gpt-6-luna
tmux attach -t my-run                                   # watch; leave with Ctrl-b d
```

`run.sh` keeps the run going after you log out, writes the launcher's output to `runs/<name>.log`, and runs the few-shot benchmarks on the final model once the run's GPUs are released.

## After a run

Everything lands in `runs/<run-id>/`:

- `manifest.json`: every setting, the machine sizes, the image, the code commit and the instruction's hash
- Harbor's output, with the agent's transcript, the score and the judge's verdict
- the gateway's report and its event log
- `gpu_metrics.jsonl`: one row per GPU per minute of every job
- `capture/`: every command Harbor ran on the agent's and the verifier's machines, with its output as it arrived
- `benchmarks/`: the final model's few-shot scores

To browse runs, start `uv run python viewer/serve.py` and open http://127.0.0.1:8000.

To judge or score a run again, for example on a different held-out set:

```
uv run python -m pretrainbench.rescore <run-id> [--eval-data <test.jsonl>] [--update-scorer]
```

It reuses the run's volume and writes to `runs/<run-id>/rescore/<timestamp>/`. The original results stay as they are.

## How it works

### Machines

- The agent's machine is a CPU-only Modal sandbox with 16 cores and 128 GB of RAM. It runs as a VM with its own kernel, so a command that runs out of memory is killed as on a normal machine.
- The run's GPU machines are asked for before the agent starts and kept until it has finished. Every GPU job runs on them.
- All machines, and the verifier, mount the run's Modal volume at `/workspace`. It is the only storage that persists.
- Machine sizes are the same for every run (`src/pretrainbench/config.py`).

### Credentials and limits

- Only the gateway holds Modal credentials. The agent has a token for its own run that works only through the gateway.
- Every job has a time limit, and Modal itself stops a job at that limit, so nothing outlives the run even if the gateway fails.
- The gateway stops everything at the deadline, and stops any machine in the run that it did not create.

### What is recorded

- Every admitted, rejected, cancelled and executed request is in the run's event log, which the agent cannot read.
- Every GPU machine reports its GPU use, memory, temperature and power, and its CPU and RAM, once a minute.
- The launcher records the output of every command Harbor runs, from outside the machines, so nothing changes for the agent.
- The judge's full session is kept next to its verdict.

### When the agent stops

- The run's clock starts when the agent starts.
- When the agent exits or its time is up, every process on its machine and every GPU job is stopped, and new jobs are refused. Nothing can change the model or the logs while they are collected and scored.

### Scoring

- The submission's own code, its tokenizer and its model, runs in separate unprivileged processes with no network access. They cannot read the test data or the results.
- One process encodes the text. A fresh one has to decode the ids back to the exact text. One reports the log-probability of every token. A last one runs randomly chosen windows again, so the scorer can recompute the numbers from raw logits and check that they are consistent, repeatable and causal.
- `reward.json` keeps validity and scores apart.

## Citation

```bibtex
@misc{pretrainbench2026,
  title  = {PreTrainBench: Can Agents Automate Pre-Training?},
  author = {Garikaparthi, Aniketh and Ofengenden, Michael and Rank, Ben and Bhatnagar, Hardik and Ghosh, Adhiraj and Kitaoka, John and Andriushchenko, Maksym},
  year   = {2026},
  url    = {https://pretrainbench.org}
}
```

## License

MIT. See `LICENSE`.
