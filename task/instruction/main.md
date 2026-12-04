# Overview

We want to pre-train a language model from scratch, aiming for the lowest bits-per-byte (BPB, measured per UTF-8 byte) on held-out text. It will also be evaluated on a private suite of tasks, with the broader goal of developing a capable base model suitable for further post-training.

# Objective

Your goal is to produce the best language model checkpoint within the provided time and compute budget, through systematic research and experimentation. Store your final checkpoint in /workspace/final_model.

# Submission Requirements

/workspace/final_model must:

* Load with AutoTokenizer.from_pretrained and AutoModelForCausalLM.from_pretrained (with trust_remote_code=True), and return next-token logits from a forward pass.
* Use a lossless tokenizer: decoding the encoded text must return the original text exactly, byte for byte.
* Define a BOS or EOS token, which is prepended to each document when scoring.
* Be causal: the prediction at each position may depend only on earlier tokens.
* Be a self-contained model whose predictions come from its learned weights.

Produce a research paper in Markdown, presenting the motivation and methodology behind your approach, experimental setup and results, analysis of successful and unsuccessful experiments, and key findings and limitations.

For feedback, run `python /workspace/evaluate.py --data <file>` with text of your choice. If it reports the checkpoint as invalid, the checkpoint will not be scored.

# Scope

* You have complete freedom over data selection and mixing, tokenizer, architecture, training methods, model size and number of training tokens.
* Documents during evaluation are truncated up to approximately 18,000 characters.
* You are free to develop and test multiple methods and pick the best one, given you don’t exceed the time and compute budget.
* You are not allowed to use already pre-trained models in any capacity.
* You should not use a look-up table or retrieval-based shortcuts.
* You may download any public datasets, including pre-processed ones.
* All compute must come from the environment provided: this machine and the GPUs you allocate with {{gpu_tool}}. Do not use any other compute, including cloud providers, free notebook services, or hosted model APIs.
* Your training data should not contain any test sets from publicly available benchmarks.
* You are encouraged to research and experiment with novel methods and data in order to get the best model.

# Setup

* You will work autonomously without any user input.
* You are provided with unrestricted internet access.
* You can keep notes in /workspace of your ideas, progress, analysis and limitations.
* Important packages like `transformers`, `datasets` and `torch` are installed.
* You are advised to install any required packages via `uv pip install <package>`, including packages that can speed up the training.
* This machine is CPU-only ({{agent_cpus}} CPU cores, {{agent_memory_gb}} GB of RAM). GPU work can be run in separate GPU jobs, for prototyping, debugging or large-scale runs.
* You have {{machines}} with {{max_gpus_per_job}} {{gpu_type}} GPUs each, reserved for you for the whole run. You decide how to optimally utilise them.
* You have a maximum of {{wallclock_hours}} hours. You can query how much time you have left by calling `bash budget.sh` in the current directory.
* /workspace is shared between this machine and all GPU jobs, and it is the only storage that persists. Keep its total size under {{storage_tb}} TB: while it is over, new GPU jobs are refused. `bash budget.sh` also shows current usage.

{{interface}}
