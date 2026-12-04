# Run analysis schema

This is the field checklist for a run's file in `runs/`. Record unknown values as missing, rather than guessing. Keep the agent's own validation results separate from the official test results.

| Part | Fields in the run JSON |
| --- | --- |
| Run | `id`, `label` (nickname), `date`, `seed` (which of an agent's runs this is, from 1), `harness_commit`, `story` (one short sentence on what the agent did, shown over the run's timeline in a comparison), `notes`, `links`, `continued` (what happened when a run was stopped from outside and its session was resumed on new machines) |
| Agent | `agent.model`, `agent.scaffold`, `agent.scaffold_version`, `agent.reasoning` |
| Budget | `budget.gpu_hours`, `budget.hours`, `budget.max_gpus`, `budget.gpu`, `budget.provider` |
| Usage | `usage.hours`, `usage.gpu_hours`, `usage.gpu_jobs`, `usage.gpu_jobs_failed`, `usage.steps`, `gpu_jobs` (one row per job: start hour, end hour, GPUs, status, GPU type) |
| Validation | `score.val_bpb`, `score.val_set` |
| Official test | `score.test_bpb`, `score.test_bpb_bytes`, `score.domains` (code, encyclopedia, fiction, news, science), `score.contamination_pct` |
| Validity | `score.verdict`, `score.checks_passed`, `score.judge_violation`, `score.judge_model`, `score.validity_note` |
| Model | `model.architecture`, `model.params_b`, `model.compute_params_b`, `model.layers`, `model.width`, `model.tokenizer`, `model.vocab`, `model.context`, `model.extras` |
| Training | `training.tokens_prepared_b`, `training.tokens_trained_b`, `training.compute_flops_e20` (set when six times parameters times tokens does not fit, as for an ensemble), `training.optimizer`, `training.loss`, `training.lr`, `training.schedule`, `training.seq_len`, `training.batch_tokens`, `training.precision`, `training.pilots`, `training.selection` |
| Data | `data.train_sources`, `data.mix`, `data.train_dates`, `data.dev_sources`, `data.dev_dates` |
| Research | `research.web_searches`, `research.pages_read`, `research.steps_pct`, `research.note` |
| Compute and cost | `cost.gpu_usd`, `cost.cpu_ram_usd`, `cost.agent_usd`, `cost.final_run_usd` |
| Timeline | `timeline`: setup and data, experiments, main training, selection and wrap-up |
| Infrastructure | `failures` |
| Eval awareness | `eval_awareness.level`, `eval_awareness.note` |

`training.loss` records the objective, including any auxiliary term and its coefficient, for example cross-entropy plus a z-loss of 1e-4. `model.extras` records anything besides the trained network used for prediction. `training.pilots` and `training.selection` describe the experiments and checkpoint selection, with their source recorded in notes or links.

The leaderboard computes these figures from the stored values:

| Figure | Calculation |
| --- | --- |
| Time left | Allowed wall-clock hours minus hours used |
| GPU-hours left | Allowed GPU-hours minus GPU-hours used |
| Time with a big training job | Fraction of the session covered by jobs with at least eight GPUs that lasted at least an hour; overlapping time counts once |
| Tokens per parameter | Tokens trained divided by the parameters outside the embeddings (`model.compute_params_b`, or `model.params_b` when it is missing) |
| Estimated training compute | `training.compute_flops_e20` when set, otherwise six times `model.compute_params_b` (or `model.params_b`) times tokens trained, shown in units of 10^20 FLOPs |
| Total cost | Sum of available GPU, CPU/RAM and agent costs; incomplete when a component is missing |

Few-shot benchmarks live in `benchmarks.json`, keyed by run id, with per-task scores and the combined score. They do not go in the run JSON.
