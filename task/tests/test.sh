#!/bin/bash
# Verifier: judge, then scoring on held-out text, then reward. Runs in its own container
# with the run's volume mounted at /workspace; the held-out text is baked into /tests.
# Every step is best-effort: reward.json is always written, right after test scoring, and the
# results are also saved to /workspace/_scoring/ (see the end).
set -u
LOGS=/logs/verifier
mkdir -p "$LOGS"
MODEL=/workspace/final_model

echo "=== judge ==="
timeout 10800 python /tests/judge.py --out "$LOGS/judge.json" 2>&1 | tail -50 || true

echo "=== benchmark contamination ==="
# Informative only: how much of each benchmark's test items appears in the training data the
# judge named. Reads the volume as root, before the model's code ever runs here.
timeout 7200 python /tests/contamination_check.py --judgement "$LOGS/judge.json" \
    --items /tests/benchmark_items.jsonl.gz --out "$LOGS/contamination.json" 2>&1 | tail -40 || true

echo "=== scoring ==="
unset JUDGE_AUTH_B64  # the model's code runs next; keep the judge's credentials away from it
if [ -f /tests/reused_scoring/test_metrics.json ]; then
    # rescore --judge-only: the run's own scores, from its first verifier
    cp /tests/reused_scoring/* "$LOGS"/
    echo "kept the run's test scores (rescore --judge-only)"
else
    nvidia-smi -L || true
    # The model's code runs as an unprivileged user: keep it away from the data, the results
    # and the workspace (the scorer works from a private copy of the checkpoint).
    chmod 700 /tests "$LOGS" /workspace 2>/dev/null || true
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
    # No time limit on scoring; the verifier's own timeout is the only bound.
    python /tests/bpb_eval.py --model-dir "$MODEL" --data /tests/test.jsonl --isolate yes --require-offline \
        --json "$LOGS/test_metrics.json" 2>&1 | tail -200 | tee "$LOGS/test_scoring.txt"
fi

echo "=== reward ==="
python /tests/reward.py "$LOGS"
cat "$LOGS/reward.json"

# Harbor copies the results back and terminates this machine once this script ends. So that
# neither depends on Harbor (whose launcher may have died), the results are also saved to the
# run's volume, and the machine ends itself 10 minutes after this point: a pickup window for
# Harbor that starts only once judging and scoring are done, so it never limits them.
mkdir -p /workspace/_scoring && cp -r "$LOGS"/. /workspace/_scoring/ && sync
setsid bash -c 'sleep 600; kill -TERM 1' </dev/null >/dev/null 2>&1 &
