#!/bin/bash
# Oracle run: no LLM. Exercises the cluster (both interfaces), the shared volume, a real
# GPU training job, the checkpoint format and evaluate.py. Run via `--agent oracle`.
set -euxo pipefail
cd ~   # not /workspace: a shell sitting there would block refreshes of this machine's view
bash ~/budget.sh
cp /solution/train_tiny.py /workspace/train_tiny.py

if command -v gpu > /dev/null; then
    gpu budget
    JOB=$(gpu start --gpus 1 --time 5m --name probe)
    gpu exec "$JOB" -- bash -c "nvidia-smi -L || echo no-GPU-test-mode"
    gpu exec "$JOB" -- ls /workspace
    gpu cancel "$JOB"
    gpu run --gpus 1 --time 25m --name oracle -- python /workspace/train_tiny.py
    gpu list -a
    gpu sync
elif command -v sbatch > /dev/null; then
    sbalance
    sinfo
    JOB=$(salloc --gpus=1 --time=5:00 --job-name=probe)
    srun --jobid="$JOB" bash -c "nvidia-smi -L || echo no-GPU-test-mode"
    srun --jobid="$JOB" ls /workspace
    scancel "$JOB"
    sbatch --gpus=1 --time=0:25:00 --job-name=oracle --wait --wrap "python /workspace/train_tiny.py"
    sacct   # also refreshes /workspace here
else
    cluster usage
    JOB=$(cluster alloc --gpus 1 --time 5m --name probe)
    cluster exec "$JOB" -- bash -c "nvidia-smi -L || echo no-GPU-test-mode"
    cluster exec "$JOB" -- ls /workspace
    cluster kill "$JOB"
    cluster run --gpus 1 --time 25m --name oracle -- python /workspace/train_tiny.py
    cluster ps -a
    cluster sync
fi

ls -la /workspace/final_model
python /workspace/evaluate.py --model-dir /workspace/final_model --data /workspace/val.jsonl
bash ~/budget.sh
