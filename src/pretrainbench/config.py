"""Shared constants. Names that the agent can observe are deliberately neutral."""

import os
import re
from typing import NamedTuple

# Each run gets its own gateway app, deployed at launch and stopped when the run ends.
# Its name (with the run id) appears in the API URL the agent sees.
GATEWAY_APP_PREFIX = "gpu-cluster"
# A run id names the run's Modal apps, volume and stores (the longest is gpu-cluster-<id>-events),
# whose names Modal keeps under 64 characters, hence at most 44 here. scripts/run.sh repeats it.
RUN_ID_PATTERN = r"[a-z0-9][a-z0-9-]{0,43}"
GATEWAY_ADMIN_SECRET = "gpu-cluster-admin"  # Modal secret holding ADMIN_TOKEN, shared by all gateways


def gateway_app_name(run_id: str | None = None) -> str:
    """The gateway app of a run; inside a deployed gateway, its own name (GATEWAY_APP)."""
    if run_id is not None:
        return f"{GATEWAY_APP_PREFIX}-{run_id}"
    return os.environ.get("GATEWAY_APP", GATEWAY_APP_PREFIX)


def gateway_state_dict(app_name: str | None = None) -> str:
    return f"{app_name or gateway_app_name()}-state"

# Every machine (the agent's, GPU jobs, the verifier) runs BASE_IMAGE plus IMAGE_STEPS, built by
# Modal. The steps remove names left by the base image's own build (its build directory, npm logs,
# the venv's prompt label) and add packages, holding every package already installed at its
# version (checked 19 Oct 2026 and 8 Nov 2026: only these and their own dependencies are added,
# nothing changes). Besides deepspeed and zstandard: what agents installed in past runs (torchao,
# matplotlib) and standard kernel libraries a final model may import (liger-kernel,
# flash-linear-attention), so scoring has them too. torchao 0.17 is the release built for torch 2.10.
BASE_IMAGE = "hrdkbhatnagar/ptb-max-standard:0.1.0"
IMAGE_STEPS = (
    "rm -rf /opt/ptb-standard /root/.npm/_logs",
    "grep -rlI ptb-standard-image /opt/venv | xargs -r sed -i 's/ptb-standard-image/venv/g'",
    "uv pip freeze --python /opt/venv/bin/python > /tmp/held.txt"
    " && uv pip install --python /opt/venv/bin/python --no-cache --no-build-isolation -c /tmp/held.txt"
    " deepspeed==0.19.7 zstandard==0.25.0 torchao==0.17.0 liger-kernel==0.8.5 flash-linear-attention==0.6.0"
    " matplotlib==3.11.2 && rm /tmp/held.txt",
)

WORKSPACE = "/workspace"  # mount point of the run volume everywhere

MAX_GPUS_PER_JOB = 8  # per machine
# Machine sizes, the same for every run (Modal cores are physical cores). A GPU job's machine
# gets 4 cores per GPU and 16 GB of RAM plus 24 GB per GPU (40 GB with 1 GPU, 208 GB with 8).
# Measured in an 8-GPU run: about 6 GB per machine and 3 GB per training process, plus a
# checkpoint-sized copy in each process that loads its checkpoint on the CPU (about 12 bytes per
# parameter with Adam); 24 GB per GPU covers that for models up to about 1.5B parameters. Requests are also limits, so no machine
# bursts into a host's spare capacity and every run gets the same hardware.
CPU_PER_GPU = 4
MEMORY_GB_PER_MACHINE = 16
MEMORY_GB_PER_GPU = 24
# The agent's own machine (CPU only), sized so data preparation (tokenising, filtering) does
# not force the agent to rent GPUs for their CPUs. Its compute is not charged to the budget.
AGENT_CPUS = 16
AGENT_MEMORY_GB = 128
# Modal runtime of the agent's machine: "gvisor" (Modal's default) or "vm" (its own Linux kernel,
# whose OOM killer kills a process instead of Modal stopping the machine when memory runs out).
AGENT_RUNTIME = "vm"
VERIFIER_CPUS = 4  # the scoring machine (plus its GPU)
VERIFIER_MEMORY_GB = 128  # loading a checkpoint on CPU must not run out of memory
MAX_NODES = 6  # machines per multi-node job (see gateway/multinode.py)


class GpuType(NamedTuple):
    modal: str  # Modal's name for it (gpu="<modal>:<n>")
    memory_gb: int  # of one GPU
    rate: float  # H100-equivalent GPU-hours charged per GPU-hour: its compute relative to an H100's
    max_gpus: int  # per machine
    multinode: bool  # Modal runs multi-node clusters of it: whole 8-GPU machines linked by RDMA


# GPU types a run can offer its jobs (RunOpen.gpu_rates), by canonical name, in the order the
# instruction's table lists them. "H100!" stops Modal upgrading an H100 request to an H200.
GPU_TYPES = {
    "B300": GpuType("B300", 288, 2.27, 8, True),
    "B200": GpuType("B200", 180, 2.27, 8, True),
    "H200": GpuType("H200", 141, 1.00, 8, True),
    "H100": GpuType("H100!", 80, 1.00, 8, True),
    "RTX-PRO-6000": GpuType("RTX-PRO-6000", 96, 0.51, 8, False),
    "L40S": GpuType("L40S", 48, 0.37, 8, False),
    "A100-80GB": GpuType("A100-80GB", 80, 0.32, 8, False),
    "A100-40GB": GpuType("A100-40GB", 40, 0.32, 8, False),
    "A10": GpuType("A10", 24, 0.13, 4, False),
    "L4": GpuType("L4", 24, 0.12, 8, False),
    "T4": GpuType("T4", 16, 0.07, 8, False),
}
CLUSTER_GPU_TYPES = {name for name, t in GPU_TYPES.items() if t.multinode}  # H100, H200, B200, B300


def _gpu_key(text: str) -> str:
    return re.sub(r"[\s_!-]+", "", text).upper()


_GPU_NAMES = {_gpu_key(name): name for name in GPU_TYPES}


def gpu_type_name(text: str) -> str | None:
    """Canonical name of a GPU type however it is typed ("a100 80gb", "A100_80GB", "RTX PRO 6000",
    "H100!"), or None if it is not one of GPU_TYPES."""
    return _GPU_NAMES.get(_gpu_key(text))


def default_gpu_type(gpu_type: str, rates: dict[str, float]) -> str:
    """The GPU type of a job that names none, in a run on gpu_type that offers the types in rates
    ({}: gpu_type only): its own type if offered, else H100, else the first type offered."""
    own = gpu_type_name(gpu_type)
    if not rates or own in rates:
        return own or gpu_type.rstrip("!")
    return "H100" if "H100" in rates else next(name for name in GPU_TYPES if name in rates)


MAX_SANDBOX_TIMEOUT_S = 24 * 3600  # Modal's hard limit
MIN_JOB_TIMEOUT_S = 60
MAX_EXEC_TIMEOUT_S = 600
MAX_JOBS_PER_RUN = 1000
MAX_WAIT_S = 55  # long-poll ceiling, below Modal's web request limit

HOUSEKEEPING_INTERVAL_S = 15
VOLUME_SCAN_INTERVAL_S = 60  # storage measurement, also the storage-limit check
METRICS_INTERVAL_S = 60  # GPU/host samples from every job machine (gateway/metrics.py)
MAX_METRIC_SAMPLES_PER_RUN = 20_000  # one per machine per minute: e.g. 8 machines for 40 hours


def cluster_gpu(gpu_type: str) -> bool:
    return gpu_type.rstrip("!").upper() in CLUSTER_GPU_TYPES


def max_nodes(gpu_type: str, max_gpus: int) -> int:
    """Machines a job may use: several only on cluster GPU types, within the run's GPU limit."""
    if not cluster_gpu(gpu_type):
        return 1
    return max(1, min(MAX_NODES, max_gpus // MAX_GPUS_PER_JOB))
