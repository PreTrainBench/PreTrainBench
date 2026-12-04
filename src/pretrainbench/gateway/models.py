"""Records persisted by the gateway and request bodies accepted from the agent."""

from __future__ import annotations

import posixpath
import re
import time
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from pretrainbench.config import (
    CPU_PER_GPU,
    MAX_EXEC_TIMEOUT_S,
    MAX_GPUS_PER_JOB,
    MAX_NODES,
    MEMORY_GB_PER_GPU,
    MEMORY_GB_PER_MACHINE,
    RUN_ID_PATTERN,
    WORKSPACE,
    default_gpu_type,
    gpu_type_name,
)

JobStatus = Literal[
    "PENDING",  # admitted, sandbox being created
    "RUNNING",
    "COMPLETED",  # exit code 0
    "FAILED",  # non-zero exit
    "TIMEOUT",  # hit its own time limit
    "CANCELLED",  # cancelled by the agent, or at run close
    "DEADLINE",  # killed at the run's wall-clock deadline
    "ERROR",  # could not be started (nothing charged)
]
ACTIVE = ("PENDING", "RUNNING")

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class ImageSpec(BaseModel):
    """Image for a job: a registry image (default: the base image) plus optional layers."""

    base: str | None = Field(default=None, max_length=256)
    apt: list[str] = Field(default_factory=list, max_length=64)
    pip: list[str] = Field(default_factory=list, max_length=128)
    commands: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("apt", "pip", "commands")
    @classmethod
    def _short_items(cls, v: list[str]) -> list[str]:
        for item in v:
            if not item or len(item) > 1024:
                raise ValueError("image entries must be 1-1024 characters")
        return v


def workspace_path(p: str) -> str:
    """Normalise a path and require it to be inside the workspace."""
    if not p.startswith("/"):
        p = posixpath.join(WORKSPACE, p)
    norm = posixpath.normpath(p)
    if norm != WORKSPACE and not norm.startswith(WORKSPACE + "/"):
        raise ValueError(f"path must be inside {WORKSPACE}")
    return norm


class JobCreate(BaseModel):
    gpus: int = Field(ge=1, le=MAX_GPUS_PER_JOB)  # per machine
    nodes: int = Field(default=1, ge=1, le=MAX_NODES)  # machines (>1: multi-node job)
    timeout_s: int = Field(ge=1)
    gpu_type: str | None = Field(default=None, max_length=64)  # None: the run's default type
    command: list[str] | None = Field(default=None, max_length=512)  # None = idle allocation
    name: str | None = None
    image: ImageSpec = Field(default_factory=ImageSpec)
    env: dict[str, str] = Field(default_factory=dict, max_length=64)
    workdir: str = WORKSPACE
    log_path: str | None = None  # may contain %j (job id) and %x (job name)
    request_id: str | None = Field(default=None, max_length=64)  # idempotency key

    @field_validator("name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        if v is not None and not NAME_RE.match(v):
            raise ValueError("name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
        return v

    @field_validator("command")
    @classmethod
    def _command(cls, v: list[str] | None) -> list[str] | None:
        if v is not None:
            if not v:
                raise ValueError("command must not be empty")
            if sum(len(a) for a in v) > 64 * 1024:
                raise ValueError("command is too long; put it in a script under /workspace")
        return v

    @field_validator("env")
    @classmethod
    def _env(cls, v: dict[str, str]) -> dict[str, str]:
        for k, val in v.items():
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$", k) or len(val) > 8192:
                raise ValueError(f"invalid environment variable {k!r}")
        return v

    @field_validator("workdir")
    @classmethod
    def _workdir(cls, v: str) -> str:
        return workspace_path(v)

    @field_validator("log_path")
    @classmethod
    def _log_path(cls, v: str | None) -> str | None:
        if v is not None:
            workspace_path(v.replace("%j", "0").replace("%x", "x"))
        return v


class ExecRequest(BaseModel):
    command: list[str] | str
    timeout_s: int = Field(default=300, ge=1, le=MAX_EXEC_TIMEOUT_S)
    workdir: str = WORKSPACE

    @field_validator("workdir")
    @classmethod
    def _workdir(cls, v: str) -> str:
        return workspace_path(v)


class MetricsSample(BaseModel):
    """Raw readings a job machine sends once a minute (parsed by metrics.parse_sample)."""

    node: int = Field(default=0, ge=0, lt=MAX_NODES)
    nvidia_smi: str = Field(default="", max_length=8192)
    loadavg: str = Field(default="", max_length=256)
    meminfo: str = Field(default="", max_length=1024)
    stat: str = Field(default="", max_length=256)  # the start of /proc/stat (its "cpu" line)


class NodeReport(BaseModel):
    """What a held machine sends about once a second (multinode.py, _Node)."""

    node: int = Field(ge=0, lt=MAX_NODES)
    attempt: str = Field(pattern=r"^[0-9a-f]{1,64}$")  # new each time the machine starts
    ips: list[str] = Field(default_factory=list, max_length=MAX_NODES)  # every machine's address, in rank order
    refreshed_at: float = 0  # when its /workspace was last refreshed
    started: dict[str, dict] = Field(default_factory=dict)  # job id -> JobRecord.workspace entry
    exited: dict[str, int] = Field(default_factory=dict)  # job id -> exit code
    exec_ids: list[str] = Field(default_factory=list, max_length=256)  # the exec commands it knows of
    exec: list[dict] = Field(default_factory=list, max_length=1024)  # their output and exit codes
    metrics: MetricsSample | None = None  # once a minute


class RunOpen(BaseModel):
    run_id: str = Field(pattern=rf"^{RUN_ID_PATTERN}$")
    token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gpu_type: str = "H100!"
    budget_gpu_hours: float = Field(gt=0)
    max_gpus: int = Field(ge=1, le=512)
    wallclock_hours: float = Field(gt=0)
    volume_name: str
    cpu_per_gpu: float = Field(default=CPU_PER_GPU, gt=0, le=32)
    memory_gb_per_machine: int = Field(default=MEMORY_GB_PER_MACHINE, ge=0, le=256)
    memory_gb_per_gpu: int = Field(default=MEMORY_GB_PER_GPU, ge=1, le=256)
    # The agent's own machine: sandboxes in this Modal app carrying the tag alloc=<run_id>.
    # Their view of the volume is refreshed so they see what GPU jobs write.
    agent_app: str = "__harbor__"
    storage_limit_bytes: int | None = Field(default=None, gt=0)
    # GPU types jobs may pick, by config.GPU_TYPES name, each with the H100-equivalent GPU-hours
    # charged per GPU-hour; the budget is then in H100-equivalent GPU-hours. Empty: every job runs
    # on gpu_type and a GPU-hour costs 1.
    gpu_rates: dict[str, float] = Field(default_factory=dict)
    # False: the run has its GPUs for its whole time and no GPU-hour budget. Jobs are not refused for
    # GPU-hours and the agent is not shown them; budget_gpu_hours is then every GPU-hour it could use.
    gpu_hour_budget: bool = True
    # Machines held for the whole run, which every job runs on (service.py, "held machines"), each
    # with held_gpus_per_node GPUs. 0: every job gets machines of its own, started when it is admitted.
    held_nodes: int = Field(default=0, ge=0, le=2)
    held_gpus_per_node: int = Field(default=0, ge=0, le=MAX_GPUS_PER_JOB)
    # The first job's number. A continued run (launch.py --continue-from) carries on from the stopped
    # run's numbering, so job numbers and log names on the volume they share never repeat.
    next_job_id: int = Field(default=1001, ge=1001)

    @field_validator("gpu_rates")
    @classmethod
    def _gpu_rates(cls, v: dict[str, float]) -> dict[str, float]:
        rates = {}
        for name, rate in v.items():
            canonical = gpu_type_name(name)
            if canonical is None or not rate > 0:
                raise ValueError(f"unknown GPU type or rate {name!r}: {rate!r}")
            rates[canonical] = float(rate)
        return rates


class JobRecord(BaseModel):
    job_id: int
    name: str
    gpus: int  # per machine
    nodes: int = 1
    gpu_type: str = ""  # canonical name (config.GPU_TYPES) in runs that offer several types; else ""
    rate: float = 1.0  # H100-equivalent GPU-hours charged per GPU-hour
    budgeted: bool = True  # False: the run has no GPU-hour budget, and the agent is not shown GPU-hours
    timeout_s: int  # effective limit actually given to Modal
    requested_timeout_s: int
    command: list[str] | None
    image: ImageSpec
    env: dict[str, str]
    workdir: str
    log_path: str  # absolute, inside the workspace
    request_id: str | None = None
    status: JobStatus = "PENDING"
    sandbox_id: str | None = None
    submitted_at: float
    started_at: float | None = None
    ended_at: float | None = None
    returncode: int | None = None
    reserved_gpu_hours: float
    charged_gpu_hours: float = 0.0
    terminated_by: str | None = None  # "user" | "deadline" | "close" | "finish" | "time_limit" | "restarted"
    terminate_confirmed: bool = False  # the backend accepted the terminate (Gateway._terminate_flagged)
    start_token_sha256: str | None = None  # the job's machines report their start (multi-node) and metrics with this
    error: str | None = None
    end_detail: dict | None = None  # what Modal said about how the job ended, raw (not shown to the agent)
    # Multi-node: the attempt id each machine first started under, and later starts under a new
    # id (Modal starting the job over on new machines after one was killed).
    node_attempts: dict[str, str] = Field(default_factory=dict)
    restarts: list[dict] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    # On held machines, by machine rank: the GPUs it has there, the id the machine was running
    # under when it started the job's command, the command's exit code there, and what the machine's
    # /workspace was when it started: {"refreshed": bool, "as_of": time of its last refresh,
    # "reason": why not, "jobs": the jobs running there}.
    placement: dict[str, list[int]] = Field(default_factory=dict)
    node_started: dict[str, str] = Field(default_factory=dict)
    node_rc: dict[str, int] = Field(default_factory=dict)
    workspace: dict[str, dict] = Field(default_factory=dict)

    @property
    def held(self) -> bool:
        return bool(self.placement)

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    @property
    def total_gpus(self) -> int:
        return self.gpus * self.nodes

    def public(self, now: float) -> dict:
        """What the agent is shown about a job."""
        end = self.ended_at if self.ended_at is not None else now
        elapsed = max(0.0, end - self.started_at) if self.started_at is not None else 0.0
        info = {
            "job_id": self.job_id,
            "name": self.name,
            "status": self.status,
            "gpus": self.total_gpus,
            "gpu_type": self.gpu_type,
            "nodes": self.nodes,
            "timeout_s": self.timeout_s,
            "elapsed_s": round(elapsed, 1),
            "returncode": self.returncode,
            "log_path": self.log_path,
            "command": self.command,
            "gpu_hours": round(self.charged_gpu_hours if not self.active
                               else self.total_gpus * elapsed / 3600 * self.rate, 4),
            "error": self.error,
        }
        if not self.gpu_type:  # a run with one GPU type
            del info["gpu_type"]
        if not self.budgeted:
            del info["gpu_hours"]
        if note := self.workspace_note():
            info["note"] = note
        return info

    def workspace_note(self) -> str:
        """What the agent is told when a machine could not refresh /workspace for this job."""
        notes = []
        for rank, w in sorted(self.workspace.items()):
            if w.get("refreshed"):
                continue
            others = [str(j) for j in w.get("jobs") or [] if j != self.job_id]
            where = "this job's machine" if self.nodes == 1 else f"machine {rank}"
            if others:
                why = f"job {others[0]} is" if len(others) == 1 else f"jobs {', '.join(others)} are"
                why = f"{why} already running on {where}"
            else:
                why = f"/workspace on {where} could not be refreshed ({w.get('reason') or 'unknown reason'})"
            as_of = time.strftime("%H:%M:%S UTC", time.gmtime(w.get("as_of") or 0))
            notes.append(f"{why}, so this job sees files written elsewhere only as of {as_of}")
        return "; ".join(notes)


class RunRecord(BaseModel):
    run_id: str
    token_sha256: str
    gpu_type: str
    budget_gpu_hours: float
    max_gpus: int
    wallclock_hours: float
    volume_name: str
    cpu_per_gpu: float = CPU_PER_GPU
    memory_gb_per_machine: int = 0  # runs opened before this setting existed had none
    memory_gb_per_gpu: int = MEMORY_GB_PER_GPU
    agent_app: str = "__harbor__"
    gpu_rates: dict[str, float] = Field(default_factory=dict)  # see RunOpen
    gpu_hour_budget: bool = True  # see RunOpen
    held_nodes: int = 0  # see RunOpen
    held_gpus_per_node: int = 0
    node_token_sha256: str | None = None  # the held machines report with this token
    hold_id: str | None = None  # the backend's handle on the held machines, to release them
    hold_released_at: float | None = None
    # Held machines that have reported, by rank: {"attempt": id new each time the machine starts,
    # "ips": every machine's address in rank order, "first_seen", "refreshed_at"}.
    nodes: dict[str, dict] = Field(default_factory=dict)
    app_name: str
    created_at: float
    started_at: float | None = None
    deadline: float | None = None
    finished_at: float | None = None  # agent exited; no new jobs
    closed_at: float | None = None
    next_job_id: int = 1001
    event_seq: int = 0
    rejections: int = 0
    jobs: dict[str, JobRecord] = Field(default_factory=dict)
    volume_bytes: int | None = None
    volume_bytes_at: float | None = None
    volume_bytes_peak: int = 0
    storage_limit_bytes: int | None = None
    storage_exceeded: bool = False  # jobs stopped and refused until usage is back under the limit
    synced_at: float | None = None  # last successful refresh of the agent's view
    sync_error: str | None = None

    @property
    def closed(self) -> bool:
        return self.closed_at is not None

    def machine_memory_gb(self, gpus: int) -> int:
        """RAM of one machine of a job with this many GPUs on it."""
        return self.memory_gb_per_machine + self.memory_gb_per_gpu * gpus

    def default_gpu_type(self) -> str:
        """The GPU type of a job that names none (config.default_gpu_type)."""
        return default_gpu_type(self.gpu_type, self.gpu_rates)
