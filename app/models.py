from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

VALID_GPUS = (1, 2, 4, 8)


class Priority(StrEnum):
    high = "high"
    normal = "normal"
    low = "low"

    @property
    def rank(self) -> int:
        return {"high": 2, "normal": 1, "low": 0}[self.value]


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class NodeStatus(StrEnum):
    launching = "launching"
    ready = "ready"
    draining = "draining"
    terminated = "terminated"


class JobCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    team: str = Field(min_length=1)
    gpus: int
    priority: Priority = Priority.normal
    estimated_minutes: float = Field(gt=0)
    actual_minutes: float | None = Field(default=None, gt=0)
    interruptible: bool = False
    expected_outcome: JobStatus = JobStatus.succeeded
    client_key: str | None = Field(default=None, min_length=1)

    @field_validator("gpus", mode="before")
    @classmethod
    def _strict_gpus(cls, v: Any) -> Any:
        if isinstance(v, bool) or not isinstance(v, int) or v not in VALID_GPUS:
            raise ValueError(f"gpus must be one of {list(VALID_GPUS)}")
        return v

    @property
    def runtime_minutes(self) -> float:
        return self.actual_minutes if self.actual_minutes is not None else self.estimated_minutes


class JobOut(BaseModel):
    id: int
    client_key: str | None
    team: str
    gpus: int
    priority: Priority
    estimated_minutes: float
    actual_minutes: float
    interruptible: bool
    status: JobStatus
    submitted_at: float
    started_at: float | None
    finished_at: float | None
    node_id: int | None
    requeues: int


class NodeOut(BaseModel):
    id: int
    instance_type: str
    gpus: int
    used_gpus: int = 0
    hourly_rate: float
    interruptible: bool
    status: NodeStatus
    will_fail: bool
    launched_at: float
    boot_eta: float
    ready_at: float | None
    last_job_finished_at: float | None
    interrupt_at: float | None
    terminated_at: float | None
    termination_reason: str | None


class ClockAdvance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seconds: float = Field(default=0, ge=0)
    minutes: float = Field(default=0, ge=0)

    @property
    def total_seconds(self) -> float:
        return self.seconds + self.minutes * 60.0


class TeamCost(BaseModel):
    gpu_hours: float = 0.0
    active_cost: float = 0.0
    overhead_cost: float = 0.0
    total_cost: float = 0.0


class NodeCost(BaseModel):
    node_id: int
    instance_type: str
    status: NodeStatus
    cost: float


class CostReport(BaseModel):
    start: float
    end: float
    total_cost: float
    teams: dict[str, TeamCost]
    unallocated_cost: float
    nodes: list[NodeCost]
