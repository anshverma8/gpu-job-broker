"""Deterministic fake cloud. Every random outcome is derived from (seed, node_id) and
persisted on the node row, so a restart reproduces the exact same node fate and bill."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .db import Database

MIN_BILLED_SECONDS = 600.0
LAUNCH_FAILURE_SECONDS = 900.0
INTERRUPTIBLE_PRICE_FACTOR = 0.35


@dataclass(frozen=True)
class InstanceType:
    name: str
    gpus: int
    hourly_rate: float


INSTANCE_TYPES: dict[str, InstanceType] = {
    "gpu-s": InstanceType("gpu-s", 1, 1.00),
    "gpu-m": InstanceType("gpu-m", 4, 4.50),
    "gpu-l": InstanceType("gpu-l", 8, 8.50),
}
TYPES_BY_SIZE = sorted(INSTANCE_TYPES.values(), key=lambda t: t.gpus)


class ProviderError(Exception):
    pass


class CapacityUnavailable(ProviderError):
    pass


class NodeLimitReached(ProviderError):
    pass


@dataclass(frozen=True)
class NodeEvent:
    node_id: int
    kind: str  # ready | draining | terminated
    at: float
    reason: str | None = None


def billed_end(node: dict, now: float) -> float:
    """End of the billed interval: alive nodes accrue to `now`; terminated nodes pay the minimum."""
    if node["terminated_at"] is None:
        return now
    return max(node["terminated_at"], node["launched_at"] + MIN_BILLED_SECONDS)


class FakeCloudProvider:
    def __init__(
        self,
        seed: int,
        db: Database,
        *,
        max_nodes: int = 10,
        boot_range: tuple[float, float] = (240.0, 480.0),
        launch_failure_prob: float = 0.03,
        interrupt_rate_per_hour: float = 0.05,
        interrupt_notice: float = 120.0,
        capacity_window: float = 600.0,
        capacity_burst_prob: dict[str, float] | None = None,
    ) -> None:
        self.seed = seed
        self.db = db
        self.max_nodes = max_nodes
        self.boot_range = boot_range
        self.launch_failure_prob = launch_failure_prob
        self.interrupt_rate_per_hour = interrupt_rate_per_hour
        self.interrupt_notice = interrupt_notice
        self.capacity_window = capacity_window
        self.capacity_burst_prob = capacity_burst_prob or {"gpu-s": 0.05, "gpu-m": 0.15, "gpu-l": 0.25}

    def _rng(self, *parts: object) -> random.Random:
        return random.Random(":".join(str(p) for p in (self.seed, *parts)))

    def capacity_available(self, instance_type: str, now: float) -> bool:
        """Stateless bursty outages: whole time windows are unavailable together."""
        window = int(now // self.capacity_window)
        p = self.capacity_burst_prob.get(instance_type, 0.0)
        return self._rng("capacity", instance_type, window).random() >= p

    def alive_count(self) -> int:
        return self.db.one("SELECT COUNT(*) AS c FROM nodes WHERE status != 'terminated'")["c"]  # type: ignore[index]

    def launch(self, instance_type: str, now: float, interruptible: bool = False) -> int:
        spec = INSTANCE_TYPES[instance_type]
        if self.alive_count() >= self.max_nodes:
            raise NodeLimitReached(f"max {self.max_nodes} alive nodes")
        if not self.capacity_available(instance_type, now):
            raise CapacityUnavailable(instance_type)

        rate = spec.hourly_rate * (INTERRUPTIBLE_PRICE_FACTOR if interruptible else 1.0)
        with self.db.transaction():
            cur = self.db.execute(
                "INSERT INTO nodes(instance_type, gpus, hourly_rate, interruptible, status, launched_at, boot_eta)"
                " VALUES (?,?,?,?, 'launching', ?, ?)",
                (spec.name, spec.gpus, rate, int(interruptible), now, now),
            )
            node_id = int(cur.lastrowid)  # type: ignore[arg-type]
            will_fail = self._rng("fail", node_id).random() < self.launch_failure_prob
            boot = self._rng("boot", node_id).uniform(*self.boot_range)
            interrupt_at = None
            if interruptible:
                rate_per_s = self.interrupt_rate_per_hour / 3600.0
                u = self._rng("interrupt", node_id).random()
                interrupt_at = now + (-math.log(1.0 - u) / rate_per_s)
            self.db.execute(
                "UPDATE nodes SET will_fail=?, boot_eta=?, interrupt_at=? WHERE id=?",
                (int(will_fail), now + boot, interrupt_at, node_id),
            )
            self.db.execute(
                "INSERT INTO billing_events(node_id, kind, at, detail) VALUES (?, 'launch', ?, ?)",
                (node_id, now, instance_type),
            )
        return node_id

    def _next_node_event(self, n: dict) -> tuple[float, str, str | None] | None:
        status = n["status"]
        ia = n["interrupt_at"]
        if status == "launching":
            cands: list[tuple[float, str, str | None]] = []
            if n["will_fail"]:
                cands.append((n["launched_at"] + LAUNCH_FAILURE_SECONDS, "terminated", "launch_failure"))
            else:
                cands.append((n["boot_eta"], "ready", None))
            if ia is not None:
                cands.append((ia, "terminated", "interrupted"))
            return min(cands, key=lambda c: c[0])
        if status == "ready" and ia is not None:
            notice = max(ia - self.interrupt_notice, n["ready_at"] or 0.0)
            return (notice, "draining", None)
        if status == "draining" and ia is not None:
            return (ia, "terminated", "interrupted")
        return None

    def next_due_time(self) -> float | None:
        times = []
        for n in self.db.all("SELECT * FROM nodes WHERE status != 'terminated'"):
            ev = self._next_node_event(n)
            if ev:
                times.append(ev[0])
        return min(times) if times else None

    def process_due(self, now: float) -> list[NodeEvent]:
        """Apply all provider-driven transitions with time <= now, in time order."""
        events: list[NodeEvent] = []
        while True:
            best: tuple[float, int, str, str | None] | None = None
            for n in self.db.all("SELECT * FROM nodes WHERE status != 'terminated'"):
                ev = self._next_node_event(n)
                if ev and ev[0] <= now and (best is None or (ev[0], n["id"]) < (best[0], best[1])):
                    best = (ev[0], n["id"], ev[1], ev[2])
            if best is None:
                return events
            at, node_id, kind, reason = best
            if kind == "ready":
                self.db.execute(
                    "UPDATE nodes SET status='ready', ready_at=? WHERE id=?", (at, node_id)
                )
                self.db.execute(
                    "INSERT INTO billing_events(node_id, kind, at) VALUES (?, 'ready', ?)", (node_id, at)
                )
            elif kind == "draining":
                self.db.execute("UPDATE nodes SET status='draining' WHERE id=?", (node_id,))
                self.db.execute(
                    "INSERT INTO billing_events(node_id, kind, at, detail) VALUES (?, 'interrupt_notice', ?, ?)",
                    (node_id, at, "2 minute notice"),
                )
            else:
                self.terminate(node_id, at, reason or "terminated")
            events.append(NodeEvent(node_id, kind, at, reason))

    def terminate(self, node_id: int, now: float, reason: str) -> float:
        """Terminate a node and record its final bill. Returns the amount billed."""
        with self.db.transaction():
            node = self.db.one("SELECT * FROM nodes WHERE id=?", (node_id,))
            if node is None or node["status"] == "terminated":
                return 0.0
            self.db.execute(
                "UPDATE nodes SET status='terminated', terminated_at=?, termination_reason=? WHERE id=?",
                (now, reason, node_id),
            )
            node["terminated_at"] = now
            seconds = billed_end(node, now) - node["launched_at"]
            amount = seconds * node["hourly_rate"] / 3600.0
            self.db.execute(
                "INSERT INTO billing_events(node_id, kind, at, billed_seconds, amount, detail)"
                " VALUES (?, 'terminate', ?, ?, ?, ?)",
                (node_id, now, seconds, amount, reason),
            )
            return amount
