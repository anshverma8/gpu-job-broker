"""Event-driven GPU broker: priority/fair scheduling, best-fit packing, provisioning,
idle reaping and cost attribution. Every transition is persisted to SQLite."""
from __future__ import annotations

import math
from typing import Any

from .db import Database
from .models import CostReport, JobCreate, NodeCost, TeamCost
from .provider import (
    TYPES_BY_SIZE,
    CapacityUnavailable,
    FakeCloudProvider,
    NodeLimitReached,
    billed_end,
)

RETRY_INTERVAL = 60.0


class JobNotFound(Exception):
    pass


class JobNotCancellable(Exception):
    pass


class IdempotencyConflict(Exception):
    pass


class Broker:
    def __init__(
        self,
        db: Database,
        provider: FakeCloudProvider,
        *,
        idle_minutes: float = 5.0,
        aging_minutes: float = 30.0,
        fallback_on_reclaim: bool = False,
    ) -> None:
        self.db = db
        self.provider = provider
        self.idle_seconds = idle_minutes * 60.0
        self.aging_seconds = aging_minutes * 60.0
        self.fallback_on_reclaim = fallback_on_reclaim
        # Conservative after restart: re-evaluate provisioning on the next retry boundary.
        self._retry_pending = True

    @property
    def now(self) -> float:
        return self.db.get_clock()

    # ---------------------------------------------------------------- jobs
    def submit(self, payload: JobCreate) -> tuple[dict[str, Any], bool]:
        results = self.submit_many([payload])
        return results[0]

    def submit_many(self, payloads: list[JobCreate]) -> list[tuple[dict[str, Any], bool]]:
        """Insert jobs (idempotent on client_key) and schedule once for the whole batch."""
        out: list[tuple[dict[str, Any], bool]] = []
        with self.db.transaction():
            now = self.now
            for p in payloads:
                if p.client_key is not None:
                    existing = self.db.one("SELECT * FROM jobs WHERE client_key=?", (p.client_key,))
                    if existing is not None:
                        if not self._same_request(existing, p):
                            raise IdempotencyConflict(p.client_key)
                        out.append((existing, False))
                        continue
                cur = self.db.execute(
                    "INSERT INTO jobs(client_key, team, gpus, priority, estimated_minutes, actual_minutes,"
                    " interruptible, expected_outcome, status, submitted_at) VALUES (?,?,?,?,?,?,?,?, 'queued', ?)",
                    (p.client_key, p.team, p.gpus, p.priority.value, p.estimated_minutes,
                     p.runtime_minutes, int(p.interruptible), p.expected_outcome.value, now),
                )
                out.append(({"id": cur.lastrowid}, True))
            self._step(now)
            return [(self.get_job(r["id"]), created) for r, created in out]  # type: ignore[misc]

    @staticmethod
    def _same_request(row: dict, p: JobCreate) -> bool:
        return (
            row["team"] == p.team and row["gpus"] == p.gpus and row["priority"] == p.priority.value
            and row["estimated_minutes"] == p.estimated_minutes
            and row["actual_minutes"] == p.runtime_minutes
            and bool(row["interruptible"]) == p.interruptible
        )

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM jobs WHERE id=?", (job_id,))

    def list_jobs(self, status: str | None = None, team: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM jobs WHERE 1=1", []
        if status:
            sql += " AND status=?"
            params.append(status)
        if team:
            sql += " AND team=?"
            params.append(team)
        return self.db.all(sql + " ORDER BY id", params)

    def cancel(self, job_id: int) -> dict[str, Any]:
        with self.db.transaction():
            job = self.get_job(job_id)
            if job is None:
                raise JobNotFound(job_id)
            if job["status"] == "cancelled":
                return job
            if job["status"] in ("succeeded", "failed"):
                raise JobNotCancellable(job_id)
            now = self.now
            if job["status"] == "running":
                self._end_allocation(job_id, now, "cancelled")
                self.db.execute(
                    "UPDATE nodes SET last_job_finished_at=? WHERE id=?", (now, job["node_id"])
                )
            self.db.execute(
                "UPDATE jobs SET status='cancelled', finished_at=? WHERE id=?", (now, job_id)
            )
            self._step(now)
            return self.get_job(job_id)  # type: ignore[return-value]

    # --------------------------------------------------------------- nodes
    def list_nodes(self, status: str | None = None) -> list[dict[str, Any]]:
        sql = (
            "SELECT n.*, COALESCE((SELECT SUM(gpus) FROM job_allocations a"
            " WHERE a.node_id=n.id AND a.ended_at IS NULL), 0) AS used_gpus FROM nodes n"
        )
        params: list[Any] = []
        if status:
            sql += " WHERE n.status=?"
            params.append(status)
        return self.db.all(sql + " ORDER BY n.id", params)

    # --------------------------------------------------------------- clock
    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("cannot move the clock backwards")
        target = self.now + seconds
        while True:
            with self.db.transaction():
                now = self.now
                nxt = self._next_event_time(now)
                t = target if nxt is None or nxt > target else nxt
                self.db.set_clock(t)
                self._step(t)
            if t >= target:
                return t

    # ----------------------------------------------------------- the step
    def _step(self, now: float) -> None:
        self._finish_jobs(now)
        for ev in self.provider.process_due(now):
            if ev.kind == "terminated":
                self._requeue_node_jobs(ev.node_id, ev.at)
        self._schedule(now)
        self._reap_idle(now)

    def _job_end(self, job: dict) -> float:
        return job["started_at"] + job["actual_minutes"] * 60.0

    def _finish_jobs(self, now: float) -> None:
        running = self.db.all("SELECT * FROM jobs WHERE status='running'")
        for job in sorted(running, key=lambda j: (self._job_end(j), j["id"])):
            end = self._job_end(job)
            if end > now:
                continue
            outcome = job.get("expected_outcome") or "succeeded"
            self.db.execute(
                "UPDATE jobs SET status=?, finished_at=? WHERE id=?", (outcome, end, job["id"])
            )
            self._end_allocation(job["id"], end, outcome)
            self.db.execute(
                "UPDATE nodes SET last_job_finished_at=MAX(COALESCE(last_job_finished_at, 0), ?) WHERE id=?",
                (end, job["node_id"]),
            )

    def _end_allocation(self, job_id: int, at: float, reason: str) -> None:
        self.db.execute(
            "UPDATE job_allocations SET ended_at=?, end_reason=? WHERE job_id=? AND ended_at IS NULL",
            (at, reason, job_id),
        )

    def _requeue_node_jobs(self, node_id: int, at: float) -> None:
        for job in self.db.all("SELECT * FROM jobs WHERE status='running' AND node_id=?", (node_id,)):
            self._end_allocation(job["id"], at, "interrupted")
            if self.fallback_on_reclaim:
                self.db.execute(
                    "UPDATE jobs SET status='queued', node_id=NULL, started_at=NULL, interruptible=0, requeues=requeues+1 WHERE id=?",
                    (job["id"],),
                )
            else:
                self.db.execute(
                    "UPDATE jobs SET status='queued', node_id=NULL, started_at=NULL, requeues=requeues+1 WHERE id=?",
                    (job["id"],),
                )

    # ------------------------------------------------------------ priority
    def _sort_key(self, job: dict, now: float, team_active: dict[str, int]) -> tuple:
        rank = {"high": 2, "normal": 1, "low": 0}[job["priority"]]
        waited = now - job["submitted_at"]
        if waited > self.aging_seconds:
            rank = min(2, rank + int(waited // self.aging_seconds))
        # Higher effective priority first; then the team with the fewest active GPUs
        # (largest fair-share deficit); then FIFO.
        return (-rank, team_active.get(job["team"], 0), job["submitted_at"], job["id"])

    # ---------------------------------------------------------- scheduling
    def _schedule(self, now: float) -> None:
        queued = self.db.all("SELECT * FROM jobs WHERE status='queued'")
        if not queued:
            self._retry_pending = False
            return

        used: dict[int, int] = {}
        team_active: dict[str, int] = {}
        teams_on_node: dict[int, set[str]] = {}
        for a in self.db.all("SELECT * FROM job_allocations WHERE ended_at IS NULL"):
            used[a["node_id"]] = used.get(a["node_id"], 0) + a["gpus"]
            team_active[a["team"]] = team_active.get(a["team"], 0) + a["gpus"]
            teams_on_node.setdefault(a["node_id"], set()).add(a["team"])
        ready = [n for n in self.db.all("SELECT * FROM nodes WHERE status='ready'")]

        remaining = list(queued)
        unplaced: list[dict] = []
        while remaining:
            job = min(remaining, key=lambda j: self._sort_key(j, now, team_active))
            remaining.remove(job)
            best, best_key = None, None
            for n in ready:
                free = n["gpus"] - used.get(n["id"], 0)
                if free < job["gpus"] or (n["interruptible"] and not job["interruptible"]):
                    continue
                affinity = job["team"] in teams_on_node.get(n["id"], ())
                key = (free - job["gpus"] - (1 if affinity else 0), 0 if n["interruptible"] == job["interruptible"] else 1, n["id"])
                if best_key is None or key < best_key:
                    best, best_key = n, key
            if best is None:
                unplaced.append(job)
                continue
            self._start_job(job, best, now)
            used[best["id"]] = used.get(best["id"], 0) + job["gpus"]
            team_active[job["team"]] = team_active.get(job["team"], 0) + job["gpus"]
            teams_on_node.setdefault(best["id"], set()).add(job["team"])

        self._provision(unplaced)

    def _start_job(self, job: dict, node: dict, now: float) -> None:
        self.db.execute(
            "UPDATE jobs SET status='running', node_id=?, started_at=? WHERE id=?",
            (node["id"], now, job["id"]),
        )
        self.db.execute(
            "INSERT INTO job_allocations(job_id, node_id, team, gpus, started_at) VALUES (?,?,?,?,?)",
            (job["id"], node["id"], job["team"], job["gpus"], now),
        )

    def _provision(self, unplaced: list[dict]) -> None:
        """Launch nodes for unplaced jobs, first counting GPUs on nodes that are still booting."""
        self._retry_pending = False
        if not unplaced:
            return
        now = self.now
        # A node's fate (will_fail) is unknown to the scheduler, so every launching node counts.
        bins = [
            {"free": n["gpus"], "interruptible": bool(n["interruptible"])}
            for n in self.db.all("SELECT * FROM nodes WHERE status='launching'")
        ]
        for idx, job in enumerate(unplaced):
            fit = [
                b for b in bins
                if b["free"] >= job["gpus"] and (job["interruptible"] or not b["interruptible"])
            ]
            if fit:
                b = min(fit, key=lambda b: b["free"])
                b["free"] -= job["gpus"]
                continue
            demand = sum(j["gpus"] for j in unplaced[idx:])
            want = min(max(demand, job["gpus"]), 8)
            for t in (t for t in TYPES_BY_SIZE if t.gpus >= want):
                try:
                    self.provider.launch(t.name, now, bool(job["interruptible"]))
                except CapacityUnavailable:
                    self._retry_pending = True
                    continue
                except NodeLimitReached:
                    return
                bins.append({"free": t.gpus - job["gpus"], "interruptible": bool(job["interruptible"])})
                break

    # -------------------------------------------------------------- reaper
    def _idle_since(self, node: dict) -> float:
        return max(node["ready_at"] or 0.0, node["last_job_finished_at"] or 0.0)

    def _reap_idle(self, now: float) -> None:
        busy = {r["node_id"] for r in self.db.all(
            "SELECT DISTINCT node_id FROM job_allocations WHERE ended_at IS NULL")}
        for n in self.db.all("SELECT * FROM nodes WHERE status IN ('ready','draining')"):
            if n["id"] in busy:
                continue
            if n["status"] == "draining":
                self.provider.terminate(n["id"], now, "drained")
            elif now >= self._idle_since(n) + self.idle_seconds:
                self.provider.terminate(n["id"], now, "idle")

    # --------------------------------------------------------- next event
    def _next_event_time(self, now: float) -> float | None:
        times: list[float] = []
        for j in self.db.all("SELECT * FROM jobs WHERE status='running'"):
            times.append(self._job_end(j))
        t = self.provider.next_due_time()
        if t is not None:
            times.append(t)
        busy = {r["node_id"] for r in self.db.all(
            "SELECT DISTINCT node_id FROM job_allocations WHERE ended_at IS NULL")}
        for n in self.db.all("SELECT * FROM nodes WHERE status='ready'"):
            if n["id"] not in busy:
                times.append(self._idle_since(n) + self.idle_seconds)
        queued = self.db.all("SELECT submitted_at FROM jobs WHERE status='queued'")
        for j in queued:
            waited = now - j["submitted_at"]
            k = max(1, math.floor(waited / self.aging_seconds) + 1) if waited > 0 else 1
            times.append(j["submitted_at"] + k * self.aging_seconds)
        if queued and self._retry_pending:
            times.append((math.floor(now / RETRY_INTERVAL) + 1) * RETRY_INTERVAL)
        future = [x for x in times if x > now]
        return min(future) if future else None

    # ---------------------------------------------------------- cost report
    def cost_report(self, start: float, end: float) -> CostReport:
        if end <= start:
            raise ValueError("end must be greater than start")
        with self.db.transaction():
            now = self.now
            allocs: dict[int, list[dict]] = {}
            for a in self.db.all("SELECT * FROM job_allocations"):
                allocs.setdefault(a["node_id"], []).append(a)

            teams: dict[str, TeamCost] = {}
            unallocated = 0.0
            node_costs: list[NodeCost] = []

            for n in self.db.all("SELECT * FROM nodes ORDER BY id"):
                lo = max(start, n["launched_at"])
                hi = min(end, billed_end(n, now))
                if hi <= lo:
                    continue
                node_cost = (hi - lo) * n["hourly_rate"] / 3600.0
                per_gpu_second = n["hourly_rate"] / n["gpus"] / 3600.0
                gpu_seconds: dict[str, float] = {}
                for a in allocs.get(n["id"], []):
                    a_lo = max(lo, a["started_at"])
                    a_hi = min(hi, a["ended_at"] if a["ended_at"] is not None else now)
                    if a_hi > a_lo:
                        gpu_seconds[a["team"]] = gpu_seconds.get(a["team"], 0.0) + (a_hi - a_lo) * a["gpus"]
                active = {t: s * per_gpu_second for t, s in gpu_seconds.items()}
                overhead = max(0.0, node_cost - sum(active.values()))
                total_gs = sum(gpu_seconds.values())
                if total_gs > 0:
                    for t, s in gpu_seconds.items():
                        tc = teams.setdefault(t, TeamCost())
                        tc.gpu_hours += s / 3600.0
                        tc.active_cost += active[t]
                        tc.overhead_cost += overhead * s / total_gs
                else:
                    unallocated += node_cost
                node_costs.append(NodeCost(node_id=n["id"], instance_type=n["instance_type"],
                                           status=n["status"], cost=round(node_cost, 6)))

            for tc in teams.values():
                tc.total_cost = tc.active_cost + tc.overhead_cost
            total = sum(tc.total_cost for tc in teams.values()) + unallocated
            for tc in teams.values():
                tc.gpu_hours = round(tc.gpu_hours, 6)
                tc.active_cost = round(tc.active_cost, 6)
                tc.overhead_cost = round(tc.overhead_cost, 6)
                tc.total_cost = round(tc.total_cost, 6)
            return CostReport(start=start, end=end, total_cost=round(total, 6), teams=teams,
                              unallocated_cost=round(unallocated, 6), nodes=node_costs)
