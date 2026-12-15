"""Chronological discrete-event trace replay and policy comparison."""

from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .db import Database
from .models import VALID_GPUS, JobCreate, JobStatus, Priority
from .provider import FakeCloudProvider
from .scheduler import Broker

DEFAULT_TRACE_PATH = Path(__file__).resolve().parents[1] / "data" / "trace.csv"


def _parse_iso(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * p
    f = math.floor(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] if f == c else xs[f] * (c - k) + xs[c] * (k - f)


def replay_trace(
    trace_path: str | Path = DEFAULT_TRACE_PATH,
    *,
    policy: str = "on_demand_best_fit",
    seed: int = 42,
    idle_minutes: float = 5.0,
) -> dict[str, Any]:
    """Replay a CSV job trace in exact chronological order under the selected policy.

    Supported policies:
      - 'on_demand_best_fit': All jobs run on on-demand nodes with priority/fairness + best-fit packing.
      - 'hybrid_spot_fallback': Non-high-priority jobs launch on 35%-cost interruptible nodes;
        if reclaimed, they automatically fall back to on-demand so long runs never loop.
      - 'hybrid_spot_naive': Non-high-priority jobs stay on interruptible nodes even after reclaim
        (useful to demonstrate why naive spot fails on multi-day jobs without checkpointing).
    """
    if policy not in {"on_demand_best_fit", "hybrid_spot_fallback", "hybrid_spot_naive"}:
        raise ValueError(f"unknown policy: {policy}")

    t0_wall = time.perf_counter()
    raw_rows: list[tuple[int, float, dict[str, str]]] = []
    with open(trace_path, newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            raw_rows.append((idx, _parse_iso(row["submitted_at"]), row))

    out_of_order_pairs = sum(1 for a, b in zip(raw_rows, raw_rows[1:]) if b[1] < a[1])
    raw_rows.sort(key=lambda item: (item[1], item[0]))

    valid_rows: list[tuple[int, float, dict[str, str]]] = []
    skipped_rows: list[dict[str, Any]] = []
    seen_exact: set[tuple[str, ...]] = set()
    duplicate_rows_kept = 0

    for idx, ts, r in raw_rows:
        sig = (
            r["submitted_at"],
            r["team"],
            r["gpus"],
            r["estimated_minutes"],
            r["actual_minutes"],
            r["priority"],
            r["outcome"],
        )
        if sig in seen_exact:
            duplicate_rows_kept += 1
        seen_exact.add(sig)

        gpus = int(r["gpus"])
        if gpus not in VALID_GPUS:
            skipped_rows.append(
                {
                    "row_index": idx,
                    "submitted_at": r["submitted_at"],
                    "team": r["team"],
                    "gpus": gpus,
                    "reason": "invalid_gpu_count",
                }
            )
            continue
        valid_rows.append((idx, ts, r))

    if not valid_rows:
        raise ValueError("trace contains no valid rows")

    start_ts = valid_rows[0][1]
    db = Database(":memory:")
    db.set_clock(start_ts)
    provider = FakeCloudProvider(seed, db)
    broker = Broker(
        db,
        provider,
        idle_minutes=idle_minutes,
        fallback_on_reclaim=(policy == "hybrid_spot_fallback"),
    )

    try:
        i = 0
        total = len(valid_rows)
        while i < total:
            ts = valid_rows[i][1]
            if ts > broker.now:
                broker.advance(ts - broker.now)
            batch: list[JobCreate] = []
            while i < total and valid_rows[i][1] == ts:
                orig_idx, _, r = valid_rows[i]
                prio = Priority(r["priority"])
                use_spot = policy.startswith("hybrid_spot") and prio != Priority.high
                batch.append(
                    JobCreate(
                        team=r["team"],
                        gpus=int(r["gpus"]),
                        priority=prio,
                        estimated_minutes=float(r["estimated_minutes"]),
                        actual_minutes=float(r["actual_minutes"]),
                        interruptible=use_spot,
                        expected_outcome=JobStatus(r["outcome"]),
                        client_key=f"trace-{orig_idx}",
                    )
                )
                i += 1
            broker.submit_many(batch)

        # Drain all remaining running/queued jobs and idle nodes cleanly.
        while True:
            nxt = broker._next_event_time(broker.now)
            if nxt is None:
                break
            broker.advance(nxt - broker.now)

        end_ts = broker.now
        report = broker.cost_report(start_ts, end_ts)
        jobs = broker.list_jobs()
        nodes = broker.list_nodes()
    finally:
        db.close()

    waits_by_team: dict[str, list[float]] = defaultdict(list)
    outcomes: dict[str, int] = defaultdict(int)
    requeues = 0
    for j in jobs:
        outcomes[j["status"]] += 1
        requeues += j["requeues"]
        if j["started_at"] is not None:
            waits_by_team[j["team"]].append((j["started_at"] - j["submitted_at"]) / 60.0)

    all_waits = [w for vals in waits_by_team.values() for w in vals]
    wait_by_team = {
        team: {
            "jobs": len(vals),
            "p50_min": round(percentile(vals, 0.50), 2),
            "p95_min": round(percentile(vals, 0.95), 2),
            "p99_min": round(percentile(vals, 0.99), 2),
        }
        for team, vals in sorted(waits_by_team.items())
    }
    overall_wait = {
        "p50_min": round(percentile(all_waits, 0.50), 2),
        "p95_min": round(percentile(all_waits, 0.95), 2),
        "p99_min": round(percentile(all_waits, 0.99), 2),
    }

    active_cost = sum(t.active_cost for t in report.teams.values())
    overhead_cost = sum(t.overhead_cost for t in report.teams.values()) + report.unallocated_cost
    overhead_pct = (overhead_cost / report.total_cost * 100.0) if report.total_cost else 0.0

    return {
        "policy": policy,
        "seed": seed,
        "idle_minutes": idle_minutes,
        "wall_seconds": round(time.perf_counter() - t0_wall, 3),
        "total_rows": len(raw_rows),
        "replayed_jobs": len(valid_rows),
        "skipped_rows": skipped_rows,
        "out_of_order_pairs": out_of_order_pairs,
        "duplicate_rows_kept": duplicate_rows_kept,
        "outcomes": dict(outcomes),
        "stuck_jobs": sum(1 for j in jobs if j["status"] in ("queued", "running")),
        "total_requeues": requeues,
        "nodes_launched": len(nodes),
        "launch_failures": sum(1 for n in nodes if n["termination_reason"] == "launch_failure"),
        "interruptions": sum(1 for n in nodes if n["termination_reason"] == "interrupted"),
        "total_cost": round(report.total_cost, 2),
        "active_cost": round(active_cost, 2),
        "overhead_cost": round(overhead_cost, 2),
        "overhead_pct": round(overhead_pct, 2),
        "overall_wait": overall_wait,
        "wait_by_team": wait_by_team,
        "cost_by_team": {k: v.model_dump() for k, v in sorted(report.teams.items())},
    }
