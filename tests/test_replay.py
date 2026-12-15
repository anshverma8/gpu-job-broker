from __future__ import annotations

from app.simulator import DEFAULT_TRACE_PATH, replay_trace


def test_on_demand_replay_completes_cleanly():
    res = replay_trace(DEFAULT_TRACE_PATH, policy="on_demand_best_fit", seed=42)
    assert res["total_rows"] == 494
    assert res["replayed_jobs"] == 492
    assert len(res["skipped_rows"]) == 2
    assert {r["gpus"] for r in res["skipped_rows"]} == {3, 16}
    assert res["out_of_order_pairs"] > 0
    assert res["stuck_jobs"] == 0
    assert res["outcomes"] == {"succeeded": 443, "failed": 31, "cancelled": 18}
    assert res["total_cost"] > 0
    assert set(res["wait_by_team"]) == {"forecast", "nlp", "platform", "speech", "vision"}


def test_hybrid_spot_fallback_reduces_total_cost():
    base = replay_trace(DEFAULT_TRACE_PATH, policy="on_demand_best_fit", seed=42)
    spot = replay_trace(DEFAULT_TRACE_PATH, policy="hybrid_spot_fallback", seed=42)
    assert spot["stuck_jobs"] == 0
    assert spot["total_requeues"] > 0
    assert spot["total_cost"] < base["total_cost"]
