from __future__ import annotations

import os

import pytest

os.environ.setdefault("BROKER_DB", os.path.join(os.environ.get("TMPDIR", "/tmp"), "broker_import_test.sqlite3"))

from fastapi.testclient import TestClient  # noqa: E402

from app.db import Database  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import JobCreate  # noqa: E402
from app.provider import CapacityUnavailable, FakeCloudProvider  # noqa: E402
from app.scheduler import Broker  # noqa: E402

MIN = 60.0
NO_BURST = {"gpu-s": 0.0, "gpu-m": 0.0, "gpu-l": 0.0}
ALL_BURST = {"gpu-s": 1.0, "gpu-m": 1.0, "gpu-l": 1.0}


def make_broker(path, *, seed=7, idle_minutes=5.0, **kw) -> Broker:
    kw.setdefault("launch_failure_prob", 0.0)
    kw.setdefault("capacity_burst_prob", dict(NO_BURST))
    kw.setdefault("boot_range", (240.0, 240.0))
    db = Database(str(path))
    return Broker(db, FakeCloudProvider(seed, db, **kw), idle_minutes=idle_minutes)


def job(team="a", gpus=1, minutes=10, **kw) -> JobCreate:
    return JobCreate(team=team, gpus=gpus, estimated_minutes=minutes, **kw)


def nodes(b: Broker, status=None):
    return b.list_nodes(status)


@pytest.fixture
def broker(tmp_path):
    b = make_broker(tmp_path / "b.sqlite3")
    yield b
    b.db.close()


@pytest.fixture
def client(tmp_path):
    b = make_broker(tmp_path / "api.sqlite3")
    with TestClient(create_app(broker=b)) as c:
        yield c
    b.db.close()


# ------------------------------------------------------------------ API
def test_idempotent_client_key(client):
    body = {"team": "a", "gpus": 2, "estimated_minutes": 10, "client_key": "k1"}
    r1 = client.post("/jobs", json=body)
    r2 = client.post("/jobs", json=body)
    assert r1.status_code == 201 and r2.status_code == 200
    assert r1.json()["id"] == r2.json()["id"]
    assert len(client.get("/jobs").json()) == 1
    assert len(client.get("/nodes").json()) == 1
    conflict = client.post("/jobs", json={**body, "gpus": 4})
    assert conflict.status_code == 409


@pytest.mark.parametrize("gpus", [0, 3, 16, -1, "4", 4.5, True, None])
def test_invalid_gpus_422(client, gpus):
    r = client.post("/jobs", json={"team": "a", "gpus": gpus, "estimated_minutes": 5})
    assert r.status_code == 422


def test_missing_job_404_and_cancel_404(client):
    assert client.get("/jobs/999").status_code == 404
    assert client.post("/jobs/999/cancel").status_code == 404


def test_db_rejects_invalid_gpus_directly(broker):
    with pytest.raises(Exception):
        broker.db.execute(
            "INSERT INTO jobs(team,gpus,priority,estimated_minutes,actual_minutes,status,submitted_at)"
            " VALUES ('a',3,'normal',1,1,'queued',0)"
        )


def test_clock_advance_cancel_and_report_endpoints(client):
    jid = client.post("/jobs", json={"team": "a", "gpus": 1, "estimated_minutes": 30}).json()["id"]
    assert client.post("/clock/advance", json={"minutes": 5}).json()["clock"] == 300.0
    j = client.get(f"/jobs/{jid}").json()
    assert j["status"] == "running"
    cancelled = client.post(f"/jobs/{jid}/cancel").json()
    assert cancelled["status"] == "cancelled"
    assert client.post(f"/jobs/{jid}/cancel").json()["status"] == "cancelled"
    rep = client.get("/reports/cost", params={"start": 0, "end": 300}).json()
    assert rep["total_cost"] > 0
    assert client.get("/reports/cost", params={"start": 10, "end": 5}).status_code == 422
    assert client.get("/reports/cost", params={"start": "1970-01-01T00:00:00Z", "end": 300}).status_code == 200


# ------------------------------------------------------------ provisioning
def test_ten_node_cap(broker):
    for i in range(12):
        broker.submit(job(team=f"t{i}", gpus=8, minutes=60))
    assert len([n for n in nodes(broker) if n["status"] != "terminated"]) == 10
    assert len(nodes(broker)) == 10
    broker.advance(10 * MIN)
    assert len(nodes(broker)) == 10
    assert len(broker.list_jobs("queued")) == 2
    assert len(broker.list_jobs("running")) == 10


def test_capacity_unavailable_burst_then_recovery(broker):
    prov = broker.provider
    prov.capacity_burst_prob = dict(ALL_BURST)
    with pytest.raises(CapacityUnavailable):
        prov.launch("gpu-s", broker.now)
    j, _ = broker.submit(job())
    assert j["status"] == "queued" and nodes(broker) == []
    broker.advance(5 * MIN)  # still bursting: retries must not crash or launch
    assert nodes(broker) == []
    prov.capacity_burst_prob = dict(NO_BURST)
    broker.advance(MIN)
    assert len(nodes(broker)) == 1
    broker.advance(10 * MIN)
    assert broker.get_job(j["id"])["status"] in ("running", "succeeded")


def test_capacity_burst_is_deterministic_and_windowed(tmp_path):
    b = make_broker(tmp_path / "x.sqlite3", capacity_burst_prob={"gpu-s": 0.5, "gpu-m": 0.5, "gpu-l": 0.5})
    p = b.provider
    states = [p.capacity_available("gpu-s", w * p.capacity_window) for w in range(40)]
    assert states == [p.capacity_available("gpu-s", w * p.capacity_window + 1) for w in range(40)]
    assert not all(states) and any(states)
    b.db.close()


def test_no_thundering_herd(broker):
    broker.submit_many([job(team="a") for _ in range(8)])
    ns = nodes(broker)
    assert [(n["instance_type"], n["status"]) for n in ns] == [("gpu-l", "launching")]
    for _ in range(3):  # repeated ticks while booting must not launch more
        broker.advance(MIN)
        assert len(nodes(broker)) == 1
    broker.submit(job(team="b"))  # all 8 booting GPUs are spoken for -> one more node
    assert len(nodes(broker)) == 2
    broker.advance(MIN)
    assert len(nodes(broker)) == 2


def test_booting_gpus_absorb_later_small_jobs(broker):
    broker.submit(job(gpus=4))
    assert [n["instance_type"] for n in nodes(broker)] == ["gpu-m"]
    # 4 GPUs booting but already claimed by the first job -> new capacity is required
    broker.submit(job(gpus=1))
    assert len(nodes(broker)) == 2


def test_will_fail_persisted_and_billed_15_min(tmp_path):
    b = make_broker(tmp_path / "f.sqlite3", launch_failure_prob=1.0)
    b.submit(job())
    assert nodes(b)[0]["will_fail"] == 1
    b.advance(14 * MIN)
    assert nodes(b)[0]["status"] == "launching"
    b.advance(MIN)
    n = nodes(b)[0]
    assert n["status"] == "terminated" and n["termination_reason"] == "launch_failure"
    assert n["terminated_at"] - n["launched_at"] == 15 * MIN
    bill = b.db.one("SELECT * FROM billing_events WHERE kind='terminate'")
    assert bill["billed_seconds"] == 15 * MIN and bill["amount"] == pytest.approx(0.25)
    b.db.close()


# -------------------------------------------------------------- scheduling
def test_priority_order_and_aging(broker):
    # Fill the only 8-GPU node so later jobs queue.
    broker.submit(job(team="x", gpus=8, minutes=120))
    broker.advance(5 * MIN)
    low, _ = broker.submit(job(team="a", gpus=8, minutes=10, priority="low"))
    broker.advance(MIN)
    high, _ = broker.submit(job(team="b", gpus=8, minutes=10, priority="high"))
    broker.advance(115 * MIN)
    broker.advance(0)
    assert broker.get_job(high["id"])["started_at"] <= broker.get_job(low["id"])["started_at"]


def test_aging_promotes_starving_low_priority(broker):
    broker.submit(job(team="x", gpus=8, minutes=300))
    broker.advance(5 * MIN)
    low, _ = broker.submit(job(team="a", gpus=8, minutes=10, priority="low"))
    broker.advance(40 * MIN)  # aged >30m -> normal; a newer normal job from a fresh team arrives
    normal, _ = broker.submit(job(team="b", gpus=8, minutes=10, priority="normal"))
    broker.advance(300 * MIN)
    # low aged to normal and has an earlier submit time
    assert broker.get_job(low["id"])["started_at"] < broker.get_job(normal["id"])["started_at"]


def test_team_deficit_breaks_ties(broker):
    broker.submit(job(team="hog", gpus=4, minutes=200))
    broker.advance(5 * MIN)  # 8-GPU? hog holds 4 GPUs on a gpu-m node
    broker.submit(job(team="hog", gpus=4, minutes=200))  # needs another node
    broker.advance(5 * MIN)
    # both nodes are now full of 'hog' jobs; two queued normal jobs of equal priority
    h2, _ = broker.submit(job(team="hog", gpus=4, minutes=10))
    n1, _ = broker.submit(job(team="newbie", gpus=4, minutes=10))
    broker.advance(300 * MIN)
    assert broker.get_job(n1["id"])["started_at"] <= broker.get_job(h2["id"])["started_at"]


def test_best_fit_prefers_tightest_node(broker):
    broker.submit_many([job(team="a", gpus=2, minutes=100), job(team="b", gpus=1, minutes=100)])
    broker.submit_many([job(team="c", gpus=4, minutes=100), job(team="d", gpus=4, minutes=10)])
    kinds = {n["instance_type"]: n["id"] for n in nodes(broker)}
    assert set(kinds) == {"gpu-m", "gpu-l"}
    broker.advance(15 * MIN)  # d is done: gpu-l has 4 free, gpu-m has 1 free
    e, _ = broker.submit(job(team="c", gpus=1, minutes=5))
    assert broker.get_job(e["id"])["node_id"] == kinds["gpu-m"]


# ------------------------------------------------------------------ reaper
def test_idle_reaper_timing(broker):
    j, _ = broker.submit(job(minutes=10))
    broker.advance(14 * MIN)  # ready 240, job 240..840 -> finished at 840
    n = nodes(broker)[0]
    finished = broker.get_job(j["id"])["finished_at"]
    assert finished == 240 + 600 and n["status"] == "ready"
    broker.advance(finished + 5 * MIN - 1 - broker.now)
    assert nodes(broker)[0]["status"] == "ready"
    broker.advance(1)
    n = nodes(broker)[0]
    assert n["status"] == "terminated" and n["terminated_at"] == finished + 5 * MIN
    assert n["termination_reason"] == "idle"


def test_idle_reaper_is_configurable(tmp_path):
    b = make_broker(tmp_path / "c.sqlite3", idle_minutes=1)
    j, _ = b.submit(job(minutes=1))
    b.advance(10 * MIN)
    n = nodes(b)[0]
    assert n["terminated_at"] == b.get_job(j["id"])["finished_at"] + MIN
    b.db.close()


def test_idle_measured_from_ready_when_never_used_and_min_billing(tmp_path):
    b = make_broker(tmp_path / "m.sqlite3")
    j, _ = b.submit(job(minutes=30))
    b.cancel(j["id"])  # cancelled while booting
    b.advance(20 * MIN)
    n = nodes(b)[0]
    assert n["terminated_at"] == n["ready_at"] + 5 * MIN == 540
    bill = b.db.one("SELECT * FROM billing_events WHERE kind='terminate'")
    assert bill["billed_seconds"] == 10 * MIN  # 9 min alive, 10 min minimum
    assert bill["amount"] == pytest.approx(10 / 60)
    rep = b.cost_report(0, 3600)
    assert rep.total_cost == pytest.approx(10 / 60, abs=1e-5)
    assert rep.unallocated_cost == pytest.approx(10 / 60, abs=1e-5)
    b.db.close()


def test_job_reuses_warm_node_instead_of_launching(broker):
    broker.submit(job(minutes=5))
    broker.advance(10 * MIN)  # job finished at 540, node idle
    j2, _ = broker.submit(job(minutes=5))
    assert broker.get_job(j2["id"])["status"] == "running"
    assert len(nodes(broker)) == 1


# -------------------------------------------------------------- billing
def test_windowed_cost_includes_live_and_terminated(broker):
    # Node 1: terminated within the window. Node 2: still alive at window end.
    broker.submit(job(team="a", minutes=10))  # gpu-s: 0..(240+600+300)=1140 -> billed 1140s
    broker.advance(30 * MIN)
    assert nodes(broker)[0]["status"] == "terminated"
    broker.submit(job(team="b", minutes=120))  # launched at 1800, alive at 3600
    broker.advance(30 * MIN)
    assert [n["status"] for n in nodes(broker)] == ["terminated", "ready"]

    rep = broker.cost_report(0, 3600)
    n1 = 1140 / 3600
    n2 = (3600 - 1800) / 3600
    assert rep.total_cost == pytest.approx(n1 + n2, abs=1e-5)
    assert rep.teams["a"].total_cost == pytest.approx(n1, abs=1e-5)
    assert rep.teams["a"].active_cost == pytest.approx(600 / 3600, abs=1e-5)
    assert rep.teams["b"].total_cost == pytest.approx(n2, abs=1e-5)
    assert rep.teams["b"].active_cost == pytest.approx((1800 - 240) / 3600, abs=1e-5)
    assert rep.unallocated_cost == 0

    # Clipped window covering only part of the live node
    part = broker.cost_report(2000, 2500)
    assert part.total_cost == pytest.approx(500 / 3600, abs=1e-5)
    assert part.teams["b"].active_cost == pytest.approx(460 / 3600, abs=1e-5)  # node ready at 2040

    # Window that ends before the live node's job starts: pure boot overhead
    boot = broker.cost_report(1800, 1900)
    assert boot.unallocated_cost == pytest.approx(100 / 3600, abs=1e-5)
    assert boot.teams == {}


def test_overhead_split_by_active_gpu_hours(broker):
    broker.submit_many([job(team="a", minutes=30), job(team="b", minutes=60)])
    broker.advance(3 * 60 * MIN)
    assert [n["instance_type"] for n in nodes(broker)] == ["gpu-m"]
    node = nodes(broker)[0]
    total = (node["terminated_at"] - node["launched_at"]) * 4.5 / 3600
    rep = broker.cost_report(0, 10 * 3600)
    assert rep.total_cost == pytest.approx(total, abs=1e-4)
    a, b = rep.teams["a"], rep.teams["b"]
    assert a.active_cost == pytest.approx(1800 * 4.5 / 4 / 3600, abs=1e-5)
    assert b.active_cost == pytest.approx(3600 * 4.5 / 4 / 3600, abs=1e-5)
    assert a.overhead_cost * 2 == pytest.approx(b.overhead_cost, abs=1e-5)
    assert a.total_cost + b.total_cost + rep.unallocated_cost == pytest.approx(rep.total_cost, abs=1e-5)


def test_interruptible_pricing_and_reclaim_requeues(tmp_path):
    b = make_broker(tmp_path / "i.sqlite3")
    j, _ = b.submit(job(minutes=600, interruptible=True))
    n = nodes(b)[0]
    assert n["hourly_rate"] == pytest.approx(0.35) and n["interrupt_at"] is not None
    b.db.execute("UPDATE nodes SET interrupt_at=1000 WHERE id=?", (n["id"],))
    n = nodes(b)[0]
    b.advance(1000 - 120 - b.now)
    assert nodes(b)[0]["status"] == "draining"
    b.advance(1000 - b.now)
    first = nodes(b)[0]
    assert first["status"] == "terminated" and first["termination_reason"] == "interrupted"
    assert b.get_job(j["id"])["requeues"] == 1
    alloc = b.db.all("SELECT ended_at, end_reason FROM job_allocations WHERE job_id=?", (j["id"],))[0]
    assert alloc == {"ended_at": 1000, "end_reason": "interrupted"}
    assert len(nodes(b)) == 2  # replacement launched for the requeued job
    b.db.close()


# -------------------------------------------------------------- restart
def _snapshot(b: Broker):
    keep = ("id", "instance_type", "status", "will_fail", "launched_at", "boot_eta", "ready_at",
            "terminated_at", "termination_reason", "last_job_finished_at")
    return (
        [{k: n[k] for k in keep} for n in b.list_nodes()],
        [(j["id"], j["status"], j["started_at"], j["finished_at"], j["node_id"]) for j in b.list_jobs()],
        b.cost_report(0, 20 * 3600).model_dump(),
        b.now,
    )


def _workload(b: Broker, phase: int) -> None:
    if phase == 0:
        b.submit_many([job(team="a", gpus=1, minutes=20, client_key="k1"),
                       job(team="b", gpus=4, minutes=40, client_key="k2"),
                       job(team="c", gpus=8, minutes=15, client_key="k3")])
        b.advance(6 * MIN)  # mid-boot / mid-run
    else:
        b.submit(job(team="a", gpus=2, minutes=25, client_key="k4"))
        b.advance(5 * 3600)


def test_restart_mid_run_matches_uninterrupted_run(tmp_path):
    kw = dict(launch_failure_prob=0.5, boot_range=(240.0, 480.0), seed=11)

    control = make_broker(tmp_path / "control.sqlite3", **kw)
    _workload(control, 0)
    _workload(control, 1)
    expected = _snapshot(control)
    control.db.close()

    path = tmp_path / "restart.sqlite3"
    first = make_broker(path, **kw)
    _workload(first, 0)
    mid_nodes = first.list_nodes()
    mid_clock = first.now
    first.db.close()  # "crash"

    second = make_broker(path, **kw)
    assert second.now == mid_clock
    assert [(n["id"], n["status"], n["will_fail"], n["boot_eta"]) for n in second.list_nodes()] == \
           [(n["id"], n["status"], n["will_fail"], n["boot_eta"]) for n in mid_nodes]
    # idempotency survives restart
    again, created = second.submit(job(team="a", gpus=1, minutes=20, client_key="k1"))
    assert created is False and again["id"] == 1
    _workload(second, 1)
    assert _snapshot(second) == expected
    assert any(n["will_fail"] for n in second.list_nodes())
    second.db.close()


def test_restart_preserves_billing_events_and_wal(tmp_path):
    path = tmp_path / "w.sqlite3"
    b = make_broker(path)
    b.submit(job(minutes=5))
    b.advance(30 * MIN)
    before = b.db.all("SELECT kind, at, billed_seconds, amount FROM billing_events ORDER BY id")
    assert [e["kind"] for e in before] == ["launch", "ready", "terminate"]
    assert b.db.one("PRAGMA journal_mode")["journal_mode"] == "wal"
    b.db.close()
    b2 = make_broker(path)
    assert b2.db.all("SELECT kind, at, billed_seconds, amount FROM billing_events ORDER BY id") == before
    b2.db.close()
