from __future__ import annotations

import os

import pytest

os.environ.setdefault("BROKER_DB", os.path.join(os.environ.get("TMPDIR", "/tmp"), "broker_import_test.sqlite3"))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.rag.evaluate import evaluate, load_queries  # noqa: E402
from app.rag.parser import extract_log_signal  # noqa: E402
from app.main import get_retriever  # noqa: E402

OOD = ["Q03", "Q11", "Q12", "Q16", "Q17", "Q23"]


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_parser_strips_boilerplate_keeps_signal():
    raw = "DEBUG heartbeat ok\nWARN slow dataloader: 3 ms per batch\nINFO epoch 3 started\nFileNotFoundError: x\nINFO scheduler: job 1\nBearer abc"
    assert extract_log_signal(raw) == "FileNotFoundError: x"


def test_post_query_and_log(client):
    r = client.post("/rag/query", json={"query": "no space left on device in scratch"})
    assert r.status_code == 200 and r.json()[0]["id"] in {f"F0{n}" for n in range(31, 37)}
    r = client.post("/rag/query", json={"log": "INFO epoch 3 started\nImageNotFound\nNCCL error: unhandled system error\nDEBUG heartbeat ok"})
    assert r.status_code == 200 and r.json()[0]["id"] in {f"F0{n}" for n in range(25, 31)}


def test_get_query(client):
    assert client.get("/rag/query", params={"query": "loss turned to NaN after a few epochs"}).json()


def test_unresolved_has_null_resolution(client):
    hits = client.post("/rag/query", json={"query": "container killed with exit code 137", "top_k": 10}).json()
    f910_like = [h for h in hits if h["id"] in {"F910", "F911", "F912"}]
    assert f910_like and all(h["resolution"] is None and h["status"] == "unresolved" for h in f910_like)
    assert all(h["status"] == "resolved" and h["resolution"] for h in hits if h["id"] not in {"F910", "F911", "F912"})


def test_f910_indexed_and_duplicates_distinct():
    r = get_retriever()
    ids = [rec["id"] for rec in r.records]
    assert len(ids) == 59 and {"F900", "F901", "F910"} <= set(ids)


def test_out_of_domain_returns_empty(client):
    queries = {q["qid"]: q["query"] for q in load_queries()}
    for qid in OOD:
        assert client.post("/rag/query", json={"query": queries[qid]}).json() == [], qid


def test_precision():
    res = evaluate(get_retriever())
    assert res["n"] == 18 and not res["ood_failures"]
    assert res["p3"] >= 0.95 and res["p5"] >= 0.95
