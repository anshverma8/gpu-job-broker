from __future__ import annotations

import os
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel

from .db import Database
from .models import ClockAdvance, CostReport, JobCreate, JobOut, NodeOut
from .provider import FakeCloudProvider
from .scheduler import Broker, IdempotencyConflict, JobNotCancellable, JobNotFound


def parse_time(value: str) -> float:
    """Accept virtual seconds ('3600') or an ISO-8601 timestamp (naive means UTC)."""
    try:
        return float(value)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(422, f"invalid time: {value!r}") from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class RagQuery(BaseModel):
    query: str | None = None
    log: str | None = None
    top_k: int = 5


_retriever = None


def get_retriever():
    """Lazy-load the RAG models so importing app.main stays cheap."""
    global _retriever
    if _retriever is None:
        from .rag.retriever import FailureLogRetriever

        _retriever = FailureLogRetriever()
    return _retriever


def create_app(db_path: str = "broker.sqlite3", seed: int = 42, idle_minutes: float = 5.0,
               broker: Broker | None = None) -> FastAPI:
    if broker is None:
        db = Database(db_path)
        broker = Broker(db, FakeCloudProvider(seed, db), idle_minutes=idle_minutes)
    app = FastAPI(title="GPU Broker")
    app.state.broker = broker

    @app.post("/jobs", response_model=JobOut, status_code=201)
    def create_job(payload: JobCreate, response: Response) -> dict:
        try:
            job, created = broker.submit(payload)
        except IdempotencyConflict:
            raise HTTPException(409, "client_key already used with a different request") from None
        if not created:
            response.status_code = 200
        return job

    @app.get("/jobs", response_model=list[JobOut])
    def list_jobs(status: str | None = None, team: str | None = None) -> list[dict]:
        return broker.list_jobs(status, team)

    @app.get("/jobs/{job_id}", response_model=JobOut)
    def get_job(job_id: int) -> dict:
        job = broker.get_job(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job

    @app.post("/jobs/{job_id}/cancel", response_model=JobOut)
    def cancel_job(job_id: int) -> dict:
        try:
            return broker.cancel(job_id)
        except JobNotFound:
            raise HTTPException(404, "job not found") from None
        except JobNotCancellable:
            raise HTTPException(409, "job already finished") from None

    @app.get("/nodes", response_model=list[NodeOut])
    def list_nodes(status: str | None = None) -> list[dict]:
        return broker.list_nodes(status)

    @app.get("/reports/cost", response_model=CostReport)
    def cost_report(start: str = Query(default="0"), end: str | None = None) -> CostReport:
        s = parse_time(start)
        e = parse_time(end) if end is not None else broker.now
        if e <= s:
            raise HTTPException(422, "end must be greater than start")
        return broker.cost_report(s, e)

    @app.post("/clock/advance")
    def advance_clock(body: ClockAdvance) -> dict:
        return {"clock": broker.advance(body.total_seconds)}

    def run_rag(text: str | None, top_k: int) -> list[dict]:
        if not text or not text.strip():
            raise HTTPException(422, "provide 'query' or 'log'")
        return get_retriever().search(text, top_k=max(1, min(top_k, 20)))

    @app.post("/rag/query")
    def rag_query_post(body: RagQuery) -> list[dict]:
        return run_rag(body.query or body.log, body.top_k)

    @app.get("/rag/query")
    def rag_query_get(query: str | None = None, log: str | None = None, top_k: int = 5) -> list[dict]:
        return run_rag(query or log, top_k)

    return app


app = create_app(os.environ.get("BROKER_DB", "broker.sqlite3"), int(os.environ.get("BROKER_SEED", "42")))
