# Shared GPU Job Broker & Failure Log RAG Service

Take-home implementation for the R&D Engineer 4 (Python + RAG) exercise.

## Quickstart (< 5 minutes)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run all 40 tests (broker, persistence/restart, RAG precision, trace replay)
pytest -v

# Run RAG evaluation on data/retrieval_queries.jsonl
python -m app.rag.evaluate

# Run 7-day trace replay & policy comparison on data/trace.csv
python -m scripts.replay_trace

# Start HTTP API on [http://127.0.0.1:8000](http://127.0.0.1:8000) (OpenAPI docs at /docs)
uvicorn app.main:app --reload