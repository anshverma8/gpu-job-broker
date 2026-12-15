# Engineering Constraints
- Python 3.11+, FastAPI, Pydantic v2, SQLite (WAL mode), pytest.
- Zero Docker, zero paid API keys, zero time.sleep().
- Modular layout under `app/` (`db.py`, `models.py`, `provider.py`, `scheduler.py`, `simulator.py`, `main.py`, `rag/`) and `tests/`.
- Persist ALL state transitions (including launching -> ready -> terminated) to SQLite for true restart safety.
- Account for in-flight booting node GPUs before launching new nodes (prevent thundering herd).
- Use local embeddings (`BAAI/bge-small-en-v1.5`) + BM25 + CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with log denoising for RAG—NO hardcoded query-specific synonym dictionaries.
