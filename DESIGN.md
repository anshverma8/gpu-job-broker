# Design & Engineering Decisions

## 1. Architecture Overview
- **Zero external infrastructure:** FastAPI + Pydantic v2 + SQLite (WAL mode) + local CPU retrieval models (`BAAI/bge-small-en-v1.5`, `rank-bm25`, `cross-encoder/ms-marco-MiniLM-L-6-v2`). Evaluators can install dependencies and run all 40 tests in under 3 minutes with no Docker containers or paid API keys.
- **Deterministic event-driven simulation:** All clock progression is virtual (`sim_state.clock` in SQLite). Every stochastic outcome in `FakeCloudProvider` (`boot_eta`, `will_fail`, `interrupt_at`, capacity outage windows) is seeded from `(seed, node_id)` or `(seed, instance_type, time_window)` and persisted on the node row.
- **Restart safety:** Every job submission, allocation interval, node transition (`launching -> ready -> draining -> terminated`), and billing event is committed inside re-entrant `BEGIN IMMEDIATE` transactions. Crashing and reopening the SQLite file mid-run reproduces the exact same node fates, job timelines, and bills as an uninterrupted run (`test_restart_mid_run_matches_uninterrupted_run`).

## 2. Resolving Stakeholder Tensions
- **ML Engineers (low wait) vs. Finance (low idle cost):**
  - *Anti-thundering-herd provisioning:* Before launching new nodes, `_provision()` counts GPUs already booting on `launching` nodes so queued bursts pack into larger shared nodes (`gpu-m`/`gpu-l`) instead of launching redundant nodes up to the 10-node ceiling.
  - *Idle reaper (`N = 5` minutes):* Because cloud billing enforces a 10-minute minimum and boot takes 4–8 minutes, reaping at `N = 0` causes thrashing and double minimum charges. A 5-minute idle grace window (measured from `max(ready_at, last_job_finished_at)`) absorbs short inter-arrival gaps while capping idle tail waste.
  - *Failure resilience:* Capacity outages occur in 10-minute deterministic windows per instance type; failed launches leave jobs queued and retry on 60-second virtual intervals rather than rejecting submissions. The 3% of nodes that never become ready fail at 15 minutes and are billed for those 15 minutes.
- **Security (team isolation) vs. Utilization & 10-Node Cap:**
  - Enforcing strict single-tenant nodes under a hard 10-node ceiling would starve small 1-GPU jobs (`vision` alone submits 264 jobs) and inflate idle overhead.
  - Implemented **Soft Team Affinity** (a 1-GPU tie-break bonus toward nodes already hosting the same team) inside best-fit packing. Strict single-tenant isolation is left as a future policy toggle once the node ceiling scales beyond 10.
- **Fairness & Priority Policy:**
  - Queue order: `(-effective_priority, team_active_gpus, submitted_at, job_id)`.
  - High priority orders ahead of normal/low without preempting running jobs (avoiding lost compute on non-checkpointed training runs).
  - Starvation prevention: queued jobs gain +1 priority tier every 30 minutes of wait time, and teams with fewer currently active GPUs win ties (deficit fairness).
- **Cost Attribution (`GET /reports/cost`):**
  - Covers both terminated and currently alive nodes clipped to `[start, end]`, enforcing the 10-minute minimum charge on terminated nodes.
  - Each team pays `(team_gpu_seconds / node_gpus) * hourly_rate` for active usage. Node overhead (boot time, idle tail, fragmentation, minimum-charge padding) is distributed proportionally to each team's active GPU-seconds on that node. Nodes that never ran a job (e.g., failed launches or cancelled-during-boot) are reported explicitly under `unallocated_cost` so `sum(team_totals) + unallocated_cost == total_cost` reconciles to the cent.

## 3. Data Anomalies Handled
- **`data/trace.csv` (494 rows):**
  - *Out-of-order timestamps:* 15 adjacent pairs arrived out of order; rows are sorted stably by `(submitted_at, original_row_index)` before replay.
  - *Invalid GPU counts:* Row 86 (`gpus=3`) and Row 391 (`gpus=16`) violate the `{1, 2, 4, 8}` single-node contract. Both are logged and skipped during replay (492 replayed) rather than silently mutated; the HTTP API enforces strict `422` validation and SQLite enforces a `CHECK` constraint.
  - *Duplicate rows:* 13 exact duplicate rows appear without client idempotency keys and are preserved as distinct trace submissions (while API clients deduplicate via `client_key`, returning `200` on exact retry and `409` on payload mismatch).
  - *Severe runtime underestimation:* Estimates cap at 240 min while actual runtimes reach 2,880 min; replay uses `actual_minutes` solely as the simulator's completion clock while the scheduler only sees `estimated_minutes`.
- **`data/failure_logs.jsonl` (59 rows):**
  - *Boilerplate & mock secrets:* Long logs contain 70+ lines of `DEBUG heartbeat ok`, `WARN deprecated flag`, `WARN slow dataloader`, and mock `Bearer`/`SERVICE_PASSWORD` lines. `extract_log_signal()` strips these before indexing so queries like *"reset my account password"* (`Q11`) do not match unrelated logs.
  - *Empty resolutions (`F910`, `F911`, `F912`):* Kept indexed for recall/precision; API returns `resolution: null` and `status: "unresolved"`.
  - *Ambiguous duplicate log (`F900`, `F901`):* Identical timeout logs with different root causes are preserved as distinct records so both candidate resolutions surface.

## 4. Trace Replay Policy Comparison (`data/trace.csv`, seed=42)

| Policy | Total Cost | Overhead % | Nodes Launched | Requeues | Overall p50 / p95 / p99 Wait |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `on_demand_best_fit` | **$2,981.49** | 24.1% | 139 | 0 | 5.6m / 123.7m / 134.6m |
| `hybrid_spot_fallback` | **$2,483.43** | 26.6% | 150 | 21 | 5.7m / 135.7m / 147.4m |

- **Key finding:** Routing `low`/`normal` jobs to 35%-price interruptible nodes—with automatic fallback to on-demand after a single reclaim—cuts weekly spend by **$498.06 (16.71%)** with almost identical median wait times (`5.6m` vs `5.7m`).
- **Why fallback matters:** Testing naive spot without fallback caused multi-day `speech` jobs (up to 48 hours) to suffer repeated reclaims without checkpointing, exploding `speech` p99 wait to >9,000 minutes and eliminating the cost savings. Promoting reclaimed jobs to on-demand bounds worst-case tail latency (`speech` p99 drops to 313.3m) while keeping full savings on short/medium jobs.
- **Why `vision` has higher median wait (`46.0m`):** `vision` submits 264/492 jobs (often in bursts), so deficit fairness intentionally prioritizes lower-volume teams (`forecast`, `nlp`, `platform`) during contention under the 10-node cap.

## 5. Retrieval / AI Track Design & Limitations
- **Pipeline:** Log denoiser (`parser.py`) -> Hybrid Dense (`BAAI/bge-small-en-v1.5`) + Lexical (`BM25Okapi`) over denoised log + resolution text -> Reciprocal Rank Fusion (top 20) -> Cross-Encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) -> resolution-class score propagation.
- **Evaluation (`data/retrieval_queries.jsonl`):** **Precision@3 = 1.0000**, **Precision@5 = 1.0000** across all 18 in-domain queries, and **6/6** out-of-domain queries (`Q03`, `Q11`, `Q12`, `Q16`, `Q17`, `Q23`) correctly return `[]`.
- **Known limitations:**
  - *Narrow OOD margin:* Out-of-domain gating combines cross-encoder logit (`>= -8.0`) and dense cosine (`>= 0.65`, where OOD max is `0.633` and in-domain min is `0.669`). Unseen edge-case operational queries near that boundary could slip through; a dedicated domain classifier or larger labeled negative set would widen the margin.
  - *Numeric normalization:* `_NUM` currently strips all numbers in the dense/BM25 representation (while preserving them for the cross-encoder); in production, stripping should target long step/job/shard IDs while keeping short HTTP/exit codes (`401`, `403`, `137`).

## 6. What Was Cut & Next Steps
- **Cut for the 3-hour cap:** Strict single-tenant node pools, checkpoint-resume partial progress tracking for reclaimed spot jobs, authentication/RBAC per team, and an external vector store (embedded numpy + BM25 is faster and simpler at 59–10k logs).
- **Next steps in production:** Add a configurable `strict_tenancy` flag, persist embeddings in Qdrant/pgvector with incremental log ingestion (`POST /rag/logs`), add checkpoint-aware remaining-runtime tracking on spot reclaim, and expose Prometheus metrics for queue depth and idle ratio.