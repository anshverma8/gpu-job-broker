from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .parser import extract_log_signal

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "failure_logs.jsonl"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES = 20
RRF_K = 60
# Minimum best cross-encoder logit; calibrated on data/retrieval_queries.jsonl
# (out-of-domain queries top out at -9.7 or below except Q03, which the cosine gate rejects).
MIN_LOGIT = -8.0
# Minimum best dense cosine; the cross-encoder alone cannot separate Q03 (-3.7) from in-domain Q05/Q06 (-5.0/-6.2).
MIN_COSINE = 0.65

_TOKEN = re.compile(r"[a-z0-9]+")
_NUM = re.compile(r"\b\d+(?:\.\d+)?\b")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class FailureLogRetriever:
    def __init__(self, path: Path = DATA_PATH, min_logit: float = MIN_LOGIT) -> None:
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.min_logit = min_logit
        self.records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        self.signals = [extract_log_signal(r["log"]) for r in self.records]
        # Numbers (job ids, shard ids, steps) are noise for matching; normalise them away.
        self.docs = [_NUM.sub("", s) for s in self.signals]
        self.lex_docs = [f"{d}\n{r['resolution']}" for d, r in zip(self.docs, self.records)]
        self.rerank_docs = [f"{r['resolution']}\n{d}" for d, r in zip(self.docs, self.records)]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.lex_docs])
        self.embedder = SentenceTransformer(DENSE_MODEL)
        self.matrix = self.embedder.encode(self.lex_docs, normalize_embeddings=True, convert_to_numpy=True)
        self.reranker = CrossEncoder(RERANK_MODEL)

    def _rank(self, scores: np.ndarray) -> list[int]:
        return list(np.argsort(-scores, kind="stable"))

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        q = extract_log_signal(query)
        qn = _NUM.sub("", q)
        qv = self.embedder.encode(BGE_QUERY_PREFIX + qn, normalize_embeddings=True, convert_to_numpy=True)
        dense = self.matrix @ qv
        lex = np.asarray(self.bm25.get_scores(tokenize(qn)))
        fused: dict[int, float] = {}
        for ranking in (self._rank(dense), self._rank(lex) if lex.any() else []):
            for pos, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + pos + 1)
        cand = sorted(fused, key=lambda i: -fused[i])[:CANDIDATES]
        logits = self.reranker.predict([(q, self.rerank_docs[i]) for i in cand])
        top = float(max(logits))
        if top < self.min_logit or float(dense.max()) < MIN_COSINE:
            return []
        # Records sharing a resolution are the same failure class: score the class by its best
        # reranked member so a weakly-phrased sibling is not ranked below unrelated records.
        group_score: dict[str, float] = {}
        for i, lg in zip(cand, logits):
            res = self.records[i].get("resolution") or ""
            if res:
                group_score[res] = max(group_score.get(res, -1e9), float(lg))
        own = {i: float(lg) for i, lg in zip(cand, logits)}
        scored = []
        for i, rec in enumerate(self.records):
            res = rec.get("resolution") or ""
            base = group_score.get(res) if res else None
            if base is None:
                if i not in own:
                    continue
                base = own[i]
            scored.append((i, base + 0.01 * own.get(i, base) + 1e-3 * float(dense[i])))
        scored.sort(key=lambda t: -t[1])
        out = []
        for idx, score in scored[:top_k]:
            rec = self.records[idx]
            resolution = rec.get("resolution") or None
            out.append({
                "id": rec["id"],
                "team": rec.get("team"),
                "log": rec["log"],
                "resolution": resolution,
                "status": "resolved" if resolution else "unresolved",
                "score": round(score, 4),
            })
        return out
