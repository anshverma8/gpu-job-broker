from __future__ import annotations

import json
from pathlib import Path

from .retriever import FailureLogRetriever

QUERIES = Path(__file__).resolve().parents[2] / "data" / "retrieval_queries.jsonl"


def load_queries() -> list[dict]:
    return [json.loads(line) for line in QUERIES.read_text().splitlines() if line.strip()]


def precision_at(ids: list[str], expected: set[str], k: int) -> float:
    return sum(1 for i in ids[:k] if i in expected) / k


def evaluate(retriever: FailureLogRetriever | None = None, verbose: bool = False) -> dict:
    retriever = retriever or FailureLogRetriever()
    p3, p5, misses, ood_failures = [], [], [], []
    for q in load_queries():
        ids = [h["id"] for h in retriever.search(q["query"], top_k=5)]
        expected = set(q["expected_ids"])
        if not expected:
            if ids:
                ood_failures.append(q["qid"])
            if verbose:
                print(f"{q['qid']} OOD returned={ids}")
            continue
        a, b = precision_at(ids, expected, 3), precision_at(ids, expected, 5)
        p3.append(a)
        p5.append(b)
        if a < 1 or b < 1:
            misses.append((q["qid"], q["query"], ids))
        if verbose:
            print(f"{q['qid']} P@3={a:.2f} P@5={b:.2f} {ids}")
    return {"p3": sum(p3) / len(p3), "p5": sum(p5) / len(p5), "n": len(p3),
            "misses": misses, "ood_failures": ood_failures}


if __name__ == "__main__":
    r = evaluate(verbose=True)
    for m in r["misses"]:
        print("MISS", m)
    print("OOD non-empty:", r["ood_failures"])
    print(f"Queries: {r['n']}  Average P@3={r['p3']:.4f}  P@5={r['p5']:.4f}")
