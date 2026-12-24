"""Tahap 7 - Evaluasi retrieval.

Metrik (per query, pada cutoff k):
    Precision@k = |Relevan ∩ Top-k| / k
    Recall@k    = |Relevan ∩ Top-k| / |Relevan|
    F1@k        = 2 * P@k * R@k / (P@k + R@k)
    NDCG@k      = DCG@k / IDCG@k
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
QUERIES = BASE / "evaluation" / "queries.csv"
EVAL_DIR = BASE / "evaluation"


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
def precision_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def recall_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def f1_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def ndcg_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    """NDCG@k dengan relevansi biner; menghargai posisi dokumen relevan."""
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        if doc in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def first_relevant_rank(retrieved: List[str], relevant: set) -> int:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return i
    return 0


# ---------------------------------------------------------------------------
# Query dan evaluasi
# ---------------------------------------------------------------------------
def load_queries(path: str | Path = QUERIES) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            relevant = [x.strip() for x in row["relevant_doc_ids"].split(";") if x.strip()]
            rows.append(
                {
                    "query_id": row["query_id"].strip(),
                    "query": row["query"].strip(),
                    "relevant": relevant,
                }
            )
    return rows


def evaluate_method(
    engine,
    queries: List[dict],
    method: str,
    k: int = 10,
) -> pd.DataFrame:
    records = []
    for q in queries:
        results = engine.search(q["query"], top_k=k, method=method, with_snippet=False)
        retrieved = [r.doc_id for r in results]
        relevant = set(q["relevant"])
        records.append(
            {
                "query_id": q["query_id"],
                "query": q["query"],
                "method": method,
                "k": k,
                "relevant_count": len(relevant),
                "retrieved_count": len(retrieved),
                "hits": len(set(retrieved) & relevant),
                f"precision@{k}": precision_at_k(retrieved, relevant, k),
                f"recall@{k}": recall_at_k(retrieved, relevant, k),
                f"f1@{k}": f1_at_k(retrieved, relevant, k),
                f"ndcg@{k}": ndcg_at_k(retrieved, relevant, k),
                "first_relevant_rank": first_relevant_rank(retrieved, relevant),
                "top_k_ids": ";".join(retrieved),
            }
        )
    return pd.DataFrame(records)


def evaluate_all(
    engine,
    queries_path: str | Path = QUERIES,
    out_dir: str | Path = EVAL_DIR,
    k: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluasi TF-IDF dan BM25, simpan detail/ringkasan/perbandingan ranking."""
    queries = load_queries(queries_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = [evaluate_method(engine, queries, m, k=k) for m in ("tfidf", "bm25")]
    detail = pd.concat(frames, ignore_index=True)
    detail_path = out_dir / f"evaluation_detail@{k}.csv"
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    print(f"[evaluasi] detail disimpan ke {detail_path}")

    pcol, rcol, fcol, ncol = f"precision@{k}", f"recall@{k}", f"f1@{k}", f"ndcg@{k}"
    summary = (
        detail.groupby("method")[[pcol, rcol, fcol, ncol]]
        .mean()
        .reset_index()
        .rename(
            columns={
                pcol: f"P@{k}",
                rcol: f"R@{k}",
                fcol: f"F1@{k}",
                ncol: f"NDCG@{k}",
            }
        )
    )
    summary_path = out_dir / f"evaluation_summary@{k}.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[evaluasi] ringkasan disimpan ke {summary_path}")
    print("\n" + summary.round(4).to_string(index=False))

    comp_rows = []
    for q in queries:
        a = [r.doc_id for r in engine.search(q["query"], top_k=k, method="tfidf", with_snippet=False)]
        b = [r.doc_id for r in engine.search(q["query"], top_k=k, method="bm25", with_snippet=False)]
        common = set(a) & set(b)
        shifts = [abs(a.index(d) - b.index(d)) for d in common]
        comp_rows.append(
            {
                "query_id": q["query_id"],
                "query": q["query"],
                "overlap_tfidf_bm25": len(common),
                "max_rank_shift": max(shifts) if shifts else 0,
                "mean_rank_shift": round(sum(shifts) / len(shifts), 3) if shifts else 0.0,
                f"top{k}_tfidf": ";".join(a),
                f"top{k}_bm25": ";".join(b),
            }
        )
    comp = pd.DataFrame(comp_rows)
    comp_path = out_dir / f"ranking_comparison@{k}.csv"
    comp.to_csv(comp_path, index=False, encoding="utf-8-sig")
    print(f"[evaluasi] perbandingan ranking disimpan ke {comp_path}")
    print(
        "\nRata-rata overlap Top-k: "
        f"{comp['overlap_tfidf_bm25'].mean():.2f}/{k}, "
        f"rata-rata pergeseran: {comp['mean_rank_shift'].mean():.2f}"
    )
    return detail, summary, comp


if __name__ == "__main__":
    try:
        from .search_engine import SearchEngine
    except ImportError:
        from search_engine import SearchEngine  # type: ignore

    engine = SearchEngine(
        BASE / "data" / "dataset_crawling_ir.csv",
        index_path=BASE / "index" / "inverted_index.json",
    )
    for cutoff in (5, 10):
        print("\n" + "=" * 70)
        print(f"CUTOFF k={cutoff}")
        evaluate_all(engine, QUERIES, EVAL_DIR, k=cutoff)
