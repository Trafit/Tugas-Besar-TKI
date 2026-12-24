"""Evaluasi Tugas 3: TF-IDF, BM25, Semantic Search, dan Hybrid RRF.

Metrik (cutoff k konsisten):
    Precision@k = |Relevan ∩ Top-k| / k
    Recall@k    = |Relevan ∩ Top-k| / |Relevan|
    F1@k        = 2 * P@k * R@k / (P@k + R@k)
    NDCG@k      = DCG@k / IDCG@k  (relevansi biner)
    MRR@k       = rerata 1/rank_relevan_pertama (0 jika tidak ada di Top-k)
    MAP@k       = rerata AP@k, AP@k = (1/|Relevan|) * sum_{i=1..k} P@i * rel(i)
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

try:
    from .evaluation import (
        f1_at_k,
        first_relevant_rank,
        load_queries,
        ndcg_at_k,
        precision_at_k,
        recall_at_k,
    )
except ImportError:
    from evaluation import (  # type: ignore
        f1_at_k,
        first_relevant_rank,
        load_queries,
        ndcg_at_k,
        precision_at_k,
        recall_at_k,
    )

BASE = Path(__file__).resolve().parent.parent
QUERIES = BASE / "evaluation" / "queries.csv"
EVAL_DIR = BASE / "evaluation"
METHODS = ("tfidf", "bm25", "semantic", "hybrid")


def reciprocal_rank_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    rank = first_relevant_rank(retrieved[:k], relevant)
    return 1.0 / rank if rank else 0.0


def average_precision_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for i, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def evaluate_method(
    engine,
    queries: List[dict],
    method: str,
    k: int = 10,
) -> pd.DataFrame:
    records = []
    for q in queries:
        results = engine.search(q["query"], method=method, top_k=k, with_snippet=False)
        retrieved = [r.doc_id for r in results]
        relevant = set(q["relevant"])
        hit_ids = [d for d in retrieved if d in relevant]
        records.append(
            {
                "query_id": q["query_id"],
                "query": q["query"],
                "method": method,
                "k": k,
                "relevant_count": len(relevant),
                "retrieved_count": len(retrieved),
                "hits": len(hit_ids),
                "hit_doc_ids": ";".join(hit_ids),
                "missed_doc_ids": ";".join(sorted(relevant - set(retrieved))),
                f"precision@{k}": precision_at_k(retrieved, relevant, k),
                f"recall@{k}": recall_at_k(retrieved, relevant, k),
                f"f1@{k}": f1_at_k(retrieved, relevant, k),
                f"ndcg@{k}": ndcg_at_k(retrieved, relevant, k),
                f"mrr@{k}": reciprocal_rank_at_k(retrieved, relevant, k),
                f"map@{k}": average_precision_at_k(retrieved, relevant, k),
                "first_relevant_rank": first_relevant_rank(retrieved, relevant),
                "top_k_ids": ";".join(retrieved),
            }
        )
    return pd.DataFrame(records)


def summarize(detail: pd.DataFrame, k: int) -> pd.DataFrame:
    cols = {
        f"precision@{k}": f"P@{k}",
        f"recall@{k}": f"R@{k}",
        f"f1@{k}": f"F1@{k}",
        f"ndcg@{k}": f"NDCG@{k}",
        f"mrr@{k}": f"MRR@{k}",
        f"map@{k}": f"MAP@{k}",
    }
    present = {src: dst for src, dst in cols.items() if src in detail.columns}
    summary = (
        detail.groupby("method", sort=False)[list(present)]
        .mean()
        .rename(columns=present)
        .reset_index()
    )
    summary.insert(1, "K", k)
    summary["queries"] = detail.groupby("method", sort=False).size().values
    return summary


def evaluate_all(
    engine,
    queries_path: str | Path = QUERIES,
    out_dir: str | Path = EVAL_DIR,
    ks: Tuple[int, ...] = (5, 10),
    methods: Tuple[str, ...] = METHODS,
) -> Dict[str, pd.DataFrame]:
    queries = load_queries(queries_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, pd.DataFrame] = {}
    all_summaries = []

    for k in ks:
        frames = [evaluate_method(engine, queries, m, k=k) for m in methods]
        detail = pd.concat(frames, ignore_index=True)
        detail_path = out_dir / f"evaluation_detail@{k}.csv"
        detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
        print(f"[evaluasi] detail k={k} disimpan ke {detail_path}")

        summary = summarize(detail, k)
        all_summaries.append(summary)
        summary_path = out_dir / f"evaluation_summary@{k}.csv"
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"[evaluasi] ringkasan k={k} disimpan ke {summary_path}")
        print("\n" + summary.round(4).to_string(index=False))

        # Perbandingan ranking Top-k per query
        comp_rows = []
        for q in queries:
            row = {
                "query_id": q["query_id"],
                "query": q["query"],
                "relevant_count": len(q["relevant"]),
            }
            lists = {}
            for m in methods:
                results = engine.search(
                    q["query"], method=m, top_k=k, with_snippet=False
                )
                ids = [r.doc_id for r in results]
                lists[m] = ids
                row[f"top{k}_{m}"] = ";".join(ids)
                row[f"hits@{k}_{m}"] = len(set(ids) & set(q["relevant"]))
            for a, b in (("bm25", "semantic"), ("semantic", "hybrid"), ("bm25", "hybrid")):
                common = set(lists[a]) & set(lists[b])
                row[f"overlap_{a}_{b}"] = len(common)
                shifts = [abs(lists[a].index(d) - lists[b].index(d)) for d in common]
                row[f"rank_shift_{a}_{b}"] = (
                    round(sum(shifts) / len(shifts), 3) if shifts else 0.0
                )
            comp_rows.append(row)
        comp = pd.DataFrame(comp_rows)
        comp_path = out_dir / f"ranking_comparison@{k}.csv"
        comp.to_csv(comp_path, index=False, encoding="utf-8-sig")
        print(f"[evaluasi] perbandingan ranking k={k} disimpan ke {comp_path}")
        outputs[f"detail@{k}"] = detail
        outputs[f"summary@{k}"] = summary
        outputs[f"ranking@{k}"] = comp

    all_summary = pd.concat(all_summaries, ignore_index=True)
    all_summary_path = out_dir / "evaluation_summary_all.csv"
    all_summary.to_csv(all_summary_path, index=False, encoding="utf-8-sig")
    outputs["summary_all"] = all_summary

    # Ringkasan perbandingan rata-rata overlap
    for k in ks:
        comp = outputs[f"ranking@{k}"]
        print(
            f"\nRata-rata overlap Top-{k} (k={k}): "
            + ", ".join(
                f"{a}-{b}={comp[f'overlap_{a}_{b}'].mean():.2f}"
                for a, b in (("bm25", "semantic"), ("semantic", "hybrid"), ("bm25", "hybrid"))
            )
        )
    return outputs


if __name__ == "__main__":
    from modern_engine import ModernSearchEngine  # type: ignore

    engine = ModernSearchEngine()
    evaluate_all(engine)
