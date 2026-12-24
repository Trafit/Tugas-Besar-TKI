"""Hybrid Search: Reciprocal Rank Fusion (RRF) BM25 + Semantic Search.

RRF(d) = sum_i 1 / (k + rank_i(d))

dengan:
- rank_i(d) = posisi dokumen d pada daftar hasil metode ke-i (mulai dari 1),
- k          = konstanta peredam (default 60, mengikuti Cormack et al., 2009),
- metode     = BM25 (lexical) dan Semantic Search (embedding + cosine).

RRF hanya membutuhkan urutan (rank), bukan skor mentah, sehingga skor BM25
yang tidak terbatas dan cosine similarity [0, 1] dapat digabung tanpa
normalisasi skor.
"""
from __future__ import annotations

from typing import Dict, List, Tuple


def reciprocal_rank_fusion(
    rankings: List[List[Tuple[str, float]]],
    k: int = 60,
) -> List[Tuple[str, float, List[int]]]:
    """Gabungkan beberapa ranking dengan RRF.

    Parameters
    ----------
    rankings : list of [(doc_id, score), ...] yang sudah terurut dari rank 1.
    k : konstanta RRF (default 60).

    Returns
    -------
    list of (doc_id, rrf_score, ranks_per_method) terurut menurun.
    """
    fused: Dict[str, float] = {}
    ranks: Dict[str, List[int]] = {}
    for method_idx, ranking in enumerate(rankings):
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
            if doc_id not in ranks:
                ranks[doc_id] = [0] * len(rankings)
            ranks[doc_id][method_idx] = rank
    ordered = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
    return [(doc_id, score, ranks[doc_id]) for doc_id, score in ordered]


def rrf_search(
    bm25_ranking: List[Tuple[str, float]],
    semantic_ranking: List[Tuple[str, float]],
    top_k: int = 10,
    k: int = 60,
) -> List[dict]:
    """Kembalikan Top-k hasil hybrid lengkap dengan rincian peringkat."""
    fused = reciprocal_rank_fusion([bm25_ranking, semantic_ranking], k=k)
    bm25_scores = dict(bm25_ranking)
    semantic_scores = dict(semantic_ranking)
    results = []
    for rank, (doc_id, rrf_score, ranks) in enumerate(fused[:top_k], start=1):
        results.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "rrf_score": rrf_score,
                "bm25_rank": ranks[0] or None,
                "semantic_rank": ranks[1] or None,
                "bm25_score": bm25_scores.get(doc_id),
                "semantic_score": semantic_scores.get(doc_id),
            }
        )
    return results
