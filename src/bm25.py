"""Tahap 5 - Implementasi BM25 (Okapi BM25).

Rumus:
    idf(t)  = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(q,d) = sum_t idf(t) *
                 ( tf(t,d) * (k1 + 1) ) /
                 ( tf(t,d) + k1 * (1 - b + b * dl(d) / avgdl) )

dengan k1 = 1.2 dan b = 0.75 (nilai standar). Parameter ini mengatur
saturasi term frequency (k1) dan normalisasi panjang dokumen (b).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

BASE = Path(__file__).resolve().parent.parent
INDEX = BASE / "index" / "inverted_index.json"

try:
    from .indexing import InvertedIndex
except ImportError:  # saat dijalankan sebagai skrip
    from indexing import InvertedIndex  # type: ignore


class BM25Retriever:
    def __init__(self, index: InvertedIndex, k1: float = 1.2, b: float = 0.75) -> None:
        self.index = index
        self.k1 = k1
        self.b = b
        self.N = index.N
        self.doc_lengths = index.doc_lengths
        self.avgdl = sum(index.doc_lengths.values()) / max(self.N, 1)
        self.idf: Dict[str, float] = {
            term: math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            for term, df in index.df.items()
        }

    # ------------------------------------------------------------------
    def _term_score(self, term: str, doc_id: str) -> float:
        tf = self.index.tf(term, doc_id)
        if tf == 0:
            return 0.0
        dl = self.doc_lengths.get(doc_id, 0)
        idf = self.idf.get(term, 0.0)
        denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        return idf * (tf * (self.k1 + 1)) / denom

    def score(self, query_terms: List[str]) -> Dict[str, float]:
        candidates = self.index.candidate_docs(query_terms)
        scores: Dict[str, float] = {}
        for doc_id in candidates:
            scores[doc_id] = sum(self._term_score(t, doc_id) for t in query_terms)
        return scores

    def search(self, query_terms: List[str], top_k: int = 10) -> List[Tuple[str, float]]:
        scores = self.score(query_terms)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:top_k]

    # ------------------------------------------------------------------
    def explain(self, term: str, doc_id: str) -> Dict[str, float]:
        tf = self.index.tf(term, doc_id)
        df = self.index.document_frequency(term)
        dl = self.doc_lengths.get(doc_id, 0)
        idf = self.idf.get(term, 0.0)
        denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl) if tf else 0.0
        contribution = (idf * (tf * (self.k1 + 1)) / denom) if denom else 0.0
        return {
            "term": term,
            "doc_id": doc_id,
            "tf": tf,
            "df": df,
            "idf": idf,
            "doc_length": dl,
            "avgdl": self.avgdl,
            "k1": self.k1,
            "b": self.b,
            "contribution": contribution,
        }


if __name__ == "__main__":
    try:
        from .preprocessing import preprocess_text
    except ImportError:
        from preprocessing import preprocess_text  # type: ignore

    index = InvertedIndex.load_json(INDEX)
    retriever = BM25Retriever(index)
    query = " ".join(sys.argv[1:]) or "rumah subsidi"
    terms = preprocess_text(query)
    print(f"Query: {query!r} -> token: {terms}")
    for rank, (doc_id, score) in enumerate(retriever.search(terms, top_k=5), start=1):
        title = index.doc_meta.get(doc_id, {}).get("title", "")
        print(f"{rank}. {doc_id} bm25={score:.4f} {title[:80]}")
