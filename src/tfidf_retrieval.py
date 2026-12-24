"""Tahap 3 & 4 - TF-IDF, Vector Space Model, dan cosine similarity.

Rumus yang digunakan:
    tf_sublinear(t, d) = 1 + ln(tf(t, d))       jika tf > 0, selain itu 0
    idf(t)             = ln((N + 1) / (df(t) + 1)) + 1     (smooth IDF)
    w(t, d)            = tf_sublinear(t, d) * idf(t)
    d_hat              = w / ||w||_2                        (L2 normalization)
    cosine(q, d)       = q_hat . d_hat                      (dot product vektor ternormalisasi)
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


class TFIDFRetriever:
    def __init__(self, index: InvertedIndex, sublinear_tf: bool = True) -> None:
        self.index = index
        self.sublinear_tf = sublinear_tf
        self.idf: Dict[str, float] = {
            term: math.log((index.N + 1) / (df + 1)) + 1.0
            for term, df in index.df.items()
        }
        self.doc_vectors: Dict[str, Dict[str, float]] = {}
        self.doc_norms: Dict[str, float] = {}
        self._build_doc_vectors()

    # ------------------------------------------------------------------
    def _tf_weight(self, tf: int) -> float:
        if tf <= 0:
            return 0.0
        return 1.0 + math.log(tf) if self.sublinear_tf else float(tf)

    def _build_doc_vectors(self) -> None:
        raw: Dict[str, Dict[str, float]] = {doc: {} for doc in self.index.all_doc_ids()}
        for term, postings in self.index.index.items():
            idf = self.idf.get(term, 0.0)
            for doc_id, tf in postings.items():
                raw[doc_id][term] = self._tf_weight(tf) * idf

        for doc_id, vec in raw.items():
            norm = math.sqrt(sum(w * w for w in vec.values()))
            self.doc_norms[doc_id] = norm
            self.doc_vectors[doc_id] = (
                {t: w / norm for t, w in vec.items()} if norm > 0 else {}
            )

    def _query_vector(self, query_terms: List[str]) -> Dict[str, float]:
        tf: Dict[str, int] = {}
        for term in query_terms:
            tf[term] = tf.get(term, 0) + 1
        vec = {
            term: self._tf_weight(count) * self.idf.get(term, 0.0)
            for term, count in tf.items()
            if term in self.index.index
        }
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm == 0:
            return {}
        return {t: w / norm for t, w in vec.items()}

    # ------------------------------------------------------------------
    def score(self, query_terms: List[str]) -> Dict[str, float]:
        q_vec = self._query_vector(query_terms)
        if not q_vec:
            return {}
        candidates = self.index.candidate_docs(list(q_vec.keys()))
        scores: Dict[str, float] = {}
        for doc_id in candidates:
            d_vec = self.doc_vectors.get(doc_id, {})
            scores[doc_id] = sum(w * d_vec.get(t, 0.0) for t, w in q_vec.items())
        return scores

    def search(self, query_terms: List[str], top_k: int = 10) -> List[Tuple[str, float]]:
        scores = self.score(query_terms)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:top_k]

    # ------------------------------------------------------------------
    def explain(self, term: str, doc_id: str) -> Dict[str, float]:
        tf = self.index.tf(term, doc_id)
        df = self.index.document_frequency(term)
        idf = self.idf.get(term, 0.0)
        tfw = self._tf_weight(tf)
        raw_weight = tfw * idf
        norm = self.doc_norms.get(doc_id, 0.0)
        return {
            "term": term,
            "doc_id": doc_id,
            "tf": tf,
            "df": df,
            "N": self.index.N,
            "idf": idf,
            "tf_weight": tfw,
            "tfidf_raw": raw_weight,
            "doc_vector_norm": norm,
            "tfidf_normalized": (raw_weight / norm) if norm else 0.0,
        }


if __name__ == "__main__":
    try:
        from .preprocessing import preprocess_text
    except ImportError:
        from preprocessing import preprocess_text  # type: ignore

    index = InvertedIndex.load_json(INDEX)
    retriever = TFIDFRetriever(index)
    query = " ".join(sys.argv[1:]) or "rumah subsidi"
    terms = preprocess_text(query)
    print(f"Query: {query!r} -> token: {terms}")
    for rank, (doc_id, score) in enumerate(retriever.search(terms, top_k=5), start=1):
        title = index.doc_meta.get(doc_id, {}).get("title", "")
        print(f"{rank}. {doc_id} cosine={score:.4f} {title[:80]}")
