"""Mesin pencari terpadu Tugas 3.

Menyatukan:
- TF-IDF + cosine (klasik, dari Tugas 2),
- BM25 (klasik, dari Tugas 2),
- Semantic Search (Sentence Transformers + cosine similarity),
- Hybrid Search (RRF: BM25 + Semantic).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

try:
    from .bm25 import BM25Retriever
    from .hybrid_search import rrf_search
    from .preprocessing import load_preprocessed
    from .search_engine import SearchEngine
    from .semantic_search import DEFAULT_MODEL, SemanticSearch
except ImportError:  # saat dijalankan sebagai skrip dari src/
    from bm25 import BM25Retriever  # type: ignore
    from hybrid_search import rrf_search  # type: ignore
    from preprocessing import load_preprocessed  # type: ignore
    from search_engine import SearchEngine  # type: ignore
    from semantic_search import DEFAULT_MODEL, SemanticSearch  # type: ignore

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "dataset_crawling_ir.csv"
PREP = BASE / "data" / "dataset_preprocessed.csv"
INDEX = BASE / "index" / "inverted_index.json"
EMBED_DIR = BASE / "index" / "semantic_e5_small"

VALID_METHODS = ("tfidf", "bm25", "semantic", "hybrid")


@dataclass
class ModernSearchResult:
    rank: int
    doc_id: str
    title: str
    url: str
    score: Optional[float]
    snippet: str
    method: str
    details: Dict = field(default_factory=dict)


class ModernSearchEngine:
    def __init__(
        self,
        dataset_path: str | Path = DATA,
        preprocessed_path: str | Path = PREP,
        index_path: str | Path = INDEX,
        embed_dir: str | Path = EMBED_DIR,
        model_name: str = DEFAULT_MODEL,
        k1: float = 1.2,
        b: float = 0.75,
        force_rebuild: bool = False,
        device: Optional[str] = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.preprocessed_path = Path(preprocessed_path)
        self.index_path = Path(index_path)
        self.embed_dir = Path(embed_dir)
        self.model_name = model_name
        self.k1 = k1
        self.b = b

        if self.preprocessed_path.exists() and not force_rebuild:
            self.df = load_preprocessed(self.preprocessed_path)
        else:
            # Bangun dari awal lewat pipeline Tugas 2
            from .preprocessing import (
                load_and_clean_dataset,
                preprocess_dataframe,
                save_preprocessed,
            )

            raw = load_and_clean_dataset(self.dataset_path)
            self.df = preprocess_dataframe(raw, save_cache=True)
            save_preprocessed(self.df, self.preprocessed_path)

        # Engine klasik Tugas 2 (TF-IDF, BM25, Boolean, snippet)
        self.engine = SearchEngine(
            self.dataset_path,
            index_path=self.index_path,
            k1=k1,
            b=b,
            preprocessed_df=self.df,
        )
        self.bm25_default = self.engine.bm25
        self.tfidf = self.engine.tfidf
        self.docs = self.df.set_index(self.df["doc_id"].astype(str))[
            ["title", "url", "content", "crawl_date"]
        ].to_dict("index")

        # Semantic Search
        self.semantic = SemanticSearch(
            self.df,
            model_name=model_name,
            embed_dir=self.embed_dir,
            force_rebuild=force_rebuild,
            device=device,
        )

    # ------------------------------------------------------------------
    def _meta(self, doc_id: str) -> dict:
        row = self.docs.get(doc_id, {})
        return {
            "title": str(row.get("title", "")),
            "url": str(row.get("url", "")),
            "content": str(row.get("content", "")),
            "crawl_date": str(row.get("crawl_date", "")),
        }

    def _snippet(self, content: str, query_terms: List[str], max_len: int = 280) -> str:
        snippet = SearchEngine._best_snippet(content, query_terms, max_len=max_len)
        return re.sub(r"\s+", " ", snippet).strip()

    def _result(
        self,
        rank: int,
        doc_id: str,
        score: Optional[float],
        method: str,
        query_terms: List[str],
        with_snippet: bool,
        details: Optional[dict] = None,
    ) -> ModernSearchResult:
        meta = self._meta(doc_id)
        snippet = (
            self._snippet(meta["content"], query_terms) if with_snippet else ""
        )
        return ModernSearchResult(
            rank=rank,
            doc_id=doc_id,
            title=meta["title"],
            url=meta["url"],
            score=score,
            snippet=snippet,
            method=method,
            details=details or {},
        )

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        method: str = "semantic",
        top_k: int = 10,
        with_snippet: bool = True,
        k1: Optional[float] = None,
        b: Optional[float] = None,
        rrf_k: int = 60,
    ) -> List[ModernSearchResult]:
        method = method.lower().strip()
        if method not in VALID_METHODS:
            raise ValueError(f"method harus salah satu dari {VALID_METHODS}")
        if top_k <= 0:
            return []

        query = str(query).strip()
        if not query:
            return []

        query_tokens = self.engine.preprocess_query(query)
        raw_query_terms = [
            t for t in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(t) >= 2
        ]

        if method == "tfidf":
            ranked = self.tfidf.search(query_tokens, top_k=top_k)
            return [
                self._result(
                    rank, doc_id, float(score), "tfidf", query_tokens or raw_query_terms,
                    with_snippet,
                )
                for rank, (doc_id, score) in enumerate(ranked, start=1)
            ]

        if method == "bm25":
            retriever = self.bm25_default
            if (k1 is not None and abs(k1 - self.k1) > 1e-9) or (
                b is not None and abs(b - self.b) > 1e-9
            ):
                retriever = BM25Retriever(
                    self.engine.index,
                    k1=self.k1 if k1 is None else k1,
                    b=self.b if b is None else b,
                )
            ranked = retriever.search(query_tokens, top_k=top_k)
            return [
                self._result(
                    rank, doc_id, float(score), "bm25", query_tokens or raw_query_terms,
                    with_snippet,
                )
                for rank, (doc_id, score) in enumerate(ranked, start=1)
            ]

        if method == "semantic":
            ranked = self.semantic.search(query, top_k=top_k)
            return [
                self._result(
                    rank, doc_id, float(score), "semantic",
                    query_tokens or raw_query_terms, with_snippet,
                )
                for rank, (doc_id, score) in enumerate(ranked, start=1)
            ]

        # hybrid: BM25 + Semantic -> RRF
        bm25_all = self.bm25_default.search(query_tokens, top_k=self.engine.index.N)
        semantic_all = self.semantic.search(query, top_k=self.engine.index.N)
        fused = rrf_search(bm25_all, semantic_all, top_k=top_k, k=rrf_k)
        results: List[ModernSearchResult] = []
        for item in fused:
            details = {
                "rrf_score": item["rrf_score"],
                "bm25_rank": item["bm25_rank"],
                "semantic_rank": item["semantic_rank"],
                "bm25_score": item["bm25_score"],
                "semantic_score": item["semantic_score"],
                "rrf_k": rrf_k,
            }
            results.append(
                self._result(
                    item["rank"], item["doc_id"], float(item["rrf_score"]),
                    "hybrid", query_tokens or raw_query_terms, with_snippet,
                    details=details,
                )
            )
        return results

    # ------------------------------------------------------------------
    def format_results(self, results: List[ModernSearchResult], query: str = "") -> str:
        if not results:
            return f"Tidak ada dokumen yang cocok untuk query: '{query}'."
        method = results[0].method
        lines = [
            f"Hasil pencarian untuk: '{query}' | metode={method} | {len(results)} dokumen",
            "=" * 78,
        ]
        for r in results:
            score = f"{r.score:.4f}" if r.score is not None else "-"
            lines.append(f"#{r.rank} [{r.doc_id}] skor={score}")
            lines.append(f"   Judul : {r.title}")
            lines.append(f"   URL   : {r.url}")
            if r.details and r.method == "hybrid":
                d = r.details
                lines.append(
                    "   RRR   : "
                    f"RRF={d['rrf_score']:.5f} | BM25 rank={d['bm25_rank']} "
                    f"skor={d['bm25_score']} | Semantic rank={d['semantic_rank']} "
                    f"cos={d['semantic_score']:.4f}"
                )
            if r.snippet:
                lines.append(f"   Cuplik: {r.snippet}")
            lines.append("")
        return "\n".join(lines)


if __name__ == "__main__":
    import sys

    engine = ModernSearchEngine()
    query = " ".join(sys.argv[1:]) or "bantuan pemerintah untuk membeli rumah pertama"
    for m in VALID_METHODS:
        print(engine.format_results(engine.search(query, method=m, top_k=5), query))
        print()
