"""Tahap 6 - Mesin pencari sederhana yang menyatukan seluruh komponen.

Alur: query -> prapemrosesan -> kandidat dari index -> skoring (TF-IDF+cosine
atau BM25) -> ranking -> Top-k -> tampilan (judul, URL, skor, snippet).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "dataset_crawling_ir.csv"
INDEX = BASE / "index" / "inverted_index.json"

try:
    from .preprocessing import (
        load_and_clean_dataset,
        preprocess_dataframe,
        preprocess_text,
    )
    from .indexing import InvertedIndex
    from .tfidf_retrieval import TFIDFRetriever
    from .bm25 import BM25Retriever
    from .boolean_retrieval import BooleanRetriever
except ImportError:  # saat dijalankan sebagai skrip: python src/search_engine.py
    from preprocessing import (  # type: ignore
        load_and_clean_dataset,
        preprocess_dataframe,
        preprocess_text,
    )
    from indexing import InvertedIndex  # type: ignore
    from tfidf_retrieval import TFIDFRetriever  # type: ignore
    from bm25 import BM25Retriever  # type: ignore
    from boolean_retrieval import BooleanRetriever  # type: ignore


@dataclass
class SearchResult:
    rank: int
    doc_id: str
    title: str
    url: str
    score: Optional[float]
    snippet: str


class SearchEngine:
    def __init__(
        self,
        dataset_path: str | Path,
        index_path: str | Path | None = None,
        k1: float = 1.2,
        b: float = 0.75,
        preprocessed_df: pd.DataFrame | None = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        if preprocessed_df is not None:
            self.df = preprocessed_df.copy().reset_index(drop=True)
        else:
            self.df = preprocess_dataframe(load_and_clean_dataset(self.dataset_path))

        self.doc_lookup: Dict[str, dict] = {
            str(r["doc_id"]): {
                "title": str(r["title"]),
                "url": str(r["url"]),
                "content": str(r["content"]),
                "crawl_date": str(r.get("crawl_date", "")),
            }
            for _, r in self.df.iterrows()
        }

        if index_path and Path(index_path).exists():
            self.index = InvertedIndex.load_json(index_path)
        else:
            self.index = InvertedIndex().build(self.df)
            if index_path:
                self.index.save_json(index_path)

        self.tfidf = TFIDFRetriever(self.index)
        self.bm25 = BM25Retriever(self.index, k1=k1, b=b)
        self.boolean = BooleanRetriever(self.index)

    # ------------------------------------------------------------------
    def preprocess_query(self, query: str) -> List[str]:
        return preprocess_text(query)

    @staticmethod
    def _best_snippet(content: str, query_tokens: List[str], max_len: int = 240) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", content.strip())
        best, best_score = "", -1
        qset = set(query_tokens)
        for sent in sentences:
            if len(sent) < 20:
                continue
            score = len(qset & set(preprocess_text(sent)))
            if score > best_score:
                best, best_score = sent, score
        snippet = best if best else content.strip()
        snippet = re.sub(r"\s+", " ", snippet).strip()
        if len(snippet) > max_len:
            snippet = snippet[:max_len].rsplit(" ", 1)[0] + "..."
        return snippet

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 10,
        method: str = "tfidf",
        with_snippet: bool = True,
    ) -> List[SearchResult]:
        method = method.lower()
        query_tokens = self.preprocess_query(query)
        if not query_tokens:
            return []

        if method == "boolean":
            ranked = [(d, None) for d in sorted(self.boolean.search(query))][:top_k]
        elif method == "bm25":
            ranked = self.bm25.search(query_tokens, top_k=top_k)
        elif method == "tfidf":
            ranked = self.tfidf.search(query_tokens, top_k=top_k)
        else:
            raise ValueError("method harus 'tfidf', 'bm25', atau 'boolean'")

        results: List[SearchResult] = []
        for i, (doc_id, score) in enumerate(ranked, start=1):
            meta = self.doc_lookup.get(doc_id, {})
            snippet = (
                self._best_snippet(meta.get("content", ""), query_tokens)
                if with_snippet
                else ""
            )
            results.append(
                SearchResult(
                    rank=i,
                    doc_id=doc_id,
                    title=meta.get("title", ""),
                    url=meta.get("url", ""),
                    score=score,
                    snippet=snippet,
                )
            )
        return results

    def format_results(self, results: List[SearchResult], query: str = "") -> str:
        if not results:
            return f"Tidak ada dokumen yang cocok untuk query: '{query}'."
        lines = [f"Hasil pencarian untuk: '{query}' ({len(results)} dokumen)", "=" * 70]
        for r in results:
            score = f"{r.score:.4f}" if r.score is not None else "-"
            lines.append(f"#{r.rank} [{r.doc_id}] skor={score}")
            lines.append(f"   Judul : {r.title}")
            lines.append(f"   URL   : {r.url}")
            if r.snippet:
                lines.append(f"   Cuplik: {r.snippet}")
            lines.append("")
        return "\n".join(lines)


if __name__ == "__main__":
    engine = SearchEngine(DATA, index_path=INDEX)
    print("Mesin pencari properti & tata kota. Ketik 'exit' untuk keluar.")
    while True:
        query = input("\nQuery> ").strip()
        if query.lower() in {"exit", "quit", "q"}:
            break
        method = input("Metode [tfidf/bm25/boolean] (default tfidf): ").strip() or "tfidf"
        try:
            top_k = int(input("Top-k (default 10): ").strip() or "10")
        except ValueError:
            top_k = 10
        print(engine.format_results(engine.search(query, top_k=top_k, method=method), query))
