"""Tahap 2 - Pembangunan inverted index dan penyimpanan ke JSON.

Struktur dasar:
    term -> postings list {doc_id: term_frequency}

Selain postings, disimpan juga:
- doc_lengths : panjang dokumen (jumlah token) untuk BM25,
- df          : document frequency setiap term,
- doc_meta    : metadata dokumen (title, url, crawl_date).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
PREP = BASE / "data" / "dataset_preprocessed.csv"
INDEX = BASE / "index" / "inverted_index.json"


class InvertedIndex:
    def __init__(self) -> None:
        self.index: Dict[str, Dict[str, int]] = {}
        self.df: Dict[str, int] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.doc_meta: Dict[str, dict] = {}
        self.N: int = 0

    # ------------------------------------------------------------------
    def build(self, df: pd.DataFrame, tokens_col: str = "tokens") -> "InvertedIndex":
        """Bangun inverted index dari DataFrame yang memiliki kolom tokens."""
        index: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.doc_lengths = {}
        self.doc_meta = {}

        for _, row in df.iterrows():
            doc_id = str(row["doc_id"])
            tokens = list(row[tokens_col])
            self.doc_lengths[doc_id] = len(tokens)
            self.doc_meta[doc_id] = {
                "title": str(row["title"]),
                "url": str(row["url"]),
                "crawl_date": str(row.get("crawl_date", "")),
            }
            for term in tokens:
                index[term][doc_id] += 1

        self.index = {t: dict(postings) for t, postings in index.items()}
        self.df = {t: len(postings) for t, postings in self.index.items()}
        self.N = len(self.doc_lengths)
        print(
            f"[indexing] {self.N} dokumen, {len(self.index)} term unik, "
            f"rata-rata panjang={sum(self.doc_lengths.values()) / max(self.N, 1):.2f} token"
        )
        return self

    # ------------------------------------------------------------------
    def postings(self, term: str) -> Dict[str, int]:
        return self.index.get(term, {})

    def tf(self, term: str, doc_id: str) -> int:
        return self.index.get(term, {}).get(doc_id, 0)

    def document_frequency(self, term: str) -> int:
        return self.df.get(term, 0)

    def candidate_docs(self, terms: List[str]) -> Set[str]:
        docs: Set[str] = set()
        for term in terms:
            docs.update(self.index.get(term, {}).keys())
        return docs

    def all_doc_ids(self) -> List[str]:
        return list(self.doc_lengths.keys())

    # ------------------------------------------------------------------
    def save_json(self, path: str | Path = INDEX) -> Path:
        payload = {
            "N": self.N,
            "index": self.index,
            "df": self.df,
            "doc_lengths": self.doc_lengths,
            "doc_meta": self.doc_meta,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        print(f"[indexing] index disimpan ke {path}")
        return path

    @classmethod
    def load_json(cls, path: str | Path = INDEX) -> "InvertedIndex":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls()
        obj.N = payload["N"]
        obj.index = payload["index"]
        obj.df = payload["df"]
        obj.doc_lengths = payload["doc_lengths"]
        obj.doc_meta = payload["doc_meta"]
        print(f"[indexing] index dimuat dari {path} (N={obj.N})")
        return obj

    # ------------------------------------------------------------------
    def show_sample(self, terms: List[str], top: int = 8) -> None:
        print(f"{'TERM':<14} {'DF':>4}  POSTINGS (doc_id:tf)")
        for term in terms:
            postings = self.postings(term)
            shown = list(postings.items())[:top]
            pretty = ", ".join(f"{d}:{tf}" for d, tf in shown)
            if len(postings) > top:
                pretty += ", ..."
            print(f"{term:<14} {self.document_frequency(term):>4}  [{pretty}]")


if __name__ == "__main__":
    try:
        from .preprocessing import load_preprocessed
    except ImportError:  # saat dijalankan sebagai skrip: python src/indexing.py
        from preprocessing import load_preprocessed  # type: ignore

    df = load_preprocessed(PREP)
    index = InvertedIndex().build(df)
    index.save_json(INDEX)
    index.show_sample(["rumah", "subsidi", "rusun", "ikn", "hotel", "tanah"])
