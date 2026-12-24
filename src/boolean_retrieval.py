"""Boolean Retrieval (pelengkap / nilai tambah).

Mendukung ekspresi sederhana: term, AND, OR, NOT (huruf besar),
dengan prioritas NOT > AND > OR. Contoh: `rumah AND subsidi OR rusun`.

Fungsi utama juga tersedia terpisah (AND/OR/NOT set) untuk dipakai langsung.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Set

BASE = Path(__file__).resolve().parent.parent
INDEX = BASE / "index" / "inverted_index.json"

try:
    from .indexing import InvertedIndex
except ImportError:  # saat dijalankan sebagai skrip
    from indexing import InvertedIndex  # type: ignore


class BooleanRetriever:
    def __init__(self, index: InvertedIndex) -> None:
        self.index = index

    # ---- operasi set dasar ------------------------------------------
    def docs_with(self, term: str) -> Set[str]:
        return set(self.index.postings(term).keys())

    def all_docs(self) -> Set[str]:
        return set(self.index.all_doc_ids())

    def and_query(self, terms: List[str]) -> Set[str]:
        if not terms:
            return set()
        result = self.docs_with(terms[0])
        for t in terms[1:]:
            result &= self.docs_with(t)
        return result

    def or_query(self, terms: List[str]) -> Set[str]:
        result: Set[str] = set()
        for t in terms:
            result |= self.docs_with(t)
        return result

    def not_query(self, term: str) -> Set[str]:
        return self.all_docs() - self.docs_with(term)

    # ---- parser ekspresi --------------------------------------------
    def search(self, expression: str) -> Set[str]:
        raw = expression.replace("(", " ( ").replace(")", " ) ").split()
        tokens = []
        for t in raw:
            tokens.append(t.upper() if t.upper() in {"AND", "OR", "NOT"} else t)
        if not tokens:
            return set()
        self._tokens = tokens
        self._pos = 0
        return self._parse_or()

    def _peek(self) -> str:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else ""

    def _next(self) -> str:
        tok = self._peek()
        self._pos += 1
        return tok

    def _parse_or(self) -> Set[str]:
        result = self._parse_and()
        while self._peek() == "OR":
            self._next()
            result |= self._parse_and()
        return result

    def _parse_and(self) -> Set[str]:
        result = self._parse_not()
        while self._peek() == "AND":
            self._next()
            result &= self._parse_not()
        return result

    def _parse_not(self) -> Set[str]:
        if self._peek() == "NOT":
            self._next()
            return self.all_docs() - self._parse_not()
        return self._parse_primary()

    def _parse_primary(self) -> Set[str]:
        tok = self._next()
        if tok == "(":
            result = self._parse_or()
            if self._peek() == ")":
                self._next()
            return result
        return self.docs_with(tok.lower())


if __name__ == "__main__":
    index = InvertedIndex.load_json(INDEX)
    retriever = BooleanRetriever(index)
    query = " ".join(sys.argv[1:]) or "rumah AND subsidi AND NOT apartemen"
    ids = sorted(retriever.search(query))
    print(f"Query: {query!r} -> {len(ids)} dokumen")
    print(", ".join(ids[:20]))
