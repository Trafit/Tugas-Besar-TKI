"""Semantic Search berbasis Sentence Transformers.

Model default: intfloat/multilingual-e5-small (384 dimensi, multibahasa).
- Dokumen diubah menjadi embedding dengan prefix ``passage: ``.
- Query diubah menjadi embedding dengan prefix ``query: ``.
- Kemiripan dihitung dengan cosine similarity (embedding dinormalisasi L2,
  sehingga dot product == cosine similarity).

Embedding dokumen disimpan ke ``index/semantic_embeddings.npy`` beserta
metadata agar pencarian berikutnya tidak perlu meng-encode ulang.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_EMBED_DIR = BASE / "index" / "semantic_e5_small"

# Prefix wajib untuk model E5 (lihat model card intfloat/multilingual-e5-small)
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class SemanticSearch:
    """Retriever semantic: encode dokumen dan query ke ruang vektor yang sama."""

    def __init__(
        self,
        df: pd.DataFrame,
        model_name: str = DEFAULT_MODEL,
        embed_dir: str | Path = DEFAULT_EMBED_DIR,
        device: Optional[str] = None,
        max_seq_length: int = 512,
        batch_size: int = 32,
        normalize: bool = True,
        force_rebuild: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.doc_ids: List[str] = self.df["doc_id"].astype(str).tolist()
        self.model_name = model_name
        self.embed_dir = Path(embed_dir)
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device
        self._model = None
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.metadata: Dict = {}

        self.passages = self._build_passages()
        self._load_or_build(force_rebuild=force_rebuild)

    # ------------------------------------------------------------------
    # Teks dokumen
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_text(text: str) -> str:
        return " ".join(str(text).split())

    def _build_passages(self) -> List[str]:
        """Gabungkan judul + isi dokumen lalu beri prefix ``passage: ``."""
        passages = []
        for _, row in self.df.iterrows():
            title = self._clean_text(row.get("title", ""))
            content = self._clean_text(row.get("content", ""))
            passages.append(f"{PASSAGE_PREFIX}{title}. {content}".strip())
        return passages

    # ------------------------------------------------------------------
    # Model & embedding
    # ------------------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.max_seq_length = self.max_seq_length
        return self._model

    def _embed_paths(self) -> Tuple[Path, Path, Path]:
        return (
            self.embed_dir / "doc_embeddings.npy",
            self.embed_dir / "doc_ids.json",
            self.embed_dir / "metadata.json",
        )

    def _cache_is_valid(self) -> bool:
        emb_path, ids_path, meta_path = self._embed_paths()
        if not (emb_path.exists() and ids_path.exists() and meta_path.exists()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ids = json.loads(ids_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return (
            meta.get("model_name") == self.model_name
            and meta.get("max_seq_length") == self.max_seq_length
            and meta.get("normalize") == self.normalize
            and ids == self.doc_ids
        )

    def _count_token_stats(self) -> Dict[str, float]:
        """Statistik panjang token (untuk laporan keterbatasan truncation)."""
        tokenizer = self.model.tokenizer
        lengths = []
        for text in self.passages:
            # add_special_tokens diabaikan agar mendekati panjang aktual
            lengths.append(len(tokenizer.encode(text, add_special_tokens=False)))
        arr = np.asarray(lengths)
        return {
            "tokens_min": int(arr.min()),
            "tokens_max": int(arr.max()),
            "tokens_mean": round(float(arr.mean()), 2),
            "tokens_median": float(np.median(arr)),
            "docs_exceeding_max_seq_length": int((arr > self.max_seq_length).sum()),
            "total_docs": int(len(arr)),
        }

    def _load_cache(self) -> None:
        emb_path, ids_path, meta_path = self._embed_paths()
        self.embeddings = np.load(emb_path).astype(np.float32)
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"[semantic] embedding dimuat dari cache: {self.embeddings.shape} "
            f"({self.model_name})"
        )

    def build_embeddings(self, save: bool = True) -> np.ndarray:
        """Encode seluruh dokumen menjadi embedding ternormalisasi."""
        import time

        start = time.time()
        print(
            f"[semantic] meng-encode {len(self.passages)} dokumen dengan "
            f"{self.model_name} (batch_size={self.batch_size}, "
            f"max_seq_length={self.max_seq_length})..."
        )
        emb = self.model.encode(
            self.passages,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        ).astype(np.float32)
        elapsed = round(time.time() - start, 2)
        print(f"[semantic] selesai dalam {elapsed:.1f} detik, shape={emb.shape}")

        self.embeddings = emb
        self.metadata = {
            "model_name": self.model_name,
            "embedding_dim": int(emb.shape[1]),
            "num_docs": int(emb.shape[0]),
            "max_seq_length": self.max_seq_length,
            "batch_size": self.batch_size,
            "normalize": self.normalize,
            "query_prefix": QUERY_PREFIX,
            "passage_prefix": PASSAGE_PREFIX,
            "encode_seconds": elapsed,
            "token_stats": self._count_token_stats(),
            "sentence_transformers_version": self._st_version(),
            "torch_version": self._torch_version(),
            "transformers_version": self._transformers_version(),
        }
        if save:
            self.save()
        return emb

    @staticmethod
    def _st_version() -> str:
        try:
            import sentence_transformers

            return sentence_transformers.__version__
        except Exception:
            return "unknown"

    @staticmethod
    def _torch_version() -> str:
        try:
            import torch

            return torch.__version__
        except Exception:
            return "unknown"

    @staticmethod
    def _transformers_version() -> str:
        try:
            import transformers

            return transformers.__version__
        except Exception:
            return "unknown"

    def _load_or_build(self, force_rebuild: bool = False) -> None:
        if not force_rebuild and self._cache_is_valid():
            self._load_cache()
        else:
            self.build_embeddings(save=True)

    def save(self) -> None:
        self.embed_dir.mkdir(parents=True, exist_ok=True)
        emb_path, ids_path, meta_path = self._embed_paths()
        np.save(emb_path, self.embeddings)
        ids_path.write_text(
            json.dumps(self.doc_ids, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        meta_path.write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[semantic] embedding & metadata disimpan ke {self.embed_dir}")

    # ------------------------------------------------------------------
    # Query & pencarian
    # ------------------------------------------------------------------
    def encode_query(self, query: str) -> np.ndarray:
        vec = self.model.encode(
            [f"{QUERY_PREFIX}{query.strip()}"],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return vec[0].astype(np.float32)

    def score_all(self, query: str) -> Dict[str, float]:
        """Hitung cosine similarity query terhadap semua dokumen."""
        if self.embeddings.size == 0:
            raise RuntimeError("Embedding belum dibangun.")
        q = self.encode_query(query)
        # embedding sudah L2-normalized -> dot product = cosine similarity
        scores = self.embeddings @ q
        return {doc_id: float(score) for doc_id, score in zip(self.doc_ids, scores)}

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Kembalikan daftar (doc_id, cosine_similarity) terurut menurun."""
        scores = self.score_all(query)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:top_k]

    def info(self) -> Dict:
        meta = dict(self.metadata)
        meta["device"] = str(getattr(self.model, "device", "unknown"))
        return meta


def load_semantic_search(
    preprocessed_csv: str | Path,
    model_name: str = DEFAULT_MODEL,
    embed_dir: str | Path = DEFAULT_EMBED_DIR,
    force_rebuild: bool = False,
) -> SemanticSearch:
    df = pd.read_csv(preprocessed_csv, encoding="utf-8-sig")
    return SemanticSearch(
        df,
        model_name=model_name,
        embed_dir=embed_dir,
        force_rebuild=force_rebuild,
    )


if __name__ == "__main__":
    import sys

    base = Path(__file__).resolve().parent.parent
    sem = load_semantic_search(base / "data" / "dataset_preprocessed.csv")
    query = " ".join(sys.argv[1:]) or "bantuan pemerintah untuk membeli rumah pertama"
    print(f"Query: {query!r}")
    for rank, (doc_id, score) in enumerate(sem.search(query, top_k=5), start=1):
        row = sem.df.loc[sem.df["doc_id"].astype(str) == doc_id].iloc[0]
        print(f"{rank}. {doc_id} cosine={score:.4f} | {row['title'][:90]}")
