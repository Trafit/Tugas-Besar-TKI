"""Tahap 1 - Prapemrosesan teks dan pemuatan dataset.

Modul ini menangani:
- pemuatan dataset Tugas 1,
- pembersihan nilai kosong dan deduplikasi URL/judul,
- case folding, pembersihan noise, tokenisasi,
- stopword removal dan stemming Sastrawi,
- penyimpanan dataset terprapemrosesan,
- cache stemming agar reproduksi cepat.

Contoh pemakaian:
    from src.preprocessing import load_and_clean_dataset, preprocess_dataframe
    df = preprocess_dataframe(load_and_clean_dataset("data/dataset_crawling_ir.csv"))
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ---------------------------------------------------------------------------
# Path default (root proyek = folder induk dari src/)
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "dataset_crawling_ir.csv"
PREP = BASE / "data" / "dataset_preprocessed.csv"
STEM_CACHE = BASE / "index" / "stem_cache.json"

# ---------------------------------------------------------------------------
# Stopword dan regex
# ---------------------------------------------------------------------------
_STOP_FACTORY = StopWordRemoverFactory()
STOPWORDS = set(_STOP_FACTORY.get_stop_words())

# Kata pembungkus berita yang tidak membawa makna topik.
EXTRA_STOPWORDS = {
    "kompas", "detik", "com", "www", "http", "https", "baca", "artikel",
    "foto", "ilustrasi", "editor", "reporter", "penulis", "selengkapnya",
    "simak", "lihat", "juga", "kata", "ujar", "menurut", "sebut", "dikutip",
    "tribun", "antara", "republika", "cnbc",
}
STOPWORDS |= EXTRA_STOPWORDS

MIN_TOKEN_LEN = 3
_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<[^>]+>")
_EMAIL = re.compile(r"\S+@\S+")
_NUMERIC = re.compile(r"^\d+$")

# ---------------------------------------------------------------------------
# Stemmer dan cache persisten
# ---------------------------------------------------------------------------
STEMMER = StemmerFactory().create_stemmer()
_STEM_CACHE: Dict[str, str] = {}
_STEM_CACHE_PATH: Path = STEM_CACHE


def configure_stem_cache(path: str | Path) -> None:
    """Ubah lokasi cache stemming."""
    global _STEM_CACHE_PATH
    _STEM_CACHE_PATH = Path(path)


def _load_stem_cache() -> None:
    global _STEM_CACHE
    if _STEM_CACHE or not _STEM_CACHE_PATH.exists():
        return
    try:
        with open(_STEM_CACHE_PATH, "r", encoding="utf-8") as f:
            _STEM_CACHE = json.load(f)
    except Exception:
        _STEM_CACHE = {}


def save_stem_cache() -> None:
    """Simpan cache stemming ke disk."""
    if not _STEM_CACHE:
        return
    _STEM_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_STEM_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(_STEM_CACHE, f, ensure_ascii=False)
    print(f"[preprocessing] cache stemming disimpan ({len(_STEM_CACHE)} entri)")


def stem_one(token: str) -> str:
    """Stem satu token dengan cache."""
    _load_stem_cache()
    cached = _STEM_CACHE.get(token)
    if cached is not None:
        return cached
    result = STEMMER.stem(token)
    _STEM_CACHE[token] = result
    return result


# ---------------------------------------------------------------------------
# Pemuatan data dan deduplikasi
# ---------------------------------------------------------------------------
def normalize_url(url: str) -> str:
    """Hilangkan query string / fragment agar URL duplikat terdeteksi."""
    if not isinstance(url, str):
        return ""
    url = url.strip()
    url = re.split(r"[?#]", url, maxsplit=1)[0]
    url = url.replace("http://", "https://")
    return url.rstrip("/").lower()


def normalize_title(title: str) -> str:
    return _WS.sub(" ", str(title).lower()).strip()


def load_and_clean_dataset(path: str | Path) -> pd.DataFrame:
    """Muat dataset Tugas 1, buang baris kosong dan dokumen duplikat."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"doc_id", "title", "url", "content", "crawl_date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    before = len(df)
    df = df.dropna(subset=["title", "url", "content"]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["content"] = df["content"].astype(str).str.strip()
    df = df[(df["title"] != "") & (df["content"] != "")]

    df["_url_norm"] = df["url"].map(normalize_url)
    df["_title_norm"] = df["title"].map(normalize_title)
    df = df.drop_duplicates(subset=["_url_norm"], keep="first")
    df = df.drop_duplicates(subset=["_title_norm"], keep="first")
    df = df.drop(columns=["_url_norm", "_title_norm"]).reset_index(drop=True)

    print(f"[preprocessing] dataset awal={before}, setelah dibersihkan={len(df)}")
    return df


# ---------------------------------------------------------------------------
# Pipeline teks
# ---------------------------------------------------------------------------
def case_fold(text: str) -> str:
    return str(text).lower()


def remove_noise(text: str) -> str:
    """Hapus HTML, URL, email, dan normalisasi karakter non-alfanumerik."""
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = text.replace("&amp;", " ").replace("&nbsp;", " ")
    text = _NON_ALNUM.sub(" ", text)
    return _WS.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    return [t for t in text.split() if t]


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    return [t for t in tokens if t not in STOPWORDS and not _NUMERIC.match(t)]


def raw_tokens(text: str) -> List[str]:
    """Case fold + normalisasi + tokenisasi + stopword removal."""
    text = case_fold(text)
    text = remove_noise(text)
    tokens = remove_stopwords(tokenize(text))
    return [t for t in tokens if len(t) >= MIN_TOKEN_LEN]


def stem_tokens(tokens: Iterable[str]) -> List[str]:
    return [stem_one(t) for t in tokens]


def preprocess_text(text: str) -> List[str]:
    """Pipeline lengkap teks -> daftar token siap index."""
    return stem_tokens(raw_tokens(text))


def preprocess_dataframe(
    df: pd.DataFrame,
    save_cache: bool = True,
) -> pd.DataFrame:
    """Tambahkan kolom `tokens` dan `processed_text` pada dataset."""
    df = df.copy()
    indexed_text = df["title"].astype(str) + " " + df["content"].astype(str)
    df["tokens"] = indexed_text.map(preprocess_text)

    empty = df["tokens"].map(len) == 0
    if empty.any():
        print(f"[preprocessing] membuang {int(empty.sum())} dokumen tanpa token")
        df = df[~empty].reset_index(drop=True)

    df["processed_text"] = df["tokens"].map(lambda ts: " ".join(ts))
    if save_cache:
        save_stem_cache()
    print(f"[preprocessing] selesai. dokumen siap index={len(df)}")
    return df


def save_preprocessed(df: pd.DataFrame, path: str | Path = PREP) -> Path:
    """Simpan dataset terprapemrosesan ke CSV."""
    out = df.copy()
    out["tokens_count"] = out["tokens"].map(len)
    cols = ["doc_id", "title", "url", "content", "processed_text", "tokens_count", "crawl_date"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[preprocessing] dataset disimpan ke {path} ({len(out)} dokumen)")
    return path


def load_preprocessed(path: str | Path = PREP) -> pd.DataFrame:
    """Muat dataset terprapemrosesan dan ubah processed_text menjadi list token."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["tokens"] = df["processed_text"].fillna("").str.split()
    return df


def demo_preprocessing(text: str) -> None:
    """Cetak contoh teks sebelum/sesudah untuk laporan."""
    print("TEXT ASLI   :", text[:220], "...")
    print("CASE FOLD   :", case_fold(text)[:220], "...")
    print("NOISE CLEAN :", remove_noise(case_fold(text))[:220], "...")
    print("TOKENS      :", tokenize(remove_noise(case_fold(text)))[:25], "...")
    print("TOKENS FINAL:", preprocess_text(text)[:25], "...")


if __name__ == "__main__":
    raw = load_and_clean_dataset(DATA)
    demo_preprocessing(raw.iloc[0]["content"])
    df = preprocess_dataframe(raw)
    save_preprocessed(df)
