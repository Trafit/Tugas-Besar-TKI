"""Prototipe Tugas 3 - Semantic & Hybrid Search Properti/Tata Kota (Streamlit).

Tampilan dashboard editorial "Temu Properti":
- Hero + panel pencarian dengan metode Semantic, Hybrid RRF, BM25, TF-IDF
- Perbandingan empat metode berdampingan
- Halaman Cara Kerja dengan visual IDF, BM25, Semantic, dan RRF
- Halaman Evaluasi dengan scoreboard P@K, R@K, F1@K, NDCG@K, MRR@K, MAP@K

Jalankan dari root proyek:
    streamlit run app.py
"""
from __future__ import annotations

import html
import math
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from src.modern_engine import ModernSearchEngine

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "dataset_crawling_ir.csv"
PREP = BASE / "data" / "dataset_preprocessed.csv"
INDEX = BASE / "index" / "inverted_index.json"
EMBED_DIR = BASE / "index" / "semantic_e5_small"
EVAL_DIR = BASE / "evaluation"
CSS_PATH = BASE / "src" / "dashboard.css"

METHOD_LABELS = {
    "semantic": "Semantic Search",
    "hybrid": "Hybrid RRF",
    "bm25": "BM25",
    "tfidf": "TF-IDF",
}
METHOD_DESC = {
    "semantic": "Embedding E5 + cosine similarity",
    "hybrid": "Fusi peringkat BM25 + Semantic",
    "bm25": "Okapi BM25 + saturasi frekuensi",
    "tfidf": "TF-IDF + cosine similarity",
}
METHOD_ICONS = {
    "semantic": "✦",
    "hybrid": "⇄",
    "bm25": "▥",
    "tfidf": "∑",
}
METHOD_COLORS = {
    "tfidf": "#2E7DA8",
    "bm25": "#22826A",
    "semantic": "#7252C7",
    "hybrid": "#E66B4E",
}
METHOD_SOFT = {
    "tfidf": "#E3F0F8",
    "bm25": "#E1F2EB",
    "semantic": "#EEE8F9",
    "hybrid": "#FBE8E2",
}
METHOD_ORDER = ("semantic", "hybrid", "bm25", "tfidf")
COMPARE_ORDER = ("tfidf", "bm25", "semantic", "hybrid")

EXAMPLES = [
    ("Bantuan rumah pertama", "bantuan pemerintah agar masyarakat berpenghasilan rendah bisa memiliki tempat tinggal"),
    ("Pemindahan IKN", "pemindahan ibu kota negara ke Kalimantan"),
    ("Tol antarkota", "jalan bebas hambatan yang mempercepat konektivitas antarkota"),
    ("Revitalisasi Blok M", "penataan ulang kawasan pertokoan di Jakarta Selatan"),
    ("Rumah subsidi", "rumah subsidi"),
    ("Harga rumah", "harga rumah"),
]

PAGES = (
    ("search", "Cari"),
    ("compare", "Bandingkan"),
    ("how", "Cara Kerja"),
    ("eval", "Evaluasi"),
)

st.set_page_config(
    page_title="Temu Properti · Semantic & Hybrid Search",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Menyiapkan mesin pencari — pertama kali bisa beberapa saat...")
def get_engine() -> ModernSearchEngine:
    return ModernSearchEngine(
        dataset_path=DATA,
        preprocessed_path=PREP,
        index_path=INDEX,
        embed_dir=EMBED_DIR,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def load_css() -> None:
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def domain_of(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else (host or "sumber")
    except Exception:
        return "sumber"


def _set_page(page: str) -> None:
    st.session_state["page"] = page


def _set_method(method: str) -> None:
    st.session_state["method"] = method


def _set_topk(k: int) -> None:
    st.session_state["top_k"] = k


def _quick_query(query: str) -> None:
    st.session_state["search_input"] = query
    st.session_state["active_query"] = query


def _submit_search() -> None:
    st.session_state["active_query"] = str(
        st.session_state.get("search_input", "")
    ).strip()


def _set_compare_k(k: int) -> None:
    st.session_state["compare_k"] = k


def _set_eval_set(name: str) -> None:
    st.session_state["eval_set"] = name


def _set_eval_k(k: int) -> None:
    st.session_state["eval_k"] = k


def _init_state() -> None:
    defaults = {
        "page": "search",
        "method": "semantic",
        "top_k": 5,
        "k1": 1.2,
        "b": 0.75,
        "rrf_k": 60,
        "search_input": "",
        "active_query": "",
        "eval_set": "keyword",
        "eval_k": 5,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# Static artwork & HTML fragments
# ---------------------------------------------------------------------------
BRAND_HTML = """
<div class="brand">
  <div class="brand-mark">
    
  </div>
  <div>
    <div class="brand-name">temu<span>properti</span></div>
    <div class="brand-sub">TKI · Tugas 3</div>
  </div>
</div>
"""

HERO_ART_HTML = '<div class="hero-illustration" role="img" aria-label="Ilustrasi kota, rumah, dan kaca pembesar"></div>'


def hero_html() -> str:
    return f"""
<section class="hero">
  <div class="hero-copy">
    <div class="hero-eyebrow"><span class="pulse"></span> Tugas 3 · Modern Information Retrieval</div>
    <h1>Temukan <em>makna</em> di balik berita properti &amp; tata kota.</h1>
    <p class="hero-sub">
      Satu koleksi, empat cara mencari. Bandingkan pencarian leksikal TF-IDF dan BM25
      dengan Semantic Search berbasis embedding E5, lalu lihat bagaimana Hybrid RRF
      mempertemukan keduanya.
    </p>
    <div class="hero-stats">
      <div class="hero-stat"><strong>110</strong><span>dokumen unik</span></div>
      <div class="hero-stat"><strong>4</strong><span>metode pencarian</span></div>
      <div class="hero-stat"><strong>384</strong><span>dimensi embedding</span></div>
      <div class="hero-stat"><strong>30</strong><span>query evaluasi</span></div>
    </div>
  </div>
  <div class="hero-art">
    {HERO_ART_HTML}
    <div class="float-chip fc-1"><span class="chip-dot" style="background:#7252C7"></span> Semantic · cosine 0.842</div>
    <div class="float-chip fc-2"><span class="chip-dot" style="background:#E66B4E"></span> Hybrid RRF · Top-5</div>
    <div class="float-chip fc-3"><span class="chip-dot" style="background:#22826A"></span> 110 dokumen · siap dijelajahi</div>
  </div>
</section>
"""


# ---------------------------------------------------------------------------
# Navigation & landing
# ---------------------------------------------------------------------------
def render_topbar() -> None:
    with st.container(key="topbar"):
        cols = st.columns([3.45, 1.0, 1.25, 1.25, 1.05], vertical_alignment="center")
        with cols[0]:
            st.html(BRAND_HTML)
        for col, (page, label) in zip(cols[1:], PAGES):
            with col:
                st.button(
                    label,
                    key=f"nav_{page}",
                    type="primary" if st.session_state.get("page") == page else "secondary",
                    use_container_width=True,
                    on_click=_set_page,
                    args=(page,),
                )


def _feature_grid_html(engine: ModernSearchEngine) -> str:
    total_docs = len(engine.df)
    cards = [
        ("tfidf", "Leksikal klasik", "TF-IDF", "Kata yang jarang muncul di koleksi mendapat bobot lebih besar. Cocok saat query dan dokumen berbagi kata yang sama.", "TF(t,d) × IDF(t) → cosine"),
        ("bm25", "Leksikal adaptif", "BM25", "Mencocokkan kata dengan saturasi frekuensi dan normalisasi panjang dokumen, sehingga artikel panjang tidak mendominasi.", "Σ IDF(t) · tf·(k1+1) / (tf + k1·…)"),
        ("semantic", "Embedding E5", "Semantic", "Query dan dokumen dipetakan ke ruang vektor 384 dimensi. Kemiripan makna diukur dengan cosine similarity.", "passage:/query: → E5 → cosine"),
        ("hybrid", "Fusi peringkat", "Hybrid RRF", "Menggabungkan peringkat BM25 dan Semantic tanpa menyamakan skor mentahnya. Dokumen yang konsisten di atas akan naik.", "RRF(d) = Σ 1 / (k + rank_i(d))"),
    ]
    parts = []
    for key, tag, title, desc, formula in cards:
        color = METHOD_COLORS[key]
        parts.append(
            f"""
            <article class="feature-card" style="--mc:{color}">
              <div class="feature-icon">{METHOD_ICONS[key]}</div>
              <div class="feature-tag">{esc(tag)}</div>
              <h4>{esc(title)}</h4>
              <p>{esc(desc)}</p>
              <div class="feature-formula">{esc(formula)}</div>
            </article>
            """
        )
    return f"""
    <div class="section-block">
      <div class="section-title">
        <div>
          <div class="section-kicker">Empat sudut pandang</div>
          <h2>Satu koleksi, empat cara menemukan jawaban.</h2>
          <p>Setiap metode membaca koleksi {total_docs} dokumen dengan logika yang berbeda. Pilih metode di atas untuk melihat perbedaannya pada hasil yang nyata.</p>
        </div>
      </div>
      <div class="feature-grid">{''.join(parts)}</div>
    </div>
    """


def render_landing(engine: ModernSearchEngine) -> None:
    st.html(
        """
        <div class="section-mini-head">
          <strong>Belum tahu mau mencari apa?</strong>
          <span>Coba salah satu pertanyaan berikut</span>
        </div>
        """
    )
    with st.container(key="quick_row"):
        for row_idx in range(2):
            cols = st.columns(3)
            for col, idx in zip(cols, range(row_idx * 3, row_idx * 3 + 3)):
                label, query = EXAMPLES[idx]
                with col:
                    st.button(
                        f"↗  {label}",
                        key=f"quick_{idx}",
                        on_click=_quick_query,
                        args=(query,),
                        use_container_width=True,
                    )

    st.html(_feature_grid_html(engine))

    with st.container(key="eval_teaser"):
        cols = st.columns([5.4, 1.15], vertical_alignment="center")
        with cols[0]:
            st.html(
                """
                <div class="teaser-copy">
                  <div class="teaser-icon">◎</div>
                  <div>
                    <h4>Diuji pada 30 query, bukan hanya kesan visual.</h4>
                    <p>15 query kata kunci Tugas 2 + 15 parafrase bahasa alami · 6 metrik · K=5 dan K=10 · ground truth biner manual.</p>
                  </div>
                </div>
                """
            )
        with cols[1]:
            st.button(
                "Buka evaluasi",
                key="cta_eval",
                type="primary",
                use_container_width=True,
                on_click=_set_page,
                args=("eval",),
            )


# ---------------------------------------------------------------------------
# Search page
# ---------------------------------------------------------------------------
def render_search_panel() -> None:
    with st.container(key="search_shell"):
        with st.form(key="search_form", border=False, clear_on_submit=False):
            c1, c2 = st.columns([6.6, 1.35], vertical_alignment="bottom")
            with c1:
                st.text_input(
                    "Query pencarian",
                    key="search_input",
                    placeholder="Tulis kata kunci atau kalimat biasa…",
                    label_visibility="collapsed",
                )
            with c2:
                st.form_submit_button(
                    "Cari dokumen",
                    use_container_width=True,
                    on_click=_submit_search,
                )

        with st.container(key="method_row"):
            cols = st.columns([0.85, 1.08, 1.16, 0.92, 1.0], vertical_alignment="center")
            with cols[0]:
                st.html('<div class="control-label">Metode</div>')
            for col, method in zip(cols[1:], METHOD_ORDER):
                with col:
                    st.button(
                        f"{METHOD_ICONS[method]} {METHOD_LABELS[method]}",
                        key=f"method_{method}",
                        type="primary" if st.session_state.get("method") == method else "secondary",
                        use_container_width=True,
                        on_click=_set_method,
                        args=(method,),
                    )

        with st.container(key="topk_row"):
            cols = st.columns([0.85, 0.82, 0.82, 0.82, 2.0, 1.42], vertical_alignment="center")
            with cols[0]:
                st.html('<div class="control-label">Jumlah hasil</div>')
            for col, n in zip(cols[1:4], (5, 10, 15)):
                with col:
                    st.button(
                        f"{n} artikel",
                        key=f"topk_{n}",
                        type="primary" if st.session_state.get("top_k") == n else "secondary",
                        use_container_width=True,
                        on_click=_set_topk,
                        args=(n,),
                    )
            with cols[4]:
                st.html(
                    f'<div class="param-summary">k1 {st.session_state.get("k1", 1.2):.1f}'
                    f' · b {st.session_state.get("b", 0.75):.2f}'
                    f' · RRF k {st.session_state.get("rrf_k", 60)}</div>'
                )
            with cols[5]:
                with st.popover(
                    "Parameter lanjutan",
                    icon=":material/tune:",
                    use_container_width=True,
                    key="adv_params",
                ):
                    st.markdown("**Bobot BM25 & Hybrid**")
                    st.slider("k1 (BM25)", 0.5, 3.0, step=0.1, key="k1")
                    st.slider("b (BM25)", 0.0, 1.0, step=0.05, key="b")
                    st.slider("k (RRF)", 10, 100, step=5, key="rrf_k")
                    st.caption(
                        "k1 mengatur saturasi frekuensi kata, b menormalkan panjang "
                        "dokumen, dan k meredam dominasi peringkat teratas pada RRF."
                    )


def _score_display(method: str, score: float | None) -> str:
    if score is None:
        return "—"
    return f"{score:.5f}" if method == "hybrid" else f"{score:.4f}"


def _score_label(method: str) -> str:
    return {
        "semantic": "Cosine similarity",
        "hybrid": "Skor RRF",
        "bm25": "Skor BM25",
        "tfidf": "Skor TF-IDF",
    }[method]


def _result_cards_html(engine: ModernSearchEngine, results, method: str) -> str:
    if not results:
        return """
        <div class="empty-state">
          <strong>Tidak ada dokumen yang cocok.</strong>
          Coba gunakan kata kunci lain atau pindah ke metode pencarian yang berbeda.
        </div>
        """
    max_score = max((r.score or 0.0) for r in results) or 1.0
    cards = []
    color = METHOD_COLORS[method]
    soft = METHOD_SOFT[method]
    for r in results:
        score = r.score if r.score is not None else 0.0
        pct = max(2.0, min(100.0, (score / max_score) * 100.0)) if score > 0 else 0.0
        snippet = r.snippet or "Cuplikan tidak tersedia untuk dokumen ini."
        date = str(engine.docs.get(r.doc_id, {}).get("crawl_date", ""))[:10]
        hybrid_html = ""
        if method == "hybrid" and r.details:
            d = r.details
            bm25_rank = d.get("bm25_rank")
            sem_rank = d.get("semantic_rank")
            bm25_score = d.get("bm25_score")
            sem_score = d.get("semantic_score")
            hybrid_html = f"""
            <div class="hybrid-breakdown">
              <div><span>Peringkat BM25</span><strong>#{bm25_rank if bm25_rank else '—'}</strong>
                <small>{'skor ' + format(bm25_score, '.4f') if bm25_score is not None else 'di luar kandidat'}</small></div>
              <div><span>Peringkat Semantic</span><strong>#{sem_rank if sem_rank else '—'}</strong>
                <small>{'cosine ' + format(sem_score, '.4f') if sem_score is not None else 'di luar kandidat'}</small></div>
              <div><span>Fusi RRF (k={d.get('rrf_k', 60)})</span><strong>{d.get('rrf_score', score):.5f}</strong>
                <small>gabungan dua peringkat</small></div>
            </div>
            """
        cards.append(
            f"""
            <article class="result-card" style="--mc:{color}; --mc-soft:{soft}">
              <div class="result-rank"><small>RANK</small><strong>{r.rank:02d}</strong></div>
              <div class="result-main">
                <div class="result-top">
                  <span class="result-method-badge">{METHOD_ICONS[method]} {esc(METHOD_LABELS[method])}</span>
                  <span class="result-docid">{esc(r.doc_id)} · {esc(domain_of(r.url))}</span>
                </div>
                <a class="result-title" href="{esc(r.url)}" target="_blank" rel="noopener">
                  {esc(r.title)} <span class="arrow">↗</span>
                </a>
                <p class="result-snippet">{esc(snippet)}</p>
                {hybrid_html}
                <div class="result-footer">
                  <a class="source-link" href="{esc(r.url)}" target="_blank" rel="noopener">Buka sumber <span>↗</span></a>
                  <span class="result-date">{esc(date) if date else 'Hasil pencarian'}</span>
                </div>
              </div>
              <div class="result-score">
                <span class="score-label">{_score_label(method)}</span>
                <strong class="score-value">{_score_display(method, r.score)}</strong>
                <div class="score-track"><span style="width:{pct:.1f}%"></span></div>
              </div>
            </article>
            """
        )
    return f'<div class="result-list">{"".join(cards)}</div>'


def compact_hero_html() -> str:
    return """
<section class="compact-hero">
  <div class="compact-copy">
    <div class="hero-eyebrow"><span class="pulse"></span> Modern Information Retrieval</div>
    <h2>Menelusuri <em>110 dokumen</em> properti &amp; tata kota.</h2>
  </div>
  <div class="compact-methods">
    <span class="compact-chip"><i style="background:#7252C7"></i>Semantic E5</span>
    <span class="compact-chip"><i style="background:#E66B4E"></i>Hybrid RRF</span>
    <span class="compact-chip"><i style="background:#22826A"></i>BM25</span>
    <span class="compact-chip"><i style="background:#2E7DA8"></i>TF-IDF</span>
  </div>
</section>
"""


def page_search(engine: ModernSearchEngine) -> None:
    query = str(st.session_state.get("active_query", "")).strip()
    if query:
        st.html(compact_hero_html())
    else:
        st.html(hero_html())
    render_search_panel()

    if not query:
        render_landing(engine)
        return

    method = st.session_state.get("method", "semantic")
    top_k = int(st.session_state.get("top_k", 5))
    k1 = float(st.session_state.get("k1", 1.2))
    b = float(st.session_state.get("b", 0.75))
    rrf_k = int(st.session_state.get("rrf_k", 60))

    t0 = time.perf_counter()
    with st.spinner("Mencari dokumen paling relevan..."):
        results = engine.search(
            query,
            method=method,
            top_k=top_k,
            with_snippet=True,
            k1=k1,
            b=b,
            rrf_k=rrf_k,
        )
    elapsed = time.perf_counter() - t0

    color = METHOD_COLORS[method]
    st.html(
        f"""
        <div class="results-head">
          <div>
            <div class="eyebrow-line">Hasil pencarian</div>
            <h2>“{esc(query)}”</h2>
          </div>
          <div class="result-meta">
            <span class="meta-chip"><span class="dot" style="background:{color}"></span>{esc(METHOD_LABELS[method])}</span>
            <span class="meta-chip">{len(results)} dokumen teratas</span>
            <span class="meta-chip">{elapsed:.2f} detik</span>
          </div>
        </div>
        """
    )
    st.html(_result_cards_html(engine, results, method))


# ---------------------------------------------------------------------------
# Compare page
# ---------------------------------------------------------------------------
def _compare_summary_html(engine: ModernSearchEngine, res_by: dict, k: int) -> str:
    bm25_ids = [r.doc_id for r in res_by["bm25"]]
    sem_ids = [r.doc_id for r in res_by["semantic"]]
    overlap = len(set(bm25_ids) & set(sem_ids))
    all_freq = Counter(
        r.doc_id for m in COMPARE_ORDER for r in res_by[m]
    )
    shared = sum(1 for count in all_freq.values() if count >= 2)
    top_hybrid_id = res_by["hybrid"][0].doc_id if res_by["hybrid"] else "—"
    return f"""
    <div class="compare-summary">
      <div class="cs-card">
        <div><div class="cs-label">Overlap BM25 ↔ Semantic</div><div class="cs-value">{overlap}/{k}</div></div>
        <div class="cs-icon">↔</div>
      </div>
      <div class="cs-card">
        <div><div class="cs-label">Dokumen muncul di ≥2 metode</div><div class="cs-value">{shared}</div></div>
        <div class="cs-icon">◎</div>
      </div>
      <div class="cs-card">
        <div><div class="cs-label">Peringkat 1 Hybrid RRF</div><div class="cs-value">{esc(top_hybrid_id)}</div></div>
        <div class="cs-icon">⇄</div>
      </div>
    </div>
    """


def _compare_columns_html(res_by: dict, k: int) -> str:
    doc_freq = Counter(r.doc_id for m in COMPARE_ORDER for r in res_by[m])
    cols = []
    for method in COMPARE_ORDER:
        results = res_by[method]
        items = []
        for r in results:
            shared = doc_freq.get(r.doc_id, 1)
            badge = (
                f'<span class="shared-badge">×{shared} metode</span>'
                if shared >= 2
                else ""
            )
            title = r.title if len(r.title) <= 82 else r.title[:79].rstrip() + "…"
            items.append(
                f"""
                <div class="compare-item">
                  <span class="mini-rank">{r.rank}</span>
                  <div class="compare-item-body">
                    <div class="compare-item-title">{esc(title)}</div>
                    <div class="compare-item-meta">
                      <span>{esc(r.doc_id)}</span>
                      <span>· {_score_display(method, r.score)}</span>
                      {badge}
                    </div>
                  </div>
                </div>
                """
            )
        if not items:
            items.append('<div class="compare-empty">Tidak ada hasil untuk query ini.</div>')
        cols.append(
            f"""
            <section class="compare-col" style="--mc:{METHOD_COLORS[method]}">
              <div class="compare-col-head">
                <div class="compare-col-title">
                  <span class="m-dot"></span>{METHOD_ICONS[method]} {esc(METHOD_LABELS[method])}
                </div>
                <span class="compare-col-count">{len(results)}</span>
              </div>
              {''.join(items)}
            </section>
            """
        )
    return '<div class="compare-grid">' + "".join(cols) + "</div>"


def _hybrid_table_html(res_by: dict) -> str:
    rows = []
    for r in res_by["hybrid"]:
        d = r.details or {}
        bm25_rank = d.get("bm25_rank")
        sem_rank = d.get("semantic_rank")
        rows.append(
            f"""
            <tr>
              <td class="ht-rank">#{r.rank}</td>
              <td><span class="ht-docid">{esc(r.doc_id)}</span> <span class="ht-title">{esc(r.title[:88])}</span></td>
              <td class="ht-score">{r.score:.5f}</td>
              <td><span class="ht-rank-pill">{f'#{bm25_rank}' if bm25_rank else '—'}</span></td>
              <td><span class="ht-rank-pill">{f'#{sem_rank}' if sem_rank else '—'}</span></td>
            </tr>
            """
        )
    if not rows:
        return '<div class="empty-state"><strong>Tidak ada hasil Hybrid.</strong> Coba query lain.</div>'
    return f"""
    <div class="hybrid-table-wrap">
      <table class="hybrid-table">
        <thead>
          <tr>
            <th>Peringkat</th>
            <th>Dokumen</th>
            <th>Skor RRF</th>
            <th>Peringkat BM25</th>
            <th>Peringkat Semantic</th>
          </tr>
        </thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    """


def page_compare(engine: ModernSearchEngine) -> None:
    if "compare_query" not in st.session_state:
        st.session_state["compare_query"] = (
            st.session_state.get("active_query") or EXAMPLES[0][1]
        )

    st.html(
        """
        <div class="page-head">
          <div class="page-copy">
            <div class="page-eyebrow">Bandingkan metode</div>
            <h2>Adu empat cara membaca <em>satu pertanyaan.</em></h2>
            <p>Lihat dokumen mana yang naik di tiap metode, seberapa banyak irisan BM25 dan Semantic, lalu telusuri bagaimana RRF menyusun ulang peringkatnya.</p>
          </div>
          <div class="page-stat-card">
            <div class="ps-icon">⇄</div>
            <div><strong>4 metode</strong><span>dijalankan berdampingan</span></div>
          </div>
        </div>
        """
    )

    with st.container(key="compare_panel"):
        c1, c2 = st.columns([5.2, 2.0], vertical_alignment="bottom")
        with c1:
            st.text_input(
                "Query perbandingan",
                key="compare_query",
                placeholder="Tulis query yang ingin dibandingkan…",
            )
        with c2:
            st.slider(
                "Kedalaman Top-k",
                min_value=3,
                max_value=10,
                value=5,
                step=1,
                key="compare_k",
            )

    query = str(st.session_state.get("compare_query", "")).strip()
    if not query:
        st.html(
            '<div class="empty-state"><strong>Masukkan query terlebih dahulu.</strong>'
            "Kami akan menampilkan peringkat keempat metode secara berdampingan.</div>"
        )
        return

    k = int(st.session_state.get("compare_k", 5))
    k1 = float(st.session_state.get("k1", 1.2))
    b = float(st.session_state.get("b", 0.75))
    rrf_k = int(st.session_state.get("rrf_k", 60))
    with st.spinner("Menjalankan empat metode pada query yang sama..."):
        res_by = {
            method: engine.search(
                query,
                method=method,
                top_k=k,
                with_snippet=False,
                k1=k1,
                b=b,
                rrf_k=rrf_k,
            )
            for method in COMPARE_ORDER
        }

    st.html(_compare_summary_html(engine, res_by, k))
    st.html(_compare_columns_html(res_by, k))

    st.html(
        f"""
        <div class="section-block">
          <div class="section-title">
            <div>
              <div class="section-kicker">Fusi peringkat</div>
              <h3>Bagaimana RRF menyusun ulang peringkat?</h3>
              <p>Query: “{esc(query)}” · menampilkan {k} dokumen teratas.</p>
            </div>
            <span class="formula-pill">RRF(d) = Σ 1 / (k + rank_i(d))</span>
          </div>
          {_hybrid_table_html(res_by)}
          <div class="explain-note">
            <div class="note-icon">i</div>
            <p>
              RRF tidak menjumlahkan skor BM25 dan cosine secara langsung karena skalanya berbeda.
              Ia hanya memakai posisi peringkat: dokumen yang muncul di kedua daftar mengumpulkan
              dua kontribusi, sehingga posisinya cenderung naik ke atas.
            </p>
          </div>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# How it works page
# ---------------------------------------------------------------------------
def _get_how_demos(engine: ModernSearchEngine) -> tuple[dict, dict]:
    if "how_semantic_demo" not in st.session_state:
        q_sem = "penataan ulang kawasan pertokoan di Jakarta Selatan"
        res_sem = engine.search(q_sem, method="semantic", top_k=5, with_snippet=False)
        st.session_state["how_semantic_demo"] = {
            "query": q_sem,
            "items": [
                (r.rank, r.doc_id, r.title, float(r.score or 0.0))
                for r in res_sem
            ],
        }
        q_hyb = "kawasan pasar grosir tekstil di Jakarta Pusat"
        res_hyb = engine.search(q_hyb, method="hybrid", top_k=5, with_snippet=False)
        st.session_state["how_hybrid_demo"] = {
            "query": q_hyb,
            "items": [
                {
                    "rank": r.rank,
                    "doc_id": r.doc_id,
                    "title": r.title,
                    "score": float(r.score or 0.0),
                    "bm25_rank": (r.details or {}).get("bm25_rank"),
                    "sem_rank": (r.details or {}).get("semantic_rank"),
                }
                for r in res_hyb
            ],
        }
    return st.session_state["how_semantic_demo"], st.session_state["how_hybrid_demo"]


def _idf_card_html(engine: ModernSearchEngine) -> str:
    inv_df = engine.engine.index.df
    idf = engine.tfidf.idf
    terms = ["rusun", "tol", "ikn", "subsidi", "rumah"]
    max_idf = max(idf.get(t, 0.0) for t in terms) or 1.0
    rows = []
    for term in terms:
        value = float(idf.get(term, 0.0))
        count = int(inv_df.get(term, 0))
        width = max(8.0, value / max_idf * 100.0)
        rows.append(
            f"""
            <div class="idf-row">
              <div class="idf-label"><strong>{esc(term)}</strong><small>{count} artikel</small></div>
              <div class="idf-track"><span style="width:{width:.1f}%"></span></div>
              <div class="idf-val">{value:.2f}</div>
            </div>
            """
        )
    return f"""
    <article class="explain-card" style="--mc:{METHOD_COLORS['tfidf']}">
      <div class="explain-top"><span class="explain-index">01</span><span class="explain-tag">Leksikal · TF-IDF</span></div>
      <h3>Kata langka lebih berharga</h3>
      <p>TF-IDF memberi bobot besar pada kata yang jarang muncul di koleksi, lalu membandingkan arah vektor kata query dengan vektor dokumen. Kata yang muncul di hampir semua artikel, seperti “rumah”, tidak terlalu membedakan.</p>
      <div class="explain-visual">
        <div class="visual-caption"><span>Bobot IDF di koleksi ini</span><span>N = {engine.engine.index.N}</span></div>
        {''.join(rows)}
        <div class="formula-box">TF(t,d) × IDF(t) → normalisasi L2 → cosine similarity</div>
      </div>
      <div class="explain-foot">Semakin sedikit dokumen memuat sebuah kata, semakin tinggi nilai IDF-nya.</div>
    </article>
    """


def _bm25_card_html(engine: ModernSearchEngine) -> str:
    k1 = float(st.session_state.get("k1", 1.2))
    b = float(st.session_state.get("b", 0.75))
    avgdl = float(engine.bm25_default.avgdl)
    tf_values = [1, 2, 3, 5, 10]
    factors = []
    for tf in tf_values:
        denom = tf + k1 * (1 - b + b * 1.0)
        factors.append((tf * (k1 + 1)) / denom)
    ceiling = k1 + 1
    rows = []
    for tf, factor in zip(tf_values, factors):
        width = max(7.0, min(100.0, factor / ceiling * 100.0))
        rows.append(
            f"""
            <div class="bm-row">
              <span class="bm-key">{tf}× muncul</span>
              <div class="bm-track"><span style="width:{width:.1f}%"></span></div>
              <span class="bm-val">{factor:.2f}</span>
            </div>
            """
        )
    return f"""
    <article class="explain-card" style="--mc:{METHOD_COLORS['bm25']}">
      <div class="explain-top"><span class="explain-index">02</span><span class="explain-tag">Leksikal · BM25</span></div>
      <h3>Mengulang kata ada batasnya</h3>
      <p>BM25 juga mencocokkan kata, tetapi tambahan nilainya makin kecil setiap kata diulang. Panjang dokumen ikut dinormalkan agar artikel panjang tidak otomatis menang.</p>
      <div class="explain-visual">
        <div class="visual-caption"><span>Saturasi bobot · k1={k1:.1f} · b={b:.2f}</span><span>dl = avgdl</span></div>
        {''.join(rows)}
        <div class="formula-box">IDF(t) · tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))</div>
      </div>
      <div class="explain-foot">Rata-rata panjang dokumen koleksi ini: {avgdl:.1f} token hasil prapemrosesan.</div>
    </article>
    """


def _semantic_card_html(demo: dict) -> str:
    relevant = {"D88", "D92"}
    rows = []
    for rank, doc_id, title, score in demo["items"][:4]:
        is_rel = doc_id in relevant
        tag = '<span class="relevant-tag">relevan</span>' if is_rel else ""
        short_title = title if len(title) <= 56 else title[:53].rstrip() + "…"
        rows.append(
            f"""
            <div class="demo-row {'relevant' if is_rel else ''}">
              <span class="demo-rank">{rank}</span>
              <div class="demo-main">
                <div class="demo-title">{esc(short_title)}</div>
                <div class="demo-sub">{esc(doc_id)}{tag}</div>
              </div>
              <span class="demo-score">{score:.4f}</span>
            </div>
            """
        )
    return f"""
    <article class="explain-card" style="--mc:{METHOD_COLORS['semantic']}">
      <div class="explain-top"><span class="explain-index">03</span><span class="explain-tag">Semantic · E5</span></div>
      <h3>Makna tinggal di ruang vektor</h3>
      <p>Query dan dokumen diubah menjadi vektor 384 dimensi dengan prefix <b>query:</b> dan <b>passage:</b>. Cosine similarity mengukur seberapa dekat arah kedua vektor—tanpa harus berbagi kata yang persis sama.</p>
      <div class="explain-visual dark-visual">
        <div class="visual-caption"><span>Contoh: semantic menemukan Blok M</span><span>Top-4</span></div>
        <div class="demo-query">“{esc(demo['query'])}”</div>
        {''.join(rows)}
        <div class="formula-box">cos(q,d) = (q · d) / (‖q‖ ‖d‖)</div>
      </div>
      <div class="explain-foot">Query tidak menyebut “Blok M”, tetapi D88 dan D92 tetap terangkat karena kedekatan makna.</div>
    </article>
    """


def _hybrid_card_html(demo: dict) -> str:
    highlight_ids = {"D91", "D77"}
    rows = []
    for item in demo["items"][:5]:
        bm25_rank = item["bm25_rank"]
        sem_rank = item["sem_rank"]
        cls = ' class="highlight"' if item["doc_id"] in highlight_ids else ""
        rows.append(
            f"""
            <tr{cls}>
              <td>{esc(item['doc_id'])}</td>
              <td>{f'#{bm25_rank}' if bm25_rank else '—'}</td>
              <td>{f'#{sem_rank}' if sem_rank else '—'}</td>
              <td>#{item['rank']} · {item['score']:.5f}</td>
            </tr>
            """
        )
    return f"""
    <article class="explain-card" style="--mc:{METHOD_COLORS['hybrid']}">
      <div class="explain-top"><span class="explain-index">04</span><span class="explain-tag">Fusi · Hybrid RRF</span></div>
      <h3>Dua peringkat, satu fusi</h3>
      <p>Hybrid Search menggabungkan peringkat BM25 dan Semantic. Dokumen yang konsisten berada di atas pada kedua daftar akan melonjak; dokumen yang kuat di salah satu daftar tetap punya peluang.</p>
      <div class="explain-visual">
        <div class="visual-caption"><span>Contoh fusi RRF · {esc(demo['query'][:32])}…</span><span>k = {st.session_state.get('rrf_k', 60)}</span></div>
        <table class="rrf-mini">
          <thead><tr><th>Dok</th><th>BM25</th><th>Semantic</th><th>RRF</th></tr></thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
        <div class="formula-box">RRF(d) = Σ 1 / (k + rank_i(d))</div>
      </div>
      <div class="explain-foot">D91 naik ke peringkat 3 dan D77 ke peringkat 5 meski keduanya berada di luar Top-5 masing-masing metode.</div>
    </article>
    """


def _model_section_html(engine: ModernSearchEngine) -> str:
    meta = engine.semantic.info()
    token_stats = meta.get("token_stats", {})
    over = token_stats.get("docs_exceeding_max_seq_length", 81)
    total = token_stats.get("total_docs", len(engine.df))
    mean_tok = token_stats.get("tokens_mean", 663.73)
    cards = [
        ("Model embedding", "multilingual-e5-small", "intfloat · Sentence Transformers · lisensi MIT"),
        ("Dimensi vektor", f"{meta.get('embedding_dim', 384)} dimensi", "12 layer · 100+ bahasa termasuk Indonesia"),
        ("Konteks maksimum", f"{meta.get('max_seq_length', 512)} token", f"{over}/{total} dokumen melebihi batas ini"),
        ("Koleksi", f"{len(engine.df)} dokumen unik", "5 portal berita · properti dan tata kota"),
    ]
    card_html = "".join(
        f"""
        <div class="model-card">
          <div class="m-label">{esc(label)}</div>
          <div class="m-value">{esc(value)}</div>
          <div class="m-desc">{esc(desc)}</div>
        </div>
        """
        for label, value, desc in cards
    )
    return f"""
    <div class="model-section">
      <div class="section-title">
        <div>
          <div class="section-kicker">Tentang sistem</div>
          <h3>Model, konfigurasi, dan keterbatasan.</h3>
          <p>Semua angka di dashboard ini berasal dari koleksi dan konfigurasi nyata proyek, bukan data contoh.</p>
        </div>
      </div>
      <div class="model-grid">{card_html}</div>
      <div class="limit-note">
        <div class="limit-item">
          <strong>Dokumen panjang terpotong</strong>
          Rata-rata passage {mean_tok:.1f} token; {over} dari {total} dokumen melewati 512 token sehingga bagian akhirnya tidak ikut menentukan embedding.
        </div>
        <div class="limit-item">
          <strong>Skor cosine terkonsentrasi</strong>
          Skor E5 berada di rentang tinggi (sekitar 0,7–0,9). Urutan relatif lebih bermakna daripada angka absolutnya.
        </div>
        <div class="limit-item">
          <strong>Ground truth biner manual</strong>
          Relevansi dinilai per topik dari Tugas 2 dan diwarisi untuk query parafrase; belum ada penilaian bertingkat atau multi-anotator.
        </div>
      </div>
    </div>
    """


def page_how(engine: ModernSearchEngine) -> None:
    sem_demo, hyb_demo = _get_how_demos(engine)
    st.html(
        """
        <div class="page-head">
          <div class="page-copy">
            <div class="page-eyebrow">Cara kerja</div>
            <h2>Empat cara membaca koleksi, <em>satu tujuan.</em></h2>
            <p>Dari bobot kata hingga fusi peringkat: pahami apa yang sebenarnya dihitung di balik setiap pencarian, memakai contoh nyata dari koleksi properti dan tata kota.</p>
          </div>
          <div class="page-stat-card">
            <div class="ps-icon">✦</div>
            <div><strong>4 lapis logika</strong><span>leksikal → semantik → fusi</span></div>
          </div>
        </div>
        """
    )
    st.html(
        """
        <div class="flow-strip">
          <div class="flow-node">
            <div class="flow-icon">⌕</div>
            <div><strong>Query pengguna</strong><span>kata kunci atau kalimat alami</span></div>
          </div>
          <div class="flow-arrow">→</div>
          <div class="flow-node flow-methods">
            <span class="f-chip">TF-IDF</span><span class="f-chip">BM25</span><span class="f-chip">Semantic E5</span>
          </div>
          <div class="flow-arrow">→</div>
          <div class="flow-node">
            <div class="flow-icon">⇄</div>
            <div><strong>Reciprocal Rank Fusion</strong><span>menggabungkan BM25 + Semantic</span></div>
          </div>
          <div class="flow-arrow">→</div>
          <div class="flow-node">
            <div class="flow-icon">≡</div>
            <div><strong>Top-k terurut</strong><span>judul, skor, cuplikan, sumber</span></div>
          </div>
        </div>
        """
    )
    st.html(
        '<div class="explain-grid">'
        + _idf_card_html(engine)
        + _bm25_card_html(engine)
        + _semantic_card_html(sem_demo)
        + _hybrid_card_html(hyb_demo)
        + "</div>"
    )
    st.html(_model_section_html(engine))


# ---------------------------------------------------------------------------
# Evaluation page
# ---------------------------------------------------------------------------
def _load_summary(name: str) -> pd.DataFrame | None:
    path = EVAL_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path, encoding="utf-8-sig")


def _eval_winner_html(show: pd.DataFrame, metrics: list[str]) -> str:
    picks = [("P", "Presisi", "P@K"), ("R", "Cakupan", "R@K"), ("NDCG", "Kualitas urutan", "NDCG@K"), ("MAP", "Rata-rata presisi", "MAP@K")]
    cards = []
    for key, label, _metric in picks:
        if key not in metrics:
            continue
        best_val = float(show[key].max())
        best_rows = show[show[key] >= best_val - 1e-9]
        if len(best_rows) > 1:
            names = " / ".join(best_rows["label"].tolist()[:2])
            color = METHOD_COLORS[best_rows.iloc[0]["method"]]
            color = "#8A6D3B"
        else:
            names = str(best_rows.iloc[0]["label"])
            color = METHOD_COLORS[best_rows.iloc[0]["method"]]
        cards.append(
            f"""
            <div class="winner-card" style="--mc:{color}">
              <div class="winner-metric">{esc(label)} · {esc(_metric)}</div>
              <div class="winner-value">{best_val:.4f}</div>
              <div class="winner-method"><span class="dot"></span>{esc(names)}</div>
            </div>
            """
        )
    return f'<div class="eval-winner-grid">{"".join(cards)}</div>'


def _scoreboard_html(show: pd.DataFrame, metrics: list[str], k: int) -> str:
    best = {metric: float(show[metric].max()) for metric in metrics}
    head_cells = "".join(f"<th>{esc(metric)}@{k}</th>" for metric in metrics)
    rows = []
    for _, row in show.iterrows():
        method = row["method"]
        color = METHOD_COLORS[method]
        cells = []
        for metric in metrics:
            value = float(row[metric])
            is_best = value >= best[metric] - 1e-9
            star = '<span class="score-star">★</span>' if is_best else ""
            cell_cls = "winner-cell" if is_best else ""
            cells.append(
                f"""
                <td class="{cell_cls}">
                  <div class="score-cell">
                    <div class="score-head-row"><span class="score-num">{value:.4f}</span>{star}</div>
                    <div class="eval-track"><span style="width:{max(2.0, value * 100.0):.1f}%"></span></div>
                  </div>
                </td>
                """
            )
        rows.append(
            f"""
            <tr style="--mc:{color}">
              <td><div class="sb-method"><span class="sb-dot"></span>{esc(row['label'])}</div></td>
              {''.join(cells)}
            </tr>
            """
        )
    return f"""
    <div class="scoreboard-wrap">
      <table class="scoreboard">
        <thead><tr><th>Metode</th>{head_cells}</tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    """


def page_eval() -> None:
    st.html(
        """
        <div class="page-head">
          <div class="page-copy">
            <div class="page-eyebrow">Evaluasi kuantitatif</div>
            <h2>Bukti di balik setiap <em>peringkat.</em></h2>
            <p>Dua set query, ground truth biner manual, dan enam metrik pada cutoff yang konsisten. Lihat metode mana yang unggul—dan pada kondisi query seperti apa.</p>
          </div>
          <div class="page-stat-card">
            <div class="ps-icon">◎</div>
            <div><strong>30 query diuji</strong><span>15 kata kunci + 15 parafrase</span></div>
          </div>
        </div>
        """
    )

    with st.container(key="eval_controls"):
        r1 = st.columns([0.9, 1.15, 1.45, 2.7], vertical_alignment="center")
        with r1[0]:
            st.html('<div class="control-label">Set query</div>')
        with r1[1]:
            st.button(
                "Kata kunci Tugas 2",
                key="evalset_keyword",
                type="primary" if st.session_state.get("eval_set") == "keyword" else "secondary",
                use_container_width=True,
                on_click=_set_eval_set,
                args=("keyword",),
            )
        with r1[2]:
            st.button(
                "Parafrase bahasa alami",
                key="evalset_paraphrase",
                type="primary" if st.session_state.get("eval_set") == "paraphrase" else "secondary",
                use_container_width=True,
                on_click=_set_eval_set,
                args=("paraphrase",),
            )
        with r1[3]:
            st.html(
                '<div class="param-summary" style="text-align:left;padding-left:6px;">'
                "15 query per set · ground truth biner manual</div>"
            )

        r2 = st.columns([0.9, 0.68, 0.68, 3.9], vertical_alignment="center")
        with r2[0]:
            st.html('<div class="control-label">Cutoff K</div>')
        for col, value in zip(r2[1:3], (5, 10)):
            with col:
                st.button(
                    f"K = {value}",
                    key=f"evalk_{value}",
                    type="primary" if int(st.session_state.get("eval_k", 5)) == value else "secondary",
                    use_container_width=True,
                    on_click=_set_eval_k,
                    args=(value,),
                )
        with r2[3]:
            st.html('<div class="param-summary" style="text-align:left;padding-left:6px;">Cutoff sama untuk keempat metode</div>')

    eval_set = st.session_state.get("eval_set", "keyword")
    k = int(st.session_state.get("eval_k", 5))
    prefix = "" if eval_set == "keyword" else "paraphrase/"
    summary = _load_summary(f"{prefix}evaluation_summary@{k}.csv")
    if summary is None:
        st.html(
            '<div class="empty-state"><strong>File evaluasi belum tersedia.</strong>'
            "Jalankan pipeline evaluasi terlebih dahulu.</div>"
        )
        return

    rename = {col: col.replace(f"@{k}", "") for col in summary.columns}
    show = summary.rename(columns=rename).copy()
    label_map = {
        "tfidf": "TF-IDF",
        "bm25": "BM25",
        "semantic": "Semantic",
        "hybrid": "Hybrid RRF",
    }
    show["label"] = show["method"].map(label_map)
    metrics = [m for m in ["P", "R", "F1", "NDCG", "MRR", "MAP"] if m in show.columns]

    st.html(_eval_winner_html(show, metrics))
    st.html(_scoreboard_html(show, metrics, k))

    if eval_set == "keyword":
        insight = (
            "Query kata kunci Tugas 2 pendek dan sangat leksikal. TF-IDF dan BM25 memanfaatkan "
            "kecocokan kata secara langsung sehingga berada di atas; Semantic Search tertinggal "
            "karena query satu-dua kata tidak memberi konteks makna yang cukup. Hybrid RRF "
            "mendekati metode klasik dan lebih baik daripada Semantic."
        )
    else:
        insight = (
            "Pada query parafrase, keunggulan leksikal melemah. Semantic Search mulai menemukan "
            "dokumen yang tidak berbagi kata kunci persis—misalnya kasus Blok M—sementara Hybrid RRF "
            "menjadi keseimbangan terbaik pada K=10 untuk P@10, R@10, F1@10, dan MAP@10. TF-IDF "
            "tetap unggul pada kualitas urutan teratas (NDCG dan MRR)."
        )
    st.html(
        f"""
        <div class="insight-card">
          <div class="insight-icon">✦</div>
          <div>
            <h4>Temuan utama · {'Query kata kunci' if eval_set == 'keyword' else 'Query parafrase'} · K={k}</h4>
            <p>{esc(insight)}</p>
          </div>
        </div>
        <div class="eval-footnote">
          <span>◈ 15 query pada set ini</span>
          <span>◈ {len(metrics)} metrik dievaluasi</span>
          <span>◈ K={k} konsisten untuk semua metode</span>
          <span>◈ ★ menandai nilai terbaik per metrik</span>
        </div>
        """
    )

    detail_path = EVAL_DIR / f"{prefix}evaluation_detail@{k}.csv"
    if detail_path.exists():
        with st.expander("Lihat metrik per query (15 baris × 4 metode)"):
            detail = pd.read_csv(detail_path, encoding="utf-8-sig")
            st.dataframe(detail, hide_index=True, use_container_width=True, height=360)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def render_footer() -> None:
    st.html(
        """
        <div class="app-footer">
          <div class="footer-brand"><span class="f-dot"></span> Temu Properti · Tugas 3 TKI</div>
          <div class="footer-note">Semantic Search E5 · TF-IDF &amp; BM25 · Hybrid RRF · Evaluasi P@K–MAP@K</div>
        </div>
        """
    )


def main() -> None:
    _init_state()
    load_css()
    engine = get_engine()
    render_topbar()

    page = st.session_state.get("page", "search")
    if page == "search":
        page_search(engine)
    elif page == "compare":
        page_compare(engine)
    elif page == "how":
        page_how(engine)
    elif page == "eval":
        page_eval()
    else:
        page_search(engine)

    render_footer()


if __name__ == "__main__":
    main()
