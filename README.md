# Tugas 3 — Modern Information Retrieval: Semantic Search & Hybrid Search

Mata Kuliah: **Temu Kembali Informasi**  
Lanjutan Tugas 1 (Crawling Data) dan Tugas 2 (Retrieval Data dan Mesin Pencari Sederhana)  
Domain: **Properti dan Tata Kota** — 110 dokumen unik hasil crawling Tugas 1.

Proyek ini membangun **Semantic Search** berbasis embedding Transformer, membandingkannya
dengan metode klasik **TF-IDF + cosine** dan **BM25 Okapi** dari Tugas 2, lalu menambahkan
pengayaan **Hybrid Search dengan Reciprocal Rank Fusion (RRF)**.

> **Isi repo GitHub:** hanya file yang diperlukan untuk prototipe Streamlit
> (`app.py`, `.streamlit/config.toml`, `requirements.txt`, `README.md`, `src/`, `data/`,
> `index/`, `evaluation/`), workflow penjaga dashboard (`.github/workflows/`,
> `.github/scripts/`), dan notebook source code utama `Tugas3_IR_SourceCode.ipynb`.
> Laporan, dokumentasi, screenshot, notebook modular lama, dan skrip pengembangan tetap
> tersimpan lokal serta diabaikan oleh `.gitignore`.

## Model Embedding

| Item | Nilai |
|---|---|
| Model | `intfloat/multilingual-e5-small` (Hugging Face, lisensi MIT) |
| Dimensi embedding | 384 |
| Dukungan bahasa | 100 bahasa, termasuk Indonesia (`id`) |
| Panjang maksimum | 512 token |
| Prefix wajib | `query: ` untuk query, `passage: ` untuk dokumen |
| Normalisasi | L2-normalized; cosine similarity = dot product |
| Pustaka | `sentence-transformers` 6.3.0, `transformers` 5.12.1, `torch` 2.7.1+cu118 |
| Konfigurasi | `max_seq_length=512`, `batch_size=32`, `normalize_embeddings=True` |

Alasan pemilihan: model ini dioptimalkan untuk *retrieval* multibahasa (Wang et al., 2024),
mendukung bahasa Indonesia, ringan (12 layer, 384 dimensi), dan tersedia untuk Sentence
Transformers. Model card: <https://huggingface.co/intfloat/multilingual-e5-small>.

## Struktur Folder

```
tugas3_ir/
├── app.py                                      # dashboard Streamlit: Cari, Bandingkan, Cara Kerja, Evaluasi
├── .streamlit/config.toml                      # tema editorial & pengaturan browser
├── .github/
│   ├── workflows/jaga-dashboard-tetap-aktif.yml  # cron 4 jam: buka & bangunkan app
│   └── scripts/jaga_dashboard.py               # Playwright headless + klik tombol wake
├── Tugas3_IR_SourceCode.ipynb                  # notebook mandiri (tanpa import src/)
├── Tugas3_IR_Semantic_Search_Properti_Tatakota.ipynb   # notebook modular (lokal, diabaikan Git)
├── README.md
├── requirements.txt
├── src/
│   ├── preprocessing.py                        # dari Tugas 2
│   ├── indexing.py                             # dari Tugas 2
│   ├── tfidf_retrieval.py                      # dari Tugas 2
│   ├── bm25.py                                 # dari Tugas 2
│   ├── boolean_retrieval.py                    # dari Tugas 2
│   ├── search_engine.py                        # dari Tugas 2
│   ├── evaluation.py                           # metrik dasar Tugas 2
│   ├── semantic_search.py                      # NEW: embedding + cosine + cache
│   ├── hybrid_search.py                        # NEW: RRF BM25 + Semantic
│   ├── modern_engine.py                        # NEW: mesin pencari terpadu
│   ├── evaluation_modern.py                    # NEW: evaluasi + MRR + MAP
│   └── dashboard.css                           # NEW: stylesheet dashboard (editorial, responsif)
├── data/
│   ├── dataset_crawling_ir.csv                 # 116 baris -> 110 dokumen unik
│   └── dataset_preprocessed.csv
├── index/
│   ├── inverted_index.json                     # index klasik
│   ├── stem_cache.json
│   └── semantic_e5_small/
│       ├── doc_embeddings.npy                  # (110, 384) float32
│       ├── doc_ids.json
│       └── metadata.json
├── evaluation/
│   ├── queries.csv                             # 15 query kata kunci Tugas 2 + GT
│   ├── queries_semantic.csv                    # 15 query parafrase + GT
│   ├── evaluation_summary@5.csv, @10.csv
│   ├── evaluation_detail@5.csv, @10.csv
│   ├── ranking_comparison@5.csv, @10.csv
│   ├── combined_summary@5.csv, @10.csv
│   └── paraphrase/                             # hasil set query parafrase
├── Docs/
│   ├── LAPORAN_TUGAS3.md
│   ├── Laporan Tugas 3 - Semantic Search dan Hybrid Search.docx
│   ├── Laporan-Tugas3-TKI.pdf                 # laporan final (20 halaman)
│   ├── VIDEO_DEMO_SCRIPT.md                    # panduan merekam video 5–7 menit
│   ├── grafik_evaluasi@5.png
│   ├── prototype_screenshot.png
│   └── prototype_hybrid_screenshot.png
└── scripts/
    ├── run_evaluation.py                       # evaluasi kedua set query
    ├── combine_evaluation.py                   # ringkasan gabungan 30 query
    ├── build_notebook.py
    ├── build_report.py
    ├── md_to_docx.py
    ├── convert_pdf.ps1
    └── export_all.ps1
```

## Instalasi

```bash
cd tugas3_ir
python -m pip install -r requirements.txt
```

Model `intfloat/multilingual-e5-small` akan diunduh otomatis oleh `sentence-transformers`
saat pertama kali dijalankan (± 470 MB). Embedding dokumen sudah tersedia di
`index/semantic_e5_small/` sehingga tidak perlu encode ulang.

## Cara Menjalankan

### 1. Prototipe Streamlit

```bash
streamlit run app.py
```

Fitur:
- **Cari** — hero ilustrasi kota + panel pencarian dengan metode Semantic, Hybrid RRF,
  BM25, dan TF-IDF; Top-k 5/10/15; parameter lanjutan k1/b BM25 dan k RRF; query contoh.
  Setelah mencari, hero berubah menjadi banner ringkas agar hasil langsung terlihat. Kartu hasil
  menampilkan peringkat, badge metode, judul (link sumber), domain, `doc_id`, snippet, dan bar skor;
  khusus Hybrid ditampilkan peringkat/skor BM25, peringkat/cosine Semantic, dan skor RRF.
- **Bandingkan** — empat metode dijalankan berdampingan untuk query yang sama, dilengkapi
  ringkasan overlap BM25 ↔ Semantic, penanda dokumen yang muncul di beberapa metode,
  tabel fusi RRF, dan slider kedalaman Top-k 3–10.
- **Cara Kerja** — halaman edukatif interaktif: alur query → retrieval → RRF → Top-k,
  visual bobot IDF koleksi nyata, grafik saturasi BM25 (mengikuti k1/b), contoh Semantic
  menemukan Blok M, tabel fusi RRF, serta kartu model dan keterbatasan.
- **Evaluasi** — kartu pemenang per metrik, scoreboard P@K/R@K/F1@K/NDCG@K/MRR@K/MAP@K
  dengan bar dan bintang, pilihan set query (kata kunci/parafrase) dan K=5/10, temuan utama,
  serta tabel metrik per query.

### 2. Menjaga Dashboard Tetap Aktif

Streamlit Community Cloud menidurkan aplikasi setelah lama tanpa pengunjung. Workflow
**`Jaga Dashboard Tetap Aktif`** (`.github/workflows/jaga-dashboard-tetap-aktif.yml`)
berjalan otomatis setiap 4 jam dan dapat dijalankan manual dari tab **Actions**:

1. Membuka URL dashboard dengan Chromium headless (Playwright) sehingga tercatat sebagai
   sesi pengunjung nyata.
2. Jika halaman tidur Streamlit muncul, skrip `.github/scripts/jaga_dashboard.py` menekan
   tombol bangunkan otomatis lalu menunggu dashboard siap.
3. Gagal membuka dashboard setelah 3 percobaan → workflow berstatus gagal.

URL default adalah `https://temuproperti.streamlit.app/`. Jika suatu saat URL deployment
berubah, atur **Repository Variable** `STREAMLIT_APP_URL` di *Settings → Secrets and
variables → Actions → Variables*. Catatan: GitHub menonaktifkan workflow terjadwal pada
repo publik setelah 60 hari tanpa aktivitas repo; buka tab Actions dan aktifkan kembali
bila perlu.

### 3. Notebook

Tersedia dua versi notebook yang keduanya sudah dieksekusi tanpa error:

**a. Notebook self-contained (disarankan untuk pengumpulan source code)**

`Tugas3_IR_SourceCode.ipynb` berisi seluruh kode inti di dalam notebook tanpa
mengimpor folder `src/`. Dataset mentah Tugas 1 (116 baris menjadi 110 dokumen unik)
serta 15 query kata kunci + 15 query parafrase tertanam di dalam notebook, sehingga
cukup library pada `requirements.txt` dan model Hugging Face (cache/unduh otomatis).
Isi: pembersihan & prapemrosesan data, embedding `intfloat/multilingual-e5-small`
dengan prefix `passage:`/`query:`, cosine similarity, TF-IDF, BM25, Hybrid RRF, evaluasi
P@K/R@K/F1@K/NDCG@K/MRR@K/MAP@K pada K=5 dan K=10, grafik, analisis, dan kesimpulan.

```bash
python -m nbconvert --to notebook --execute --inplace Tugas3_IR_SourceCode.ipynb
```

**b. Notebook modular (memakai engine `src/`)**

`Tugas3_IR_Semantic_Search_Properti_Tatakota.ipynb` mengimpor `src.modern_engine` dan
`src.evaluation_modern`, serta membaca `data/`, `index/`, dan `evaluation/`. Versi ini
menjadi penghubung langsung antara notebook, engine, dan prototipe Streamlit.

```bash
python -m nbconvert --to notebook --execute --inplace Tugas3_IR_Semantic_Search_Properti_Tatakota.ipynb
```

### 4. Reproduksi pipeline dari terminal

```bash
python src/preprocessing.py
python src/indexing.py
python src/semantic_search.py "bantuan pemerintah untuk membeli rumah pertama"
python scripts/run_evaluation.py
python scripts/combine_evaluation.py
python -m nbconvert --to notebook --execute --inplace Tugas3_IR_Semantic_Search_Properti_Tatakota.ipynb
```

Contoh pemakaian engine:

```python
from src.modern_engine import ModernSearchEngine

engine = ModernSearchEngine()
for method in ["tfidf", "bm25", "semantic", "hybrid"]:
    for r in engine.search("penataan ulang kawasan pertokoan di Jakarta Selatan",
                           method=method, top_k=5):
        print(method, r.rank, r.doc_id, r.score, r.title)
```

### 5. Regenerasi laporan (opsional, butuh Microsoft Word untuk PDF)

```powershell
python scripts/build_report.py
python scripts/md_to_docx.py
powershell -ExecutionPolicy Bypass -File scripts/convert_pdf.ps1
```

Atau jalankan sekaligus: `powershell -ExecutionPolicy Bypass -File scripts/export_all.ps1`.

## Rumus

**TF-IDF + cosine**

```
tf_sublinear(t,d) = 1 + ln(tf(t,d))          (0 jika tf = 0)
idf(t)            = ln((N + 1) / (df(t) + 1)) + 1
w(t,d)            = tf_sublinear(t,d) * idf(t)
cosine(q,d)       = (q . d) / (||q|| ||d||)
```

**BM25** (`k1=1.2`, `b=0.75`)

```
idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(q,d)  = sum_t idf(t) * (tf*(k1+1)) / (tf + k1*(1 - b + b*dl/avgdl))
```

**Semantic**

```
d_vec = normalize(E5("passage: " + title + ". " + content))   # 384-d
q_vec = normalize(E5("query: " + query))
score = q_vec . d_vec                                          # cosine similarity
```

**Hybrid RRF** (`k=60`)

```
RRF(d) = 1/(k + rank_bm25(d)) + 1/(k + rank_semantic(d))
```

**Metrik evaluasi**: P@K, R@K, F1@K, NDCG@K, MRR@K, MAP@K.

## Hasil Evaluasi Ringkas

Set 1: 15 query kata kunci Tugas 2 (`evaluation/queries.csv`).

| K | Metode | P@K | R@K | F1@K | NDCG@K | MRR@K | MAP@K |
|---|---|---|---|---|---|---|---|
| 5 | TF-IDF | 0,7467 | 0,8487 | 0,7403 | 0,9461 | 1,0000 | 0,8214 |
| 5 | BM25 | 0,7200 | 0,8320 | 0,7198 | 0,9321 | 1,0000 | 0,8187 |
| 5 | Semantic | 0,5867 | 0,6915 | 0,5892 | 0,7734 | 0,8667 | 0,6548 |
| 5 | Hybrid RRF | 0,6933 | 0,8020 | 0,6916 | 0,8964 | 0,9667 | 0,7725 |
| 10 | TF-IDF | 0,4600 | 0,9600 | 0,5855 | 0,9516 | 1,0000 | 0,9176 |
| 10 | BM25 | 0,4600 | 0,9600 | 0,5855 | 0,9523 | 1,0000 | 0,9188 |
| 10 | Semantic | 0,3733 | 0,7983 | 0,4776 | 0,7907 | 0,8778 | 0,7243 |
| 10 | Hybrid RRF | 0,4467 | 0,9433 | 0,5707 | 0,9251 | 0,9667 | 0,8870 |

Set 2: 15 query parafrase bahasa alami (`evaluation/queries_semantic.csv`).

| K | Metode | P@K | R@K | F1@K | NDCG@K | MRR@K | MAP@K |
|---|---|---|---|---|---|---|---|
| 5 | TF-IDF | 0,4533 | 0,5569 | 0,4560 | 0,5879 | 0,7744 | 0,4065 |
| 5 | BM25 | 0,4267 | 0,5176 | 0,4226 | 0,5523 | 0,7356 | 0,3697 |
| 5 | Semantic | 0,3467 | 0,4622 | 0,3580 | 0,4606 | 0,5322 | 0,3358 |
| 5 | Hybrid RRF | 0,4533 | 0,5543 | 0,4537 | 0,5551 | 0,6411 | 0,3914 |
| 10 | TF-IDF | 0,3000 | 0,6715 | 0,3864 | 0,6099 | 0,7744 | 0,4736 |
| 10 | BM25 | 0,2933 | 0,6506 | 0,3757 | 0,5779 | 0,7451 | 0,4301 |
| 10 | Semantic | 0,2867 | 0,6748 | 0,3737 | 0,5381 | 0,5640 | 0,4063 |
| 10 | Hybrid RRF | 0,3067 | 0,7081 | 0,3981 | 0,5903 | 0,6522 | 0,4592 |

**Interpretasi singkat:** pada query kata kunci pendek, metode klasik (TF-IDF/BM25) unggul
karena query dan ground truth sangat leksikal. Pada query parafrase, keunggulan leksikal
menurun; Semantic Search menemukan dokumen tanpa kata kunci persis (mis. S09 Blok M), dan
Hybrid RRF menjadi metode terbaik pada P@10, R@10, F1@10, MAP@10. Tidak ada metode yang
selalu unggul; Hybrid RRF adalah pilihan paling seimbang. Detail lengkap ada di laporan PDF.

## Keterbatasan

- 81 dari 110 dokumen melebihi 512 token model dan terpotong; informasi di bagian akhir hilang.
- Skor cosine E5 terkonsentrasi di rentang tinggi (0,7–0,9), sehingga hanya urutan relatif bermakna.
- Query Tugas 2 berupa kata kunci pendek; Semantic Search membutuhkan konteks query yang lebih kaya.
- Ground truth biner dan manual; belum ada penilaian relevansi bertingkat atau multi-anotator.
- Perbandingan antar-model embedding tidak dilakukan (hanya satu model sesuai ketentuan pemilihan).

## Referensi

- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR 2009*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP-IJCNLP 2019*.
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in IR*, 3(4), 333–389.
- Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 Text Embeddings: A Technical Report. *arXiv:2402.05672*.
- Sentence Transformers — Semantic Search: <https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html>
- Model card: <https://huggingface.co/intfloat/multilingual-e5-small>

## Catatan Video Demonstrasi

Video demonstrasi 5–7 menit tidak dapat direkam otomatis oleh lingkungan ini. Naskah
lengkap per menit (termasuk perintah, query yang diketik, dan poin narasi) tersedia di
**`Docs/VIDEO_DEMO_SCRIPT.md`** serta ringkasannya di **Lampiran D** laporan
(`Docs/LAPORAN_TUGAS3.md` atau PDF halaman terakhir): latar belakang → notebook
(embedding & semantic) → demo Streamlit Semantic vs BM25 → Hybrid RRF → halaman Evaluasi 
dan Cara Kerja.
