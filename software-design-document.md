# Software Design Document (SDD)
## Sistem AI Berbasis Sentence-BERT untuk Klasifikasi dan Pemeringkatan CV Otomatis (Lingkungan Lokal / Staging)

**Versi:** 1.1  
**Target Lingkungan:** Laptop Lokal (CPU-Only, Docker Desktop) dengan batas sumber daya kontainer setara server staging 2 vCPU  
**Acuan Arsitektur:** Arsitektur Solusi AI Lima Lapisan (`arsitektur_ai_cv.drawio`), Tabel 1 dan Gambar 1 naskah, serta Bab 2.1–2.4 Naskah Jurnal SNATI

### Riwayat Revisi

| Versi | Perubahan Utama |
| :--- | :--- |
| 1.0 | Draf awal: 4 kontainer, evaluasi klasifikasi, uji kontrafaktual. |
| 1.1 | Penyelarasan dengan naskah dan diagram: (1) ditambahkan FastAPI, Locust, Evidently, dan MLflow sesuai placeholder Bab 2.3 dan 3.1; (2) HTTPS, API Key, dan RBAC diimplementasikan penuh pada Layer 5; (3) metrik pemeringkatan (NDCG@10, Precision@10), hipotesis H1–H4, dan skenario S1–S4 diselaraskan dengan Tabel 3–5; (4) daftar PII, kebijakan retensi, dan mekanisme HITL disesuaikan dengan Bab 2.2 dan 2.4; (5) klaim hasil uji fairness diubah menjadi kriteria penerimaan; (6) ditambahkan matriks ketertelusuran terhadap diagram. |

---

## 1. Pendahuluan & Tujuan

### 1.1. Tujuan Dokumen
Dokumen ini menjadi cetak biru teknis untuk membangun, menjalankan, dan menguji sistem klasifikasi kategori pekerjaan serta pemeringkatan *curriculum vitae* (CV) otomatis secara lokal. Hasil eksekusi dipakai untuk mengisi **Protokol Staging** (Bab 2.3), **Hasil Implementasi Staging** (Bab 3.1), serta memperbarui **Tabel 4–5**, **Pembahasan**, dan **Kesimpulan** pada naskah Jurnal SNATI.

### 1.2. Ruang Lingkup
* **In-Scope:**
  * Ekstraksi teks CV (PDF/DOCX), validasi panjang (≥ 50 kata), dan anonimisasi PII wajib sebelum penyimpanan dan *embedding*.
  * Penyimpanan data teranonimkan, vektor, hasil prediksi/peringkat, dan *audit log* pada **PostgreSQL**.
  * Pelatihan dan perbandingan model: *baseline* TF-IDF, SBERT + Logistic Regression (PoC), serta perbaikan pasca-PoC (LinearSVC/XGBoost, *tuning*, penggabungan kategori tumpang tindih) dengan pencatatan **MLflow**.
  * Pemeringkatan gabungan (*cosine similarity* + cakupan keterampilan wajib), *matched/missing skills*, dan SHAP.
  * Layanan inferensi **FastAPI** dan aplikasi web HITL **Streamlit**, keduanya dalam **Docker**.
  * Pemantauan latensi, galat, dan *score drift* dengan **Prometheus** dan **Grafana**; simulasi *drift* dengan **Evidently**; uji beban dengan **Locust**.
  * Keamanan akses (HTTPS, API Key, RBAC), pengujian kebocoran PII dan fairness kontrafaktual pada CI, serta dokumen Model Card dan Risk Register.
* **Out-of-Scope:** OCR untuk CV hasil pindaian, integrasi dengan sistem HR/ATS lama, *deployment* produksi, *fine-tuning* model *embedding*, dan model multibahasa (dicatat sebagai pengembangan lanjutan di naskah).

### 1.3. Keputusan Desain dan Asumsi
1. **Staging lokal setara 2 vCPU.** Naskah menyimpulkan satu peladen 2 vCPU cukup (Tabel 4). Kontainer `cv-api` dibatasi `cpus: 2.0` dan `mem_limit: 4g`. Spesifikasi CPU laptop wajib dicatat pada naskah, karena hasil uji beban bukan hasil dari server staging sungguhan.
2. **FastAPI ditambahkan pada Serving Layer.** Placeholder Bab 2.3 dan Kesimpulan menyebut *endpoint* FastAPI, sedangkan Tabel 1 dan Gambar 1 hanya menyebut "Streamlit, Docker". SDD mengikuti placeholder dan Kesimpulan. Konsekuensinya, label komponen UI pada Tabel 1 dan diagram sebaiknya diperbarui menjadi "Streamlit + FastAPI, Docker" (lihat bagian 2.3).
3. **SHAP bersifat sekunder.** Fitur SHAP pada model SBERT adalah 384 dimensi *embedding* yang tidak dapat dibaca perekrut. Penjelasan utama bagi perekrut adalah *matched/missing skills*; SHAP disediakan untuk validator model (lihat 4.2).
4. **Definisi "kesepakatan perekrut"** (pemicu *retraining* pada R4, ambang 60%) belum didefinisikan di naskah. SDD memakai definisi kerja pada 4.4 yang perlu dikonfirmasi penulis.

---

## 2. Gambaran Umum Arsitektur

### 2.1. Kontainer pada Docker Compose

| Kontainer | Port | Peran dalam Arsitektur 5 Lapisan |
| :--- | :---: | :--- |
| `cv-proxy` (Caddy, `tls internal`) | `443` (HTTPS), `80` (redirect) | **Layer 5**: enkripsi transmisi (HTTPS) ke UI |
| `cv-ui` (Streamlit) | internal `8501` | **Layer 3**: antarmuka web HITL |
| `cv-api` (FastAPI + Uvicorn + Prometheus client) | internal `8080` (`/metrics` tidak diteruskan proxy) | **Layer 1** (ekstraksi, validasi, anonimisasi), **Layer 2** (SBERT, klasifier, pemeringkat, XAI), **Layer 3** (*endpoint* layanan), **Layer 5** (API Key, RBAC, audit) |
| `cv-postgres` (PostgreSQL 16) | `127.0.0.1:5432` | **Layer 1** (data terstruktur, vektor, *audit log*) dan **Layer 5** (RBAC data, enkripsi) |
| `cv-prometheus` | `9090` | **Layer 4**: pengumpulan metrik latensi, galat, dan *drift* |
| `cv-grafana` | `3000` | **Layer 4**: dasbor operasional |

Model SBERT hanya dimuat di `cv-api`. `cv-ui` berperan sebagai klien tipis yang memanggil API, sehingga memori tidak terpakai dua kali.

### 2.2. Alur Data Utama (mengikuti diagram)
1. Pelamar mengunggah CV dan Hiring Manager mengisi deskripsi lowongan, keduanya masuk ke **Ekstraksi & Validasi Teks**.
2. Teks valid masuk ke **Anonimisasi PII**. Berkas asli (*bytes*) hanya diproses di memori dan dibuang setelah anonimisasi, sehingga **tidak ada zona penyimpanan CV mentah** pada alur aplikasi.
3. CV teranonimkan disimpan ke PostgreSQL.
4. **Embedding** membaca teks bersih dari PostgreSQL, lalu menyimpan vektor 384-d kembali ke PostgreSQL.
5. **Klasifikasi & Pemeringkatan** menghasilkan kategori dan skor, kemudian **Explainability** menambahkan *matched/missing skills*.
6. Hasil ditampilkan pada **Aplikasi Web HITL**. Perekrut meninjau dan menyimpan keputusan beserta alasan ke PostgreSQL.

### 2.3. Matriks Ketertelusuran terhadap `arsitektur_ai_cv.drawio`

| Elemen Diagram | Implementasi pada SDD |
| :--- | :--- |
| Pelamar → Ekstraksi (unggah CV) | `POST /resumes/rank`, `extractor.py` |
| Hiring Manager → Ekstraksi (lowongan) | `POST /jobs`, deskripsi lowongan melewati normalisasi dan validasi yang sama |
| Ekstraksi → Anonimisasi PII | `extractor.py` → `anonymizer.py` |
| Anonimisasi → PostgreSQL | `database.py` (`resumes.clean_text`) |
| PostgreSQL → Embedding | `embedder.py` membaca `clean_text` dan menyimpan `embedding` |
| Embedding → Klasifikasi & Pemeringkatan | `train.py` (model) dan `ranker.py` (peringkat) |
| Klasifikasi → Explainability | `explainer.py` (*matched/missing skills*, SHAP) |
| Explainability → Aplikasi Web HITL | respons API ke `cv-ui` |
| Aplikasi Web → Perekrut → PostgreSQL | `POST /decisions` ke tabel `audit_logs` |
| Prometheus → Grafana | *datasource* dan *dashboard provisioning* |
| Prometheus → Aplikasi Web (latensi & error) | metrik pada *endpoint* layanan `cv-api` |
| Prometheus → Klasifikasi (drift skor) | `cv_drift_psi_gauge` dari distribusi skor `ranker.py` |
| Keamanan Akses → Aplikasi Web | HTTPS (`cv-proxy`), API Key, RBAC |
| Keamanan Data → PostgreSQL | peran basis data, TLS koneksi, enkripsi penyimpanan |
| Tata Kelola AI → Klasifikasi (audit fairness) | `fairness.py`, `model_card.md`, `risk_register.md` |

**Catatan sinkronisasi diagram.** Jika FastAPI diadopsi, ubah label komponen UI pada diagram dan Tabel 1 menjadi "Aplikasi Web HITL (Streamlit + FastAPI, Docker)". Jika tidak, hapus rujukan FastAPI dari placeholder Bab 2.3 dan Kesimpulan, lalu jalankan layanan inferensi di dalam kontainer Streamlit.

---

## 3. Struktur Direktori Proyek

```text
cv-ranking-sbert/
├── docker-compose.yml          # 6 layanan: proxy, ui, api, postgres, prometheus, grafana
├── Dockerfile.api              # Python + FastAPI + SBERT (torch CPU-only)
├── Dockerfile.ui               # Python + Streamlit (tanpa torch)
├── requirements.txt            # Dependensi terkunci (versi dicatat untuk naskah)
├── .env.example                # DB password, API key, JWT secret, kunci pgcrypto
├── .github/workflows/ci.yml    # CI: pytest PII + fairness + lint
├── README.md
├── deploy/
│   └── Caddyfile               # TLS internal, rute /api dan UI
├── data/
│   ├── raw/                    # Dataset publik Kaggle (Resume.csv); akses dibatasi
│   ├── processed/              # Dataset bersih teranonimkan + split train/test
│   └── jobs_synthetic.json     # 5 lowongan sintetis x 6 keterampilan wajib
├── models/
│   ├── tfidf_baseline.joblib   # S1/S3 (juga model cadangan/fallback)
│   ├── sbert_logreg.joblib     # S2/S4 (PoC)
│   ├── sbert_improved.joblib   # S5–S7 (pasca-PoC)
│   └── evaluation_results.json
├── mlruns/                     # Pencatatan eksperimen MLflow (file-based)
├── monitoring/
│   ├── prometheus.yml          # scrape cv-api:8080/metrics
│   ├── reports/                # Laporan Evidently (HTML)
│   └── grafana/provisioning/   # Datasource + dasbor 4 panel
├── src/
│   ├── config.py               # alpha=0.7, ambang PSI, retensi, koneksi DB
│   ├── api/
│   │   ├── main.py             # Aplikasi FastAPI + middleware metrik
│   │   ├── routes.py           # Endpoint (lihat 4.3)
│   │   └── security.py         # API Key, JWT, dependensi RBAC
│   ├── data/
│   │   ├── extractor.py        # pdfplumber, python-docx, normalisasi, validasi >= 50 kata
│   │   ├── anonymizer.py       # Regex + NER (spaCy)
│   │   ├── synthetic_labels.py # Label relevansi 0/1/2 untuk evaluasi ranking
│   │   └── database.py         # Koneksi, skema, CRUD, audit log, purge retensi
│   ├── modeling/
│   │   ├── embedder.py         # all-MiniLM-L6-v2, chunk 200 kata, maks 8, L2
│   │   ├── train.py            # Skenario S1–S7 + logging MLflow
│   │   ├── ranker.py           # Cosine, skill coverage, skor gabungan
│   │   ├── evaluate_ranking.py # NDCG@10, Precision@10
│   │   ├── benchmark_latency.py# Latensi 100 CV uji + estimasi biaya
│   │   └── explainer.py        # Matched/missing skills, SHAP
│   ├── monitoring/
│   │   ├── metrics.py          # Exporter Prometheus
│   │   └── drift_sim.py        # Simulasi drift + laporan Evidently
│   ├── governance/
│   │   ├── auth.py             # Peran pengguna dan izin
│   │   └── fairness.py         # Uji kontrafaktual (Delta_CF, maksimum, class flip)
│   └── ui/
│       └── app.py              # Streamlit (HITL)
├── tests/
│   ├── test_pii.py
│   ├── test_fairness.py
│   ├── test_security.py        # 401 tanpa API Key, 403 pelanggaran peran
│   ├── test_hitl.py            # Tidak ada penolakan otomatis; alasan wajib
│   └── locustfile.py           # Skenario uji beban
└── docs/
    ├── model_card.md
    └── risk_register.md
```

---

## 4. Desain Detail per Lapisan

### 4.1. Layer 1: Data Layer (`src/data/`)

1. **Ekstraksi & Validasi (`extractor.py`)**
   * Membaca `.pdf` (`pdfplumber`) dan `.docx` (`python-docx`). Hanya teks yang diambil; gambar dan foto tidak diekstrak.
   * Normalisasi spasi dan karakter non-standar; batas ukuran berkas (mis. 5 MB).
   * Menolak berkas dengan jumlah kata < 50. Deskripsi lowongan melewati normalisasi yang sama.
2. **Anonimisasi PII Wajib (`anonymizer.py`)**
   * Dijalankan sebelum penyimpanan dan sebelum *embedding*. Entitas yang dihapus mengikuti Bab 2.2: nama lengkap, foto (tidak diekstrak), alamat dan kode pos, nomor telepon, alamat email, URL profil pribadi, tanggal lahir dan usia, **agama, status perkawinan**, serta kata ganti dan sapaan gender (*he/him/his/she/her/hers/mr./ms./mrs.*).
   * Nama dideteksi dengan NER (`PERSON`) ditambah heuristik baris pertama dokumen; pola lain dengan Regex.
   * Keterbatasan: sinyal gender tidak langsung (mis. *waitress*, *chairwoman*, *sorority*) tidak otomatis terhapus (lihat uji U3 pada 4.5).
3. **Skema PostgreSQL (`database.py`)**
   * `users`: `id`, `username`, `password_hash` (bcrypt), `role` (`admin`, `hiring_manager`, `recruiter`, `validator`).
   * `jobs`: `id`, `title`, `category`, `description`, `mandatory_skills` (JSONB), `embedding` (JSONB), `created_at`.
   * `resumes`: `id`, `candidate_code` (kode anonim, diberikan ke pelamar sebagai tanda terima), `clean_text`, `embedding` (JSONB), `predicted_category`, `confidence`, `model_version`, `uploaded_at`, `retention_until`.
   * `rankings`: `id`, `job_id`, `resume_id`, `rank_position`, `cosine_score`, `skill_coverage`, `final_score`, `matched_skills` (JSONB), `missing_skills` (JSONB), `model_version`, `created_at`.
   * `audit_logs` (hanya *append*): `id`, `ranking_id`, `recruiter_username`, `decision` (`shortlist`, `hold`, `reject`), `reason_text` (wajib), `rank_position`, `is_random_sample`, `review_seconds`, `created_at`.
   * `data_subject_requests`: `id`, `candidate_code`, `request_type` (`access`, `rectify`, `delete`), `status`, `handled_by`, `created_at`.
4. **Retensi.** CV pelamar yang tidak lolos disimpan maksimal 12 bulan: `retention_until` diisi saat keputusan `reject`/`hold` dicatat (atau `uploaded_at + 12 bulan` bila belum diputuskan). Tugas terjadwal `purge_expired()` menghapus data kedaluwarsa. Angka 12 bulan adalah kebijakan sistem pada naskah, bukan angka yang ditetapkan UU PDP.

### 4.2. Layer 2: Modeling Layer (`src/modeling/`)

1. **Representasi (`embedder.py`):** `all-MiniLM-L6-v2` (384-d), dimuat sekali (*cache*). Teks dipecah 200 kata (maks 8 segmen), tiap segmen di-*embed*, dirata-rata, lalu dinormalisasi L2.
2. **Pelatihan (`train.py`):** `Resume.csv` dibersihkan (hapus teks/label kosong, rapikan spasi, buang dokumen < 50 kata, buang duplikat) hingga 2.481 CV dari 2.484, lalu split terstratifikasi 80/20 (1.984 latih, 497 uji; `random_state=42`). Skenario mengikuti Tabel 3:

   | Kode | Skenario | Konfigurasi |
   | :--- | :--- | :--- |
   | S1 | Klasifikasi *baseline* | TF-IDF (20.000 fitur, n-gram 1–2, *stopwords* Inggris, `sublinear_tf`) + Logistic Regression (C=5, `class_weight=balanced`) |
   | S2 | Klasifikasi SBERT (PoC) | *Embedding* SBERT + Logistic Regression (C=10, `class_weight=balanced`) |
   | S3 | Ranking *baseline* | *Cosine similarity* TF-IDF |
   | S4a | Ranking SBERT | *Cosine similarity* SBERT |
   | S4b | Ranking gabungan | Persamaan (3), α = 0,7 |
   | S5 | Perbaikan 1 | SBERT + LinearSVC dengan *hyperparameter tuning* |
   | S6 | Perbaikan 1 | SBERT + XGBoost dengan *hyperparameter tuning* |
   | S7 | Perbaikan 2 (opsional) | Model terbaik S5/S6 + penggabungan kategori tumpang tindih (mis. FINANCE dan ACCOUNTANT) |

   Setiap *run* dicatat di MLflow (parameter, Macro-F1, akurasi, NDCG@10, Precision@10, artefak). S1–S4 juga berfungsi sebagai **uji replikasi** terhadap Tabel 3 naskah. Selisih yang berarti harus ditelusuri (versi pustaka, urutan data) sebelum angka dilaporkan. Keluaran: `evaluation_results.json` dan `confusion_sbert.png`.
3. **Pemeringkatan (`ranker.py`):**
   $$S_{\text{cos}}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$$
   $$C_{\text{skill}}(d, K_q) = \frac{\text{jumlah skill cocok}}{\text{total skill wajib}}$$
   $$S_{\text{gabungan}}(d, q) = \alpha \cdot S_{\text{cos}} + (1-\alpha) \cdot C_{\text{skill}}, \quad \alpha = 0{,}7$$
   Pencocokan keterampilan memakai *word-boundary matching* (tidak peka huruf besar/kecil). Nilai α dapat dikonfigurasi (`config.py`) agar kalibrasi dengan umpan balik perekrut (implikasi H2) tidak memerlukan perubahan kode.
4. **Fallback.** Jika pemuatan SBERT gagal, `cv-api` memakai model TF-IDF (S1/S3) sebagai cadangan sesuai Bab 2.1, dan `model_version` pada tabel dan metrik mencatat model yang dipakai.
5. **Keterjelasan (`explainer.py`):**
   * Untuk perekrut: *matched/missing skills* (penjelasan utama).
   * Untuk validator model: SHAP (`LinearExplainer`/`TreeExplainer`) diakses sesuai permintaan, dengan catatan bahwa kontribusi dihitung pada dimensi *embedding* sehingga hanya bermakna sebagai kontribusi agregat terhadap kelas prediksi. Penjelasan tingkat kata dapat diperoleh dari model TF-IDF.
6. **Evaluasi ranking (`evaluate_ranking.py`, `synthetic_labels.py`):** relevansi 2 bila kategori sesuai dan ≥ 50% keterampilan wajib terpenuhi, 1 bila hanya kategori sesuai, 0 selainnya. Karena daftar keterampilan yang sama dipakai pada skor dan pada label, NDCG@10 S4b mengukur kesesuaian terhadap aturan pelabelan dan harus dilaporkan dengan catatan tersebut.
7. **Latensi dan biaya (`benchmark_latency.py`):** 100 CV uji, rata-rata latensi per CV, dan estimasi biaya dengan tarif Rp1.500/jam:
   $$\text{Biaya per 1.000 CV} = \frac{t_{\text{rata-rata}} \times 1000}{3600} \times 1500$$

### 4.3. Layer 3: Serving & Integration Layer (`src/api/`, `src/ui/`)

**Endpoint FastAPI** (semua kecuali `/health` memerlukan `X-API-Key`; peran diperiksa per *endpoint*):

| Endpoint | Peran | Fungsi |
| :--- | :--- | :--- |
| `POST /auth/login` | semua | Menerbitkan token bertanda tangan berumur pendek |
| `POST /jobs` | `hiring_manager`, `admin` | Menyimpan lowongan dan keterampilan wajib |
| `POST /resumes/rank` | `recruiter` | Unggah CV (tunggal/banyak), pilih lowongan, hasilkan peringkat |
| `GET /rankings/{job_id}` | `recruiter` | Daftar peringkat, kategori, skor, *matched/missing skills* |
| `GET /rankings/{job_id}/sample` | `recruiter` | Sampel acak kandidat di luar 20 peringkat teratas (R3) |
| `POST /decisions` | `recruiter` | Menyimpan keputusan; `reason_text` wajib |
| `GET /admin/evaluation` | `validator`, `admin` | Metrik model, hasil fairness, riwayat audit, SHAP |
| `POST/GET/DELETE /subjects/{candidate_code}` | `admin` (atas permintaan) | Akses, perbaikan, dan penghapusan data subjek |
| `GET /metrics`, `GET /health` | internal | Prometheus dan pemeriksaan kesehatan |

**Antarmuka Streamlit (HITL):**
1. **Login** (RBAC) dan **banner transparansi** bahwa penyaringan awal dibantu AI (UU PDP).
2. **Manajemen Lowongan** (*Hiring Manager*).
3. **Unggah & Peringkat** (*Recruiter*): tabel peringkat, kategori, skor gabungan, serta lencana *Matched/Missing Skills*. Panel keputusan berisi `Shortlist`/`Hold`/`Reject` dan alasan wajib. Sistem **tidak pernah menolak kandidat secara otomatis**; `reject` hanya dapat dibuat perekrut.
4. **Tinjauan Sampel Acak:** kandidat di luar 20 peringkat teratas ditampilkan untuk diperiksa. Durasi tinjau (`review_seconds`) dicatat sebagai indikator *automation bias* (R5).
5. **Evaluasi & Audit** (*Validator/Admin*): metrik model, hasil kontrafaktual, SHAP, dan riwayat *audit log*.

### 4.4. Layer 4: MLOps & Monitoring Layer (`src/monitoring/`, `monitoring/`)

1. **Metrik Prometheus** (di `cv-api`, `/metrics`):
   * `cv_inference_latency_seconds` (Histogram): latensi per CV; target rata-rata ≤ 1,0 detik (H3).
   * `cv_requests_total{status}` (Counter): `success`, `validation_error`, `system_error`.
   * `cv_ranking_score` (Histogram) dan `cv_ranking_score_mean` (Gauge): distribusi dan rata-rata skor.
   * `cv_drift_psi_gauge` (Gauge): PSI distribusi skor terhadap data referensi (10 *bin*; peringatan bila PSI > 0,20).
   * `cv_recruiter_agreement_ratio` (Gauge): definisi kerja = proporsi kandidat 10 peringkat teratas yang diberi keputusan `shortlist`. Peringatan bila < 0,60 (pemicu *retraining*, R4). Definisi ini perlu dikonfirmasi karena naskah belum mendefinisikannya.
2. **Grafana:** *datasource* ke `cv-prometheus:9090`; empat panel: (1) latensi P50/P95, (2) total permintaan dan tingkat galat, (3) distribusi skor, (4) PSI.
3. **Simulasi drift (`drift_sim.py`, Evidently):** tiga kondisi, yaitu kontrol (domain sama), pergeseran domain (kategori tidak ada di data latih referensi), dan teks acak. Keluaran: laporan HTML Evidently di `monitoring/reports/` dan lonjakan PSI yang terlihat di Grafana. Parameter (ukuran *batch*, ambang) dicatat untuk Bab 2.3.
4. **Uji beban (`tests/locustfile.py`, Locust):** mode *headless* pada 5, 10, dan 20 pengguna konkuren, durasi 60 detik per level (nilai dapat disesuaikan dan harus dicatat). Keluaran: *throughput* (CV/detik), latensi P95, dan *failure rate* dalam CSV. Uji menyasar `cv-api` langsung (`127.0.0.1:8080`) sehingga tidak melewati TLS proxy.
5. **CI (`.github/workflows/ci.yml`):** menjalankan `test_pii.py`, `test_fairness.py`, `test_security.py`, dan `test_hitl.py` pada setiap perubahan kode (Bab 3.2: pemeriksaan kebocoran PII pada CI).

### 4.5. Layer 5: Governance, Security & Ethics Layer (`src/governance/`, `tests/`, `docs/`)

1. **Keamanan Akses (HTTPS, API Key, RBAC).** HTTPS melalui `cv-proxy` (sertifikat *self-signed* di lokal). `X-API-Key` pada seluruh *endpoint* layanan. RBAC memisahkan peran pada API dan UI. Kredensial di `.env` (tidak di-*commit*).
2. **Keamanan Data (enkripsi, RBAC data).**
   * Peran PostgreSQL: `cv_app` (baca/tulis, tanpa `UPDATE/DELETE` pada `audit_logs`) dan `cv_auditor` (hanya baca).
   * Koneksi basis data dengan TLS; enkripsi penyimpanan melalui enkripsi disk *host* dan, opsional, `pgcrypto` pada kolom `clean_text`.
   * Pembatasan akses pada `data/raw/` (dataset publik). CV unggahan tidak disimpan mentah (lihat 2.2).
3. **Uji kebocoran PII (`test_pii.py`):** memastikan teks yang masuk ke `embedder.py` tidak memuat pola email, telepon, URL pribadi, atau kata ganti gender.
4. **Uji fairness kontrafaktual (`fairness.py`, `test_fairness.py`):** 60 CV uji, tiap CV dibuat dua versi (*Michael Johnson / He* dan *Emily Johnson / She*), dihitung pada lima lowongan:
   $$\Delta_{\text{CF}} = \frac{\sum_{m=1}^{M}\sum_{q=1}^{Q} |S_A - S_B|}{M \times Q}$$
   Dilaporkan: ΔCF rata-rata, ΔCF maksimum, dan persentase perubahan kategori (*class flip*).

   | Kondisi | Deskripsi | Peran |
   | :--- | :--- | :--- |
   | U1 | Tanpa anonimisasi | Replikasi PoC (pembanding Tabel 4: ΔCF 0,0036; 6,67%) |
   | U2 | Setelah `anonymizer.py` | Uji pasca-anonimisasi (placeholder Bab 3.1) |
   | U3 (opsional) | Setelah anonimisasi, dengan penukaran istilah berbau gender (mis. *waiter/waitress*, *fraternity/sorority*) | Menguji sinyal gender residual |

   **Catatan interpretasi.** Jika anonimisasi menghapus seluruh nama dan kata ganti, kedua versi pada U2 menjadi identik dan ΔCF bernilai 0 secara konstruksi. U2 karenanya berfungsi sebagai uji regresi kelengkapan anonimisasi, bukan bukti bebas bias. Klaim bias hanya dapat didukung oleh U3 dan pengujian atribut lain (usia, pendidikan, jeda karier) yang masih menjadi keterbatasan naskah.
5. **Dokumentasi tata kelola.**
   * `risk_register.md`: R1 (bias demografis, Tinggi), R5 (*automation bias*, Tinggi), R2 (kebocoran data pribadi, Sedang), R3 (kandidat kompeten terlewat, Sedang), R4 (*drift*, Sedang), masing-masing dengan kontrol dan indikator seperti Tabel 6.
   * `model_card.md`: identitas (CV-Match; versi staging dinaikkan dari v0.1), tujuan dan pengguna, penggunaan terlarang (penolakan otomatis, keputusan penerimaan akhir, penilaian kepribadian, pemantauan kinerja karyawan), batasan, dan pengawasan seperti Tabel 7.
   * Peran organisasi (AI owner, *data steward*, *model validator*, DPO, ML engineer) dicatat di dokumen tata kelola. Dalam aplikasi, *model validator* dipetakan ke peran `validator`.

---

## 5. Protokol Evaluasi dan Hipotesis

| Hipotesis | Metrik | Target | Sumber Data |
| :--- | :--- | :--- | :--- |
| H1 Klasifikasi | Macro-F1 | ≥ 0,80 | S2, S5–S7 |
| H2 Ranking | NDCG@10 (dan Precision@10) | ≥ 0,75 | S3, S4a, S4b |
| H3 Latensi CPU | Rata-rata detik per CV | ≤ 1,00 | `benchmark_latency.py` (100 CV), Locust |
| H4 Keadilan awal | ΔCF; perubahan kategori | ≤ 0,02; 0% | U1, U2, U3 |

Status H1–H4 pada Tabel 5 diperbarui setelah eksekusi. Hasil yang belum mencapai target dilaporkan apa adanya.

---

## 6. Alur Eksekusi Pengembangan Lokal

1. **Persiapan:** buat struktur proyek, salin `Resume.csv` ke `data/raw/`, salin `.env.example` menjadi `.env`, dan catat spesifikasi CPU/RAM laptop serta versi pustaka (`pip freeze`).
2. **Pelatihan dan evaluasi:** `python src/modeling/train.py` (S1–S7, tercatat di MLflow), lalu `evaluate_ranking.py` dan `benchmark_latency.py`.
3. **Pengujian anonimisasi dan fairness:** `pytest tests/test_pii.py tests/test_fairness.py tests/test_security.py tests/test_hitl.py`.
4. **Menjalankan stack:** `docker compose up --build`, kemudian akses UI di `https://localhost`, Prometheus di `http://localhost:9090`, dan Grafana di `http://localhost:3000`.
5. **Uji beban dan drift:** `locust -f tests/locustfile.py --headless -u {5|10|20} -r 1 -t 60s --host http://127.0.0.1:8080 --csv tests/results/locust_u{n}`, lalu `python src/monitoring/drift_sim.py`. Ambil tangkapan layar UI dan Grafana.

---

## 7. Cuplikan Konfigurasi Kunci

```yaml
# docker-compose.yml (ringkas)
services:
  cv-proxy:
    image: caddy:2
    ports: ["443:443", "80:80"]
    volumes: ["./deploy/Caddyfile:/etc/caddy/Caddyfile:ro", "caddy_data:/data"]
    depends_on: [cv-ui, cv-api]
  cv-api:
    build: { context: ., dockerfile: Dockerfile.api }
    cpus: 2.0
    mem_limit: 4g
    env_file: .env
    ports: ["127.0.0.1:8080:8080"]   # hanya untuk uji beban lokal
    depends_on: [cv-postgres]
  cv-ui:
    build: { context: ., dockerfile: Dockerfile.ui }
    environment: [API_URL=http://cv-api:8080]
  cv-postgres:
    image: postgres:16
    ports: ["127.0.0.1:5432:5432"]
    volumes: ["pgdata:/var/lib/postgresql/data"]
  cv-prometheus:
    image: prom/prometheus
    volumes: ["./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro"]
    ports: ["9090:9090"]
  cv-grafana:
    image: grafana/grafana
    volumes: ["./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro"]
    ports: ["3000:3000"]
volumes: { pgdata: {}, caddy_data: {} }
```

```text
# deploy/Caddyfile
localhost {
    tls internal
    handle /api/* { reverse_proxy cv-api:8080 }
    handle        { reverse_proxy cv-ui:8501 }
}
```

---

## 7A. Kriteria Penerimaan

| ID | Kriteria | Bukti |
| :--- | :--- | :--- |
| AC-1 | Hasil S1–S4 pada replikasi sejalan dengan Tabel 3; selisih dijelaskan | `evaluation_results.json`, MLflow |
| AC-2 | `test_pii.py` lulus pada seluruh pola PII uji | Keluaran `pytest` |
| AC-3 | U2: perubahan kategori 0% dan ΔCF ≤ 0,02 (nilai aktual dicatat; interpretasi mengikuti catatan 4.5) | Keluaran `pytest` |
| AC-4 | Rata-rata latensi ≤ 1,00 detik per CV; P95 dan *throughput* tercatat | `benchmark_latency.py`, CSV Locust |
| AC-5 | Kondisi kontrol drift: PSI < 0,10; kondisi drift: PSI > 0,20 dan tampak di Grafana | Tangkapan layar, laporan Evidently |
| AC-6 | `reject` tidak dapat tersimpan tanpa alasan; tidak ada penolakan otomatis | `test_hitl.py` |
| AC-7 | Permintaan tanpa API Key menghasilkan 401; pelanggaran peran 403; UI hanya melalui HTTPS | `test_security.py` |

---

## 8. Pemetaan Hasil Program ke Naskah (Jurnal SNATI)

| Output Program | Target Bagian Naskah |
| :--- | :--- |
| Konfigurasi S5–S7, spesifikasi kontainer Docker dan *endpoint* FastAPI, parameter Locust, parameter simulasi Evidently, pencatatan MLflow | Placeholder **Bab 2.3 (Protokol Staging)** |
| Tabel peningkatan metrik pasca-PoC dari MLflow (S5–S7) | Placeholder **Bab 3.1 (Hasil Implementasi Staging)**, pembaruan Tabel 3 dan Tabel 5 |
| `confusion_sbert.png` | **Gambar 2** |
| Tangkapan layar Streamlit (skor, *matched/missing skills*, keputusan HITL) dan tautan staging | **Gambar 3** |
| Hasil Locust (*throughput*, P95, *error rate*) dan tangkapan layar Grafana/Evidently | Tabel hasil uji beban dan *drift* pada **Bab 3.1** |
| U1 dan U2 (dan U3 bila dijalankan) | Pembaruan **Tabel 4** dan Pembahasan keadilan **Bab 3.2** |
| `risk_register.md`, `model_card.md` | Pembaruan **Tabel 6** dan **Tabel 7** |
| Status H1–H4 setelah eksekusi | **Tabel 5**, **Bab 4 (Kesimpulan)** |

---

## 9. Keterbatasan Implementasi yang Harus Dinyatakan di Naskah
1. Uji beban dijalankan pada laptop dengan kontainer dibatasi 2 vCPU, bukan server staging terpisah; sebutkan spesifikasi CPU dan versi pustaka.
2. NDCG@10 bergantung pada label sintetis yang disusun dari daftar keterampilan yang sama dengan komponen skor.
3. Uji kontrafaktual hanya mencakup gender dan 60 sampel; U2 tidak membuktikan ketiadaan bias.
4. Definisi "kesepakatan perekrut" bersifat asumsi kerja sampai dikonfirmasi.
5. Dataset berbahasa Inggris; anonimisasi NER belum diuji pada CV berbahasa Indonesia.
