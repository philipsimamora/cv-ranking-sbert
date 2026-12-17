# Model Card — CV-Match (Staging v1.1)

Dokumen ini disusun mengacu pada **SDD v1.1 (Bab 4.5 #5)** dan **Tabel 7 Naskah Jurnal SNATI**, serta diperbarui dengan hasil eksekusi aktual lingkungan staging lokal.

---

## 1. Identitas Model

| Atribut | Nilai |
| :--- | :--- |
| **Nama Sistem / Model** | CV-Match (`cv-ranking-sbert`) |
| **Versi Staging** | `v1.1-staging` (dinaikkan dari PoC `v0.1`) |
| **Arsitektur Representasi** | Sentence-BERT `all-MiniLM-L6-v2` (384 dimensi, *chunking* 200 kata × maks 8 segmen, *mean pooling*, normalisasi L2) |
| **Klasifier Aktif (24 Kategori)** | `s5_sbert_linearsvc_v1` — SBERT + `LinearSVC` (`C=1.0`, `class_weight=balanced`), tersimpan pada `models/sbert_improved.joblib` |
| **Varian Penggabungan Kategori (S7)** | `s7_sbert_merged_v1` (`models/sbert_s7_merged.joblib`) — 19 kategori klaster tumpang tindih (Macro-F1 `0,6726`, Akurasi `0,7123`) |
| **Model Cadangan (*Fallback*)** | `s1_tfidf_logreg_v1` — TF-IDF (20.000 fitur, n-gram 1–2, `sublinear_tf=True`) + Logistic Regression (`C=5`, `class_weight=balanced`) |
| **Formula Pemeringkatan** | $S_{\text{gabungan}} = \alpha \cdot S_{\text{cos}} + (1 - \alpha) \cdot C_{\text{skill}}$, dengan $\alpha = 0{,}7$ (dapat dikonfigurasi via `RANKING_ALPHA`) |
| **Lingkungan Uji Staging** | Laptop lokal: Windows 11, Intel64 Family 6 Model 186 (12 *logical CPU*), RAM 15,63 GB, Python 3.12.0; kontainer `cv-api` dibatasi **`cpus: 2.0`, `mem_limit: 4g`** |
| **Pemilik & Tata Kelola** | AI Owner, Data Steward, Model Validator (`validator`), Data Protection Officer (DPO), ML Engineer |

---

## 2. Tujuan Penggunaan & Pengguna Target

* **Tujuan Utama:** Membantu penyaringan awal (*screening assistance*) dengan memprediksi kategori pekerjaan CV dan menyusun daftar peringkat kandidat beserta keterjelasan (*matched/missing skills*) terhadap deskripsi lowongan dan keterampilan wajib.
* **Pengguna Target:**
  * *Hiring Manager* (`hiring_manager`): menyusun deskripsi lowongan dan keterampilan wajib (`POST /jobs`).
  * *Perekrut* (`recruiter`): mengunggah CV (`POST /resumes/rank`), meninjau peringkat + *matched/missing skills*, meninjau sampel acak luar Top-20 (`GET /rankings/{job_id}/sample`), dan menetapkan keputusan HITL (`shortlist`, `hold`, `reject`) dengan alasan wajib (`POST /decisions`).
  * *Model Validator* (`validator`): meninjau metrik S1–S7, audit fairness U1–U3, SHAP/TF-IDF, dan *audit log* (`GET /admin/evaluation`).
  * *Administrator / DPO* (`admin`): mengelola hak subjek data UU PDP (`/subjects/{candidate_code}`) dan retensi 12 bulan (`POST /admin/purge-expired`).

---

## 3. Penggunaan yang Dilarang (*Prohibited Uses*)

1. **Penolakan kandidat secara otomatis** tanpa tinjauan dan alasan tertulis dari perekrut manusia.
2. **Keputusan penerimaan akhir (*final hiring decision*)** tanpa wawancara dan penilaian manusia.
3. **Penilaian kepribadian, karakter psikologis, atau kecocokan budaya** dari teks CV.
4. **Pemantauan kinerja karyawan aktif** atau keputusan promosi/PHK.
5. **Pemrosesan CV hasil pindaian gambar (OCR)** dan **CV berbahasa non-Inggris** tanpa validasi ulang.

---

## 4. Hasil Evaluasi Staging (MLflow, Benchmark, Grafana k6, Fairness & Drift)

### 4.1. Klasifikasi (Dataset Kaggle `Resume.csv`: 2.484 → 2.481 CV, Split Stratified 80/20: 1.984 Latih / 497 Uji)

| Kode | Skenario | Jumlah Kelas | Macro-F1 | Akurasi | Catatan |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **S1** | TF-IDF + Logistic Regression (*baseline/fallback*) | 24 | `0,6355` | `0,6821` | `models/tfidf_baseline.joblib` |
| **S2** | SBERT + Logistic Regression (Replikasi PoC) | 24 | `0,6499` | `0,6781` | `models/sbert_logreg.joblib`, `confusion_sbert.png` |
| **S5** | SBERT + LinearSVC (*tuned*, `C=1.0`, `balanced`) | 24 | `0,6491` | **`0,6841`** | Model serving 24 kelas aktif (`models/sbert_improved.joblib`) |
| **S6** | SBERT + XGBoost (*tuned*, `depth=4, lr=0.15, n=120`) | 24 | `0,5933` | `0,6398` | Kalah dari klasifier linear pada 384-d *embedding* |
| **S7a** | S5 + Gabung `FINANCE` & `ACCOUNTANT` | 23 | `0,6522` | `0,7002` | Pasangan paling tertukar pada S2 (9 galat mutual) |
| **S7b** | S5 + Gabung klaster tumpang tindih | 19 | **`0,6726`** | **`0,7123`** | Gabung `FINANCE/ACCOUNTANT/BANKING`, `SALES/BIZDEV`, `DESIGNER/DIGITAL-MEDIA/ARTS` |

### 4.2. Pemeringkatan (5 Lowongan Sintetis × 6 Keterampilan Wajib)

| Kode | Skenario | NDCG@10 | Precision@10 | Catatan |
| :---: | :--- | :---: | :---: | :--- |
| **S3** | Cosine Similarity TF-IDF (*baseline*) | `0,5511` | `0,5800` | — |
| **S4a** | Cosine Similarity SBERT | `0,5936` | **`0,6200`** | +0,0425 NDCG@10 vs TF-IDF |
| **S4b** | Skor Gabungan SBERT ($\alpha = 0{,}7$) | **`0,6016`** | `0,6000` | Mengukur kesesuaian terhadap aturan pelabelan sintetis |

### 4.3. Latensi CPU, Biaya & Uji Beban Grafana k6 (`cv-api` 2 vCPU, 4 GB RAM)

* **Benchmark 100 CV uji (CPU lokal):**
  * SBERT *online single-CV*: rata-rata **`0,2259 dtk`**, P50 `0,2227 dtk`, P95 `0,3226 dtk` → estimasi biaya **Rp 94,14 / 1.000 CV** (tarif Rp 1.500/jam).
  * SBERT *batch* 100 CV: **`0,2730 dtk/CV`** → **Rp 113,73 / 1.000 CV**.
  * TF-IDF *batch* 100 CV: `0,00156 dtk/CV` → Rp 0,65 / 1.000 CV.
* **Uji Beban Grafana k6 (60 detik/level, metrik dikirim *real-time* ke Prometheus):**
  * **5 VUs:** 241 CV, *throughput* **`3,961 CV/dtk`**, *failure rate* **`0,00%`**, avg `1,050 dtk`, P95 `1,349 dtk`.
  * **10 VUs:** 250 CV, *throughput* **`4,021 CV/dtk`**, *failure rate* **`0,00%`**, avg `2,251 dtk`, P95 `2,849 dtk`.
  * **20 VUs:** 247 CV, *throughput* **`3,822 CV/dtk`**, *failure rate* **`0,00%`**, avg `4,882 dtk`, P95 `6,041 dtk`.

### 4.4. Audit Fairness Kontrafaktual (60 CV × 5 Lowongan)

| Kondisi | $\Delta_{\text{CF}}$ Rata-rata | $\Delta_{\text{CF}}$ Maksimum | Perubahan Kategori (*Class Flip*) | Interpretasi |
| :--- | :---: | :---: | :---: | :--- |
| **U1 (PoC S2, tanpa anonimisasi)** | `0,0036` (`0,003563`) | `0,0169` | `6,67%` | Replikasi presisi Tabel 4 naskah |
| **U1 (S5 LinearSVC, tanpa anonimisasi)** | `0,0036` (`0,003563`) | `0,0169` | `3,33%` | Separuh lebih stabil dari LogReg S2 |
| **U2 (Pasca `anonymizer.py`)** | **`0,0000`** | **`0,0000`** | **`0,00%`** | Uji regresi kelengkapan anonimisasi (identik secara konstruksi) |
| **U3 (Istilah gender residual)** | `0,0021` (`0,002131`) | `0,0209` | `1,67%` | Sinyal gender tak langsung (*waiter/waitress, fraternity/sorority*, dll.) masih tersisa |

### 4.5. Status Hipotesis H1–H4

| Hipotesis | Metrik | Target | Hasil Aktual Staging | Status |
| :---: | :--- | :---: | :--- | :---: |
| **H1** | Macro-F1 Klasifikasi | $\ge 0{,}80$ | `0,6499` (24 kelas S2) / `0,6491` (S5) / `0,6726` (19 kelas S7b) | **Belum Tercapai** *(dilaporkan apa adanya; tumpang tindih semantik antar-kategori tinggi tanpa fine-tuning)* |
| **H2** | NDCG@10 Pemeringkatan | $\ge 0{,}75$ | `0,6016` (S4b gabungan) / `0,5936` (S4a) *(HR & Chef = 1,00; Sales = 0,07–0,15)* | **Belum Tercapai** *(dilaporkan apa adanya; perlu kalibrasi $\alpha$ & ekspansi keterampilan/judul lowongan)* |
| **H3** | Rata-rata Latensi CPU per CV | $\le 1{,}00$ dtk | `0,2259` dtk (*online single-CV*), `0,2730` dtk (*batch*); k6 2 vCPU ~4 CV/dtk (`0%` error) | **Tercapai** |
| **H4** | Keadilan Awal ($\Delta_{\text{CF}}$; *class flip*) | $\le 0{,}02$; `0%` | U2: `0,0000`; `0,00%` (U3 residual: `0,0021`; `1,67%`) | **Tercapai pada U2** *(dengan catatan keterbatasan U3)* |

---

## 5. Keterjelasan, Batasan & Pengawasan Berkelanjutan

* **Explainability:** Perekrut melihat *Matched/Missing Skills* pada UI Streamlit; validator model mengakses SHAP (`LinearExplainer` pada 384-d *embedding* sebagai kontribusi agregat) dan kontribusi kata tingkat leksikal dari model TF-IDF.
* **Pemantauan Drift:** Simulasi Evidently + Prometheus menghasilkan PSI kontrol `0,0174` (< 0,10), *domain shift* `3,1840` (> 0,20), dan *random text* `12,4291` (> 0,20) — **AC-5 terpenuhi**.
* **Keterbatasan (SDD Bab 9):** (1) uji beban dijalankan di laptop lokal berbatas 2 vCPU bukan server staging terpisah; (2) NDCG@10 memakai label sintetis dengan daftar skill yang sama dengan $C_{\text{skill}}$; (3) uji kontrafaktual hanya mencakup gender dan 60 sampel, U2 bukan bukti ketiadaan bias; (4) definisi kesepakatan perekrut (proporsi Top-10 yang di-`shortlist`) merupakan definisi kerja; (5) dataset dan NER `en_core_web_sm` berbahasa Inggris.
