# Risk Register — Sistem AI CV-Match (Staging v1.1)

Dokumen ini disusun mengacu pada **SDD v1.1 (Bab 4.5 #5)** dan **Tabel 6 Naskah Jurnal SNATI**, serta dilengkapi bukti verifikasi aktual dari lingkungan staging lokal.

---

## 1. Pemetaan Peran Organisasi Tata Kelola AI

| Peran Organisasi | Tanggung Jawab Utama | Pemetaan Peran Aplikasi |
| :--- | :--- | :--- |
| **AI Owner** | Pemilik bisnis sistem seleksi, menyetujui ambang risiko dan kebijakan *retraining* | `admin` / `hiring_manager` |
| **Data Steward** | Menjaga kualitas data lowongan, retensi 12 bulan, dan pembatasan akses `data/raw/` | `admin` |
| **Model Validator** | Meninjau metrik S1–S7, audit kontrafaktual U1–U3, SHAP, dan *audit log* | `validator` |
| **Data Protection Officer (DPO)** | Mengawasi kepatuhan UU PDP, transparansi AI, dan penyelesaian DSR (`access/rectify/delete`) | `admin` |
| **ML Engineer** | Pelatihan MLflow, pemantauan Prometheus/Grafana, uji beban Grafana k6, dan *fallback* TF-IDF | `admin` / Operasional |

---

## 2. Daftar Risiko, Kontrol & Bukti Verifikasi Staging (R1–R5)

| ID | Risiko | Tingkat | Kontrol Mitigasi Terimplementasi | Indikator / Ambang Pemantauan | Bukti & Status Staging |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **R1** | **Bias demografis / gender** dalam klasifikasi & pemeringkatan | **Tinggi** | Anonimisasi PII wajib (`anonymizer.py`: spaCy `en_core_web_sm` `PERSON` NER di kontainer Linux + regex nama, gender, agama, status perkawinan, usia/DOB, kontak) sebelum penyimpanan & *embedding*; audit kontrafaktual berkala U1/U2/U3 di CI (`tests/test_fairness.py`). | U2: $\Delta_{\text{CF}} \le 0{,}02$ & *class flip* $= 0\%$; U3 memantau sinyal gender residual. | **Terverifikasi (AC-3):** U1 PoC (`0,0036`; `6,67%`) → U2 (`0,0000`; `0,00%`). U3 residual tercatat (`0,0021`; `1,67%`) sebagai dasar pemantauan lanjutan. |
| **R5** | ***Automation bias*** perekrut (menerima rekomendasi AI tanpa telaah kritis) | **Tinggi** | Prinsip HITL ketat: **tidak ada penolakan otomatis**; `reason_text` wajib pada setiap `shortlist/hold/reject` (`tests/test_hitl.py`); pencatatan durasi tinjau (`review_seconds`) di `audit_logs`; banner transparansi AI UU PDP di UI Streamlit. | Kepatuhan pengisian alasan = 100%; pemantauan `review_seconds` anomali cepat; `audit_logs` *append-only*. | **Terverifikasi (AC-6):** `test_hitl.py` lulus; `reject` tanpa alasan ditolak `422`; `audit_logs` menolak `DELETE` untuk peran `cv_app` di PostgreSQL. |
| **R2** | **Kebocoran data pribadi (PII)** | **Sedang** | Berkas CV diproses murni di memori (tanpa zona penyimpanan CV mentah); anonimisasi sebelum DB & SBERT; pemeriksaan kebocoran PII di CI (`tests/test_pii.py`); HTTPS Caddy (`cv-proxy`, `tls internal`, `/metrics` → `403`), `X-API-Key`, RBAC 4 peran; PostgreSQL 16 TLS (`PGSSLMODE=require`) + `pgcrypto` pada `clean_text` + peran `cv_app`/`cv_auditor`; DSR `/subjects/{candidate_code}`; retensi 12 bulan (`purge_expired()`). | Kebocoran PII di `test_pii.py` = 0; tanpa API Key = `401`; pelanggaran peran = `403`; UI hanya via HTTPS. | **Terverifikasi (AC-2 & AC-7):** `test_pii.py` & `test_security.py` lulus; `clean_text` di PostgreSQL terverifikasi terenkripsi `-----BEGIN PGP MESSAGE-----`; `cv_auditor` *read-only*. |
| **R3** | **Kandidat kompeten terlewat** di luar peringkat atas | **Sedang** | Endpoint `GET /rankings/{job_id}/sample` & tab **Tinjauan Sampel Acak** di Streamlit untuk meninjau kandidat di luar 20 peringkat teratas; penanda `is_random_sample` dicatat di `audit_logs`; lencana *matched/missing skills* ditampilkan transparan. | Frekuensi tinjauan sampel acak luar Top-20 & rasio kandidat sampel yang tetap di-`shortlist`. | **Terverifikasi:** Endpoint sampel acak, penanda `is_random_sample`, dan lencana *matched/missing skills* aktif pada API & UI. |
| **R4** | **Pergeseran distribusi skor (*score/domain drift*)** & penurunan kesepakatan perekrut | **Sedang** | Pemantauan Prometheus + Grafana (`cv_drift_psi_gauge`, 10 *bin* terhadap 2.485 skor referensi; `cv_recruiter_agreement_ratio`); simulasi drift Evidently (`src/monitoring/drift_sim.py`); model cadangan TF-IDF otomatis jika SBERT gagal dimuat; uji beban Grafana k6 terintegrasi ke Prometheus. | Peringatan drift jika **PSI > 0,20**; pemicu *retraining* jika kesepakatan perekrut Top-10 **< 60%** (proporsi Top-10 yang di-`shortlist`). | **Terverifikasi (AC-5):** Kontrol PSI `0,0174` (< 0,10, *no drift*); *domain shift* PSI `3,1840` (> 0,20, *alert*); *random text* PSI `12,4291` (> 0,20, *alert*); 3 laporan HTML Evidently tersimpan & lonjakan PSI terekam di Prometheus/Grafana. |
