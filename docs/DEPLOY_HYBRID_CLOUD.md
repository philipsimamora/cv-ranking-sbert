# Panduan Deploy Hybrid Gratis (Streamlit Cloud + Hugging Face Spaces + Neon PostgreSQL)

Arsitektur 5 lapisan tetap terpisah persis seperti SDD dengan biaya **$0/bulan**:

```
Browser (HTTPS)
   │
   ▼
[Streamlit Community Cloud]  ── src/ui/app.py (5 paket ringan di src/ui/requirements.txt)
   │  HTTPS + X-API-Key + JWT
   ▼
[Hugging Face Spaces Docker] ── cv-api FastAPI + SBERT all-MiniLM-L6-v2 + LinearSVC (2 vCPU / 16 GB RAM)
   │  PostgreSQL TLS + pgcrypto
   ▼
[Neon / Supabase PostgreSQL] ── Database gratis permanen (tables + pgcrypto dibuat otomatis saat startup)
```

---

## Tahap 1 — Buat Database PostgreSQL Gratis di Neon

1. Buka [https://neon.tech](https://neon.tech) dan login menggunakan akun GitHub Anda.
2. Klik **Create Project**:
   - **Project name:** `cv-ranking-sbert`
   - **Region:** pilih `Asia Pacific (Singapore)` agar latensi rendah dari Indonesia.
3. Setelah proyek siap, klik **Connect** → salin **Connection string** (format: `postgresql://neondb_owner:...@ep-xxxx.ap-southeast-1.aws.neon.tech/neondb?sslmode=require`).
4. Simpan string ini sebagai nilai **`DATABASE_URL`** untuk Tahap 2.
   > *Catatan:* Ekstensi `pgcrypto`, seluruh tabel (`users`, `jobs`, `resumes`, `rankings`, `audit_logs`, `data_subject_requests`), 4 akun demo RBAC, dan 5 lowongan sintetis akan **dibuat otomatis** oleh `cv-api` saat pertama kali menyala.

---

## Tahap 2 — Deploy Backend `cv-api` ke Hugging Face Spaces (Docker Gratis)

1. Buka [https://huggingface.co/new-space](https://huggingface.co/new-space) dan buat Space baru:
   - **Space name:** `cv-ranking-api`
   - **Space SDK:** pilih **Docker** → template **Blank**
   - **Hardware:** `CPU basic · 2 vCPU · 16 GB` (**Free**)
   - **Visibility:** **Public** *(wajib Public agar Streamlit Cloud dapat mengakses URL API tanpa HF token)*
2. Pada tab **Settings → Variables and secrets**, tambahkan 4 **Secrets** berikut:
   | Name | Contoh Nilai (ganti dengan string acak Anda) |
   | :--- | :--- |
   | `DATABASE_URL` | `postgresql://neondb_owner:...@ep-xxxx.aws.neon.tech/neondb?sslmode=require` |
   | `API_KEY` | `cvrank-prod-apikey-ganti-dengan-acak-64-karakter` |
   | `JWT_SECRET` | `cvrank-prod-jwt-ganti-dengan-acak-64-karakter` |
   | `PGCRYPTO_KEY` | `cvrank-prod-pgcrypto-ganti-dengan-acak-32-karakter` |
3. Dari terminal lokal di folder proyek, siapkan bundle bersih (sudah otomatis menyertakan `models/sbert_improved.joblib` dan `models/tfidf_baseline.joblib`):
   ```powershell
   .\.venv\Scripts\python.exe deploy/huggingface/prepare_hf_bundle.py
   ```
4. Upload isi folder `.hf_space_build/` ke Hugging Face Space Anda (pilih salah satu cara):
   - **Cara A (via Git + Hugging Face Access Token `Write`):**
     ```powershell
     cd .hf_space_build
     git init -b main
     git lfs install
     git lfs track "*.joblib"
     git add .gitattributes .
     git commit -m "deploy: CV-Match SBERT FastAPI backend"
     git remote add space https://huggingface.co/spaces/<HF_USERNAME>/cv-ranking-api
     git push --force space main
     ```
   - **Cara B (tanpa Git):** Buka tab **Files → Add file → Upload files** pada halaman Space dan unggah isi folder `.hf_space_build/`.
5. Tunggu build selesai (~3–5 menit) hingga status berubah menjadi **Running**.
6. Uji endpoint health di browser:
   ```
   https://<HF_USERNAME>-cv-ranking-api.hf.space/health
   ```
   Pastikan muncul JSON: `{"status": "ok", "db_ok": true, "model_version": "s5_sbert_linearsvc_v1", "using_fallback": false}`.

---

## Tahap 3 — Deploy Frontend Streamlit ke Streamlit Community Cloud

1. Buka [https://share.streamlit.io](https://share.streamlit.io) dan login menggunakan GitHub (`philipsimamora`).
2. Klik **Create app → Deploy a public app from GitHub**:
   - **Repository:** `philipsimamora/cv-ranking-sbert`
   - **Branch:** `main`
   - **Main file path:** `src/ui/app.py`
   > *Otomatis:* Streamlit Cloud akan membaca `src/ui/requirements.txt` (hanya 5 paket ringan) sehingga build selesai dalam ~30 detik.
3. Sebelum klik Deploy, buka **Advanced settings → Secrets** dan masukkan:
   ```toml
   API_URL = "https://<HF_USERNAME>-cv-ranking-api.hf.space"
   API_KEY = "cvrank-prod-apikey-ganti-dengan-acak-64-karakter"
   ```
   *(Pastikan `API_KEY` sama persis dengan yang dimasukkan pada Secrets Hugging Face Spaces!)*
4. Klik **Deploy!**. Setelah aplikasi terbuka, login menggunakan akun demo staging:
   - `admin` / `admin123!` *(akses semua tab)*
   - `recruiter` / `recruiter123!` *(Dashboard Perekrut HITL & Sampel Acak)*
   - `hiring_manager` / `hm123!` *(Manajemen Lowongan)*
   - `validator` / `validator123!` *(Analitik Model & Audit Fairness)*

---

## Tahap 4 (Opsional) — Isi Data 497 CV Uji Asli ke Neon DB

Agar **Dashboard Perekrut** langsung menampilkan grafik Top-10, Histogram Skor, SHAP, dan Donut Chart HITL tanpa perlu unggah CV satu per satu secara manual, Anda dapat mengisi 497 sampel CV teranonimkan dari laptop ke Neon DB (~3 MB, sangat aman untuk kuota gratis 512 MB Neon). Pastikan Tahap 2 sudah **Running** agar 5 lowongan sintetis sudah terbentuk di Neon terlebih dahulu:

```powershell
$env:DATABASE_URL="postgresql://neondb_owner:...@ep-xxxx.aws.neon.tech/neondb?sslmode=require"
$env:PGCRYPTO_KEY="cvrank-prod-pgcrypto-ganti-dengan-acak-32-karakter"
.\.venv\Scripts\python.exe -m src.data.seed_real_test_pdfs
```
