# Panduan Deploy 100% Gratis di Streamlit Community Cloud (Mode Standalone)

Aplikasi **CV-Match SBERT** kini mendukung **Mode Standalone (*in-process*)** sehingga seluruh fitur — UI Streamlit, mesin inferensi **SBERT `all-MiniLM-L6-v2` + `LinearSVC`**, ekstraksi PDF/DOCX (`PyMuPDF`), anonimisasi PII, **Local SHAP & Skill Checklist**, **Dashboard Perekrut**, **Tab Analitik Model & Audit Fairness**, dan **Hak Subjek Data UU PDP** — berjalan langsung di **Streamlit Community Cloud (`share.streamlit.io`)** secara **100% gratis tanpa kartu kredit dan tanpa server backend terpisah**.

---

## Langkah Deploy (3 Menit Saja)

1. Buka **[https://share.streamlit.io](https://share.streamlit.io)** dan login dengan akun GitHub Anda (`philipsimamora`).
2. Klik **Create app** → **Deploy a public app from GitHub**:
   - **Repository:** `philipsimamora/cv-ranking-sbert`
   - **Branch:** `main`
   - **Main file path:** `src/ui/app.py`
   - **App URL (opsional):** mis. `cv-ranking-sbert`
3. Klik **Advanced settings**:
   - **Python version:** pilih **`3.12`** *(penting agar cocok dengan wheel `torch==2.6.0+cpu` dan `scikit-learn==1.6.1`)*
   - **Secrets (Opsional):**
     - **Tanpa Secrets (Paling Cepat):** langsung kosongkan saja → aplikasi otomatis memakai **SQLite bawaan** dan mengisi **5 lowongan + 30 CV uji asli teranonimkan + 6 keputusan HITL** sehingga semua grafik langsung tampil penuh!
     - **Dengan Neon PostgreSQL Permanen (Opsional, Gratis):** buat database gratis di [https://neon.tech](https://neon.tech), lalu tempel di Secrets:
       ```toml
       DATABASE_URL = "postgresql://neondb_owner:...@ep-xxxx.aws.neon.tech/neondb?sslmode=require"
       PGCRYPTO_KEY = "cvrank-prod-pgcrypto-key-32chars"
       JWT_SECRET = "cvrank-prod-jwt-secret-64chars"
       ```
4. Klik **Deploy!** dan tunggu proses instalasi (~2–3 menit pada build pertama).

---

## Akun Login Demo (RBAC 4 Peran)

| Peran | Username | Password | Akses Tab |
| :--- | :--- | :--- | :--- |
| **Admin / DPO** | `admin` | `admin123!` | Semua Tab (Lowongan, Dashboard Perekrut, Sampel Acak, Analitik & Fairness, Hak Subjek Data) |
| **Perekrut** | `recruiter` | `recruiter123!` | Dashboard Perekrut (HITL) & Tinjauan Sampel Acak luar Top-20 |
| **Hiring Manager** | `hiring_manager` | `hm123!` | Manajemen Lowongan |
| **Validator** | `validator` | `validator123!` | Analitik Model & Audit Fairness |

---

## Catatan Arsitektur Dual-Mode
- **Pada Streamlit Community Cloud (`API_URL` kosong):** otomatis menjalankan **Mode Standalone** (*in-process* FastAPI + SBERT melalui `@st.cache_resource`) dengan dependensi CPU-only dari `src/ui/requirements.txt`.
- **Pada Docker Compose Lokal (`API_URL=http://cv-api:8080`):** tetap berjalan sebagai *thin client* ke 6 kontainer (`Caddy + FastAPI + Streamlit + PostgreSQL + Prometheus + Grafana`) tanpa perubahan apa pun.
