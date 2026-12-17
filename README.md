# CV-Match SBERT — Sistem Klasifikasi & Pemeringkatan CV Otomatis (Staging)

Implementasi cetak biru **Software Design Document (SDD) v1.1** mengikuti **Arsitektur Solusi AI Lima Lapisan** ([arsitektur_ai_cv.drawio](arsitektur_ai_cv.drawio)) untuk melengkapi Protokol Staging dan Hasil Implementasi Staging pada Naskah Jurnal SNATI.

## Arsitektur 5 Lapisan & Layanan Docker (6 Kontainer)

| Kontainer | Port | Lapisan & Peran |
| :--- | :---: | :--- |
| `cv-proxy` (Caddy 2, `tls internal`) | `443` (HTTPS), `80` | **Layer 5**: Enkripsi transmisi HTTPS ke UI & `/api/*`, memblokir akses eksternal `/metrics` (`403`) |
| `cv-ui` (Streamlit, tanpa `torch`) | internal `8501` | **Layer 3**: Antarmuka web Human-in-the-Loop (HITL) dengan RBAC & banner transparansi UU PDP |
| `cv-api` (FastAPI + Uvicorn, `2 vCPU`, `4 GB`) | `127.0.0.1:8080` | **Layer 1, 2, 3, 5**: Ekstraksi in-memory, anonimisasi PII, SBERT 384-d, klasifikasi/ranking, XAI, API Key, RBAC, metrik Prometheus |
| `cv-postgres` (PostgreSQL 16 + TLS + `pgcrypto`) | `127.0.0.1:5432` | **Layer 1 & 5**: Data teranonimkan (`clean_text` terenkripsi `pgcrypto`), vektor, *append-only* `audit_logs`, peran `cv_app` & `cv_auditor` |
| `cv-prometheus` | `9090` | **Layer 4**: Scrape metrik `cv-api` (`/metrics`) & penerima *remote-write* uji beban Grafana k6 |
| `cv-grafana` | `3000` | **Layer 4**: Dasbor operasional 6 panel (Latensi P50/P95, Permintaan/Galat, Skor, PSI Drift, Kesepakatan Perekrut, k6) |

## Struktur Dependensi (Terpisah per Peran)

* `requirements-api.txt`: Dependensi runtime ramping untuk kontainer `cv-api` (FastAPI, PyMuPDF + fallback `pdfplumber`, spaCy, SBERT/scikit-learn, SHAP, Prometheus; tanpa `streamlit`, `mlflow`, `evidently`, `xgboost`, `pytest`).
* `requirements-ui.txt`: Dependensi thin client `cv-ui` (`streamlit`, `plotly`, `pandas`, `requests`; tanpa `torch` maupun `matplotlib`).
* `requirements.txt`: Dependensi penuh untuk pengembangan lokal, pelatihan S1–S7 (`mlflow`, `xgboost`), simulasi drift (`evidently`), dan CI (`pytest`, `ruff`).

## Alur Eksekusi Lokal

1. **Persiapan lingkungan (`.venv`):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m spacy download en_core_web_sm
   ```
2. **Pelatihan & Evaluasi (S1–S7 + MLflow, Ranking S3/S4a/S4b, Benchmark Latensi):**
   ```powershell
   .\.venv\Scripts\python.exe -m src.modeling.train
   .\.venv\Scripts\python.exe -m src.modeling.evaluate_ranking
   .\.venv\Scripts\python.exe -m src.modeling.benchmark_latency
   ```
3. **Pengujian Otomatis (PII, Fairness U1–U3, Security, HITL):**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests/test_pii.py tests/test_fairness.py tests/test_security.py tests/test_hitl.py
   ```
4. **Menjalankan Stack Docker (6 Kontainer):**
   ```powershell
   docker compose up --build -d
   ```
   * UI HITL (HTTPS): `https://localhost`
   * Prometheus: `http://localhost:9090`
   * Grafana: `http://localhost:3000` (`admin` / lihat `.env`)
5. **Uji Beban (Grafana k6 → Prometheus & Grafana):**
   ```powershell
   docker run --rm --network cv-ranking-sbert_default `
     -e API_URL=http://cv-api:8080 `
     -e VUS=5 -e DURATION=60s `
     -e K6_PROMETHEUS_RW_SERVER_URL=http://cv-prometheus:9090/api/v1/write `
     -v "${PWD}/tests:/scripts" `
     grafana/k6 run --out experimental-prometheus-rw /scripts/loadtest_k6.js
   ```
6. **Simulasi Drift & Laporan Evidently:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.monitoring.drift_sim --pause 6
   ```

## Akun Demo Staging (RBAC)

| Username | Password | Peran |
| :--- | :--- | :--- |
| `hiring_manager` | `hm123!` | Kelola lowongan & keterampilan wajib |
| `recruiter` | `recruiter123!` | Unggah CV, peringkat, sampel acak luar Top-20, keputusan HITL |
| `validator` | `validator123!` | Evaluasi S1–S7, audit fairness U1–U3, SHAP/TF-IDF, *audit log* |
| `admin` | `admin123!` | Seluruh fitur + Hak Subjek Data UU PDP (`/subjects/{candidate_code}`) + purge retensi |

## Dokumentasi Tata Kelola

* [Model Card](docs/model_card.md)
* [Risk Register](docs/risk_register.md)
* [Software Design Document](software-design-document.md)
