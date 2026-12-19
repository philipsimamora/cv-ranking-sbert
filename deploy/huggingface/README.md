---
title: CV-Match SBERT API
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# CV-Match SBERT FastAPI Backend

Backend layanan klasifikasi & pemeringkatan CV berbasis Sentence-BERT (`all-MiniLM-L6-v2`) + `LinearSVC` (dengan fallback `TF-IDF`), anonimisasi PII (`Regex + spaCy NER`), dan PostgreSQL (`pgcrypto`).

## Required Space Secrets
Tambahkan pada **Settings → Variables and secrets → New secret**:
- `DATABASE_URL`: Connection string PostgreSQL dari Neon / Supabase (format `postgresql://...`)
- `API_KEY`: Kunci API acak (harus sama persis dengan `API_KEY` di Streamlit Cloud Secrets)
- `JWT_SECRET`: Kunci rahasia JWT (string acak minimal 32 karakter)
- `PGCRYPTO_KEY`: Kunci enkripsi simetris untuk kolom `clean_text`

## Endpoints
- `GET /` — Status layanan
- `GET /health` — Health check DB & model aktif
- `GET /docs` — Swagger / OpenAPI dokumentasi interaktif
