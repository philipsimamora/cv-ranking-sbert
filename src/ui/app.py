"""Layer 3: Streamlit Human-in-the-Loop (HITL) Web Application.

Thin client communicating strictly with cv-api over internal network (no torch loaded).
Includes full interactive analytics dashboards:
- Dashboard Perekrut: KPI Metric Cards, Top-10 Horizontal Stacked Bar Chart,
  Score Distribution Histogram, HITL Progress Donut Chart, Top-3 Category
  Probability Horizontal Bar Chart, Local SHAP Bar Chart & Skill Checklist.
- Tab Analitik Model & Audit Fairness: Normalized Confusion Matrix Heatmap,
  Grouped Bar Chart Perbandingan Model (S1-S7 & Ranking S3-S4b),
  Grouped Bar Chart Uji Kontrafaktual Gender (Pra vs Pasca-Anonimisasi U1/U2/U3).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Ensure repository root is importable when running `streamlit run src/ui/app.py` on Streamlit Cloud
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _get_secret(key: str, default: str = "") -> str:
    """Read from Streamlit Cloud secrets first, then environment variables."""
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


API_URL = _get_secret("API_URL", "").strip().rstrip("/")
API_KEY = _get_secret("API_KEY", "cvrank-staging-apikey-9f4e2a7c8b1d3e5f6a0c2d4e6f8a1b3c")
STANDALONE_MODE = (not API_URL) or (API_URL.lower() == "local")


@st.cache_resource(show_spinner="Memuat model Sentence-BERT & inisialisasi basis data...")
def _get_standalone_client():
    """Boot the FastAPI backend in-process for 100% free Streamlit Community Cloud hosting."""
    for secret_key in ("DATABASE_URL", "API_KEY", "JWT_SECRET", "PGCRYPTO_KEY"):
        val = _get_secret(secret_key, "")
        if val:
            os.environ[secret_key] = val

    if not os.environ.get("DATABASE_URL"):
        sqlite_path = Path(tempfile.gettempdir()) / "cv_ranking_demo.sqlite"
        os.environ["DATABASE_URL"] = f"sqlite:///{sqlite_path.as_posix()}"

    os.environ.setdefault("AUTO_SEED_DEMO", "true")

    from fastapi.testclient import TestClient
    from src.api.main import app as fastapi_app

    client = TestClient(fastapi_app)
    client.__enter__()
    return client


def api_request(method: str, path: str, **kwargs):
    """Unified HTTP dispatcher supporting both Docker remote cv-api and Streamlit Cloud standalone mode."""
    if STANDALONE_MODE:
        kwargs.pop("timeout", None)
        return _get_standalone_client().request(method, path, **kwargs)
    return requests.request(method, f"{API_URL}{path}", **kwargs)

st.set_page_config(
    page_title="CV-Match SBERT — Staging HITL",
    page_icon="CV",
    layout="wide",
)

st.markdown(
    """
    <style>
    .uupdp-banner {
        background-color: #EFF6FF;
        border-left: 4px solid #1D4ED8;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 16px;
        color: #0F172A;
        font-size: 0.92rem;
    }
    .badge-match {
        display: inline-block;
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
        border-radius: 999px;
        padding: 3px 10px;
        margin: 2px 4px 2px 0;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .badge-miss {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
        border-radius: 999px;
        padding: 3px 10px;
        margin: 2px 4px 2px 0;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .checklist-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 14px;
        color: #0F172A;
    }
    .check-item {
        padding: 4px 0;
        font-size: 0.9rem;
        border-bottom: 1px dashed #E2E8F0;
    }
    .check-item:last-child { border-bottom: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_headers(token: str | None = None) -> dict[str, str]:
    headers = {"X-API-Key": API_KEY}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def render_skill_badges(matched: list[str], missing: list[str]) -> None:
    matched_html = "".join(f'<span class="badge-match">✓ {s}</span>' for s in matched) or "<em>Tidak ada</em>"
    missing_html = "".join(f'<span class="badge-miss">✗ {s}</span>' for s in missing) or "<em>Lengkap</em>"
    st.markdown(f"**Matched Skills:** {matched_html}", unsafe_allow_html=True)
    st.markdown(f"**Missing Skills:** {missing_html}", unsafe_allow_html=True)


def render_skill_checklist(matched: list[str], missing: list[str]) -> None:
    total = len(matched) + len(missing)
    pct = (len(matched) / total * 100.0) if total else 0.0
    st.progress(min(1.0, pct / 100.0), text=f"Cakupan Keterampilan Wajib: {len(matched)}/{total} ({pct:.0f}%)")
    rows_html = []
    for s in matched:
        rows_html.append(
            f'<div class="check-item"><span style="color:#166534;font-weight:700;">☑</span> '
            f'<strong>{s}</strong> <span style="color:#166534;font-size:0.8rem;">(Terpenuhi)</span></div>'
        )
    for s in missing:
        rows_html.append(
            f'<div class="check-item"><span style="color:#991B1B;font-weight:700;">☐</span> '
            f'<span>{s}</span> <span style="color:#991B1B;font-size:0.8rem;">(Belum Ditemukan)</span></div>'
        )
    st.markdown(f'<div class="checklist-box">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def init_session() -> None:
    for key, default in {
        "token": None,
        "username": None,
        "role": None,
        "review_start_ts": {},
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default


init_session()

# ---- UU PDP Transparency Banner ----
st.title("CV-Match SBERT — Sistem Klasifikasi & Pemeringkatan CV (HITL)")
st.markdown(
    """
    <div class="uupdp-banner">
      <strong>Pemberitahuan Transparansi AI (UU PDP No. 27 Tahun 2022):</strong>
      Penyaringan awal dan pemeringkatan CV dibantu oleh sistem AI <em>CV-Match</em> berbasis
      Sentence-BERT. Data pribadi (PII) dianonimkan sebelum penyimpanan dan pemrosesan vektor.
      <strong>Sistem tidak pernah menolak kandidat secara otomatis</strong> — seluruh keputusan
      seleksi (<em>Shortlist / Hold / Reject</em>) wajib diambil dan diberi alasan oleh perekrut manusia.
    </div>
    """,
    unsafe_allow_html=True,
)

# ---- Sidebar: Authentication & System Status ----
with st.sidebar:
    st.header("Akses & RBAC")
    try:
        health = api_request("GET", "/health", timeout=20).json()
        mode_lbl = "Standalone Cloud" if STANDALONE_MODE else "Staging API"
        db_lbl = "PostgreSQL" if _get_secret("DATABASE_URL", "").startswith("postgres") else ("SQLite Demo" if STANDALONE_MODE else "PostgreSQL")
        st.caption(
            f"Mode: `{mode_lbl}` (`{db_lbl}`)  \n"
            f"API: `{health.get('status')}` | Model: `{health.get('model_version')}`"
            + (" *(Fallback TF-IDF)*" if health.get("using_fallback") else "")
        )
    except Exception as exc:
        st.error(f"API tidak dapat dijangkau: {exc}")

    if not st.session_state["token"]:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="recruiter / hiring_manager / validator / admin")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Masuk", use_container_width=True)
            if submitted:
                try:
                    resp = api_request(
                        "POST",
                        "/auth/login",
                        headers=api_headers(),
                        json={"username": username, "password": password},
                        timeout=25,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state["token"] = data["access_token"]
                        st.session_state["username"] = data["username"]
                        st.session_state["role"] = data["role"]
                        st.rerun()
                    else:
                        st.error(resp.json().get("detail", "Login gagal."))
                except Exception as exc:
                    st.error(f"Gagal terhubung ke API: {exc}")
        st.info(
            "Akun demo staging:\n"
            "- `hiring_manager` / `hm123!`\n"
            "- `recruiter` / `recruiter123!`\n"
            "- `validator` / `validator123!`\n"
            "- `admin` / `admin123!`"
        )
    else:
        st.success(f"Masuk sebagai **{st.session_state['username']}** (`{st.session_state['role']}`)")
        if st.button("Keluar", use_container_width=True):
            st.session_state["token"] = None
            st.session_state["username"] = None
            st.session_state["role"] = None
            st.rerun()

if not st.session_state["token"]:
    st.warning("Silakan masuk melalui panel kiri untuk mengakses fitur sesuai peran RBAC Anda.")
    st.stop()

token = st.session_state["token"]
role = st.session_state["role"]


def fetch_jobs() -> list[dict[str, Any]]:
    resp = api_request("GET", "/jobs", headers=api_headers(token), timeout=10)
    return resp.json() if resp.status_code == 200 else []


# Build role-based tabs
tab_defs: list[tuple[str, str]] = []
if role in ("hiring_manager", "admin"):
    tab_defs.append(("jobs", "Manajemen Lowongan"))
if role in ("recruiter", "admin"):
    tab_defs.append(("rank", "Dashboard Perekrut (HITL)"))
    tab_defs.append(("sample", "Tinjauan Sampel Acak (R3)"))
if role in ("validator", "admin"):
    tab_defs.append(("eval", "Analitik Model & Audit Fairness"))
if role == "admin":
    tab_defs.append(("dsr", "Hak Subjek Data (UU PDP)"))

tabs = st.tabs([label for _, label in tab_defs])
tab_map = {key: tab for (key, _), tab in zip(tab_defs, tabs)}

# ---- TAB 1: Manajemen Lowongan ----
if "jobs" in tab_map:
    with tab_map["jobs"]:
        st.subheader("Daftar Lowongan Aktif")
        jobs = fetch_jobs()
        if jobs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": j["id"],
                            "Judul": j["title"],
                            "Kategori": j["category"],
                            "Keterampilan Wajib": ", ".join(j["mandatory_skills"]),
                        }
                        for j in jobs
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        st.divider()
        st.subheader("Tambah Lowongan Baru")
        with st.form("create_job_form"):
            j_title = st.text_input("Judul Lowongan", placeholder="Data Engineer")
            j_cat = st.text_input("Kategori Target", placeholder="INFORMATION-TECHNOLOGY")
            j_desc = st.text_area(
                "Deskripsi Lowongan",
                placeholder="We need a data engineer to build ETL pipelines, SQL warehouses, and Python services.",
            )
            j_skills = st.text_input(
                "Keterampilan Wajib (pisahkan dengan koma)",
                placeholder="python, sql, etl, airflow, docker, spark",
            )
            if st.form_submit_button("Simpan Lowongan"):
                skills_list = [s.strip() for s in j_skills.split(",") if s.strip()]
                resp = api_request(
                    "POST",
                    "/jobs",
                    headers=api_headers(token),
                    json={
                        "title": j_title,
                        "category": j_cat,
                        "description": j_desc,
                        "mandatory_skills": skills_list,
                    },
                    timeout=20,
                )
                if resp.status_code == 201:
                    st.success(f"Lowongan '{resp.json()['title']}' berhasil disimpan.")
                    st.rerun()
                else:
                    st.error(resp.text)

# ---- TAB 2: Dashboard Perekrut (HITL + 6 Visualisasi Lengkap) ----
if "rank" in tab_map:
    with tab_map["rank"]:
        jobs = fetch_jobs()
        if not jobs:
            st.info("Belum ada lowongan. Minta Hiring Manager membuat lowongan terlebih dahulu.")
        else:
            job_options = {f"#{j['id']} — {j['title']} ({j['category']})": j for j in jobs}
            selected_label = st.selectbox("Pilih Lowongan", list(job_options.keys()), key="rank_job_sel")
            selected_job = job_options[selected_label]
            st.caption(
                f"**Deskripsi:** {selected_job['description']}  \n"
                f"**Keterampilan Wajib:** {', '.join(selected_job['mandatory_skills'])}"
            )

            with st.expander("Unggah CV Pelamar Baru (PDF / DOCX / TXT, ≥ 50 kata, maks 5 MB)", expanded=False):
                uploaded_files = st.file_uploader(
                    "Pilih satu atau beberapa berkas CV",
                    type=["pdf", "docx", "txt"],
                    accept_multiple_files=True,
                )
                if st.button("Proses Anonimisasi & Peringkatkan", disabled=not uploaded_files):
                    files_payload = [
                        ("files", (uf.name, uf.getvalue(), uf.type or "application/octet-stream"))
                        for uf in uploaded_files
                    ]
                    with st.spinner("Mengekstrak teks, menganonimkan PII, dan menghitung peringkat SBERT..."):
                        resp = api_request(
                            "POST",
                            "/resumes/rank",
                            headers=api_headers(token),
                            data={"job_id": str(selected_job["id"])},
                            files=files_payload,
                            timeout=120,
                        )
                    if resp.status_code == 200:
                        payload = resp.json()
                        st.success(
                            f"Berhasil memproses {payload['processed_count']} CV "
                            f"(gagal validasi: {payload['error_count']})."
                        )
                        if payload.get("errors"):
                            st.warning(payload["errors"])
                        st.rerun()
                    else:
                        st.error(f"Gagal memproses CV: {resp.text}")

            rank_resp = api_request(
                "GET",
                f"/rankings/{selected_job['id']}",
                headers=api_headers(token),
                timeout=15,
            )
            if rank_resp.status_code == 200:
                rank_payload = rank_resp.json()
                rankings = rank_payload.get("rankings", [])
                alpha = float(rank_payload.get("ranking_alpha", 0.7))

                if not rankings:
                    st.info("Belum ada CV yang diperingkatkan untuk lowongan ini.")
                else:
                    # ---- 1. KPI Metric Cards (st.metric) ----
                    total_cands = len(rankings)
                    scores = [float(r["final_score"]) for r in rankings]
                    top_score = max(scores)
                    avg_score = sum(scores) / total_cands

                    dec_counts = {"shortlist": 0, "hold": 0, "reject": 0, "unreviewed": 0}
                    for r in rankings:
                        ld = r.get("latest_decision")
                        if ld and ld.get("decision") in dec_counts:
                            dec_counts[ld["decision"]] += 1
                        else:
                            dec_counts["unreviewed"] += 1
                    reviewed_total = total_cands - dec_counts["unreviewed"]
                    shortlist_pct = (dec_counts["shortlist"] / reviewed_total * 100.0) if reviewed_total else 0.0

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Total Kandidat", f"{total_cands}")
                    k2.metric("Skor Tertinggi", f"{top_score:.4f}", delta=f"Rata-rata {avg_score:.4f}")
                    k3.metric(
                        "Progres Tinjauan HITL",
                        f"{reviewed_total} / {total_cands}",
                        delta=f"{(reviewed_total / total_cands * 100):.1f}% selesai",
                    )
                    k4.metric(
                        "Shortlist (dari Ditinjau)",
                        f"{dec_counts['shortlist']}",
                        delta=f"{shortlist_pct:.1f}% rasio shortlist" if reviewed_total else "Belum ada keputusan",
                    )

                    st.divider()

                    # ---- 2. Horizontal Stacked Bar (Top-10) & 3. Donut Chart Progres HITL ----
                    col_top10, col_donut = st.columns([3, 2])

                    with col_top10:
                        st.markdown("#### Top-10 Kandidat — Dekomposisi Skor Gabungan")
                        top10 = rankings[:10]
                        top10_rows = []
                        for r in reversed(top10):
                            sem_part = round(alpha * float(r["cosine_score"]), 4)
                            skill_part = round((1.0 - alpha) * float(r["skill_coverage"]), 4)
                            top10_rows.append(
                                {
                                    "Kandidat": f"#{r['rank_position']} {r['candidate_code']}",
                                    "Semantik SBERT (α·Cosine)": sem_part,
                                    "Skill Wajib ((1-α)·Coverage)": skill_part,
                                    "Skor Gabungan": round(float(r["final_score"]), 4),
                                }
                            )
                        df_top10 = pd.DataFrame(top10_rows)
                        fig_top10 = go.Figure()
                        fig_top10.add_trace(
                            go.Bar(
                                y=df_top10["Kandidat"],
                                x=df_top10["Semantik SBERT (α·Cosine)"],
                                name=f"Semantik SBERT ({alpha:.1f}×Cosine)",
                                orientation="h",
                                marker_color="#2563EB",
                                text=df_top10["Semantik SBERT (α·Cosine)"].map(lambda v: f"{v:.2f}"),
                                textposition="inside",
                            )
                        )
                        fig_top10.add_trace(
                            go.Bar(
                                y=df_top10["Kandidat"],
                                x=df_top10["Skill Wajib ((1-α)·Coverage)"],
                                name=f"Skill Wajib ({1 - alpha:.1f}×Coverage)",
                                orientation="h",
                                marker_color="#10B981",
                                text=df_top10["Skill Wajib ((1-α)·Coverage)"].map(lambda v: f"{v:.2f}"),
                                textposition="inside",
                            )
                        )
                        fig_top10.update_layout(
                            barmode="stack",
                            height=380,
                            margin=dict(l=10, r=15, t=10, b=30),
                            xaxis_title="Skor Gabungan",
                            yaxis_title="",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                        )
                        st.plotly_chart(fig_top10, use_container_width=True)

                    with col_donut:
                        st.markdown("#### Progres Keputusan HITL")
                        donut_df = pd.DataFrame(
                            {
                                "Status": ["Shortlist", "Hold", "Reject", "Menunggu Tinjauan"],
                                "Jumlah": [
                                    dec_counts["shortlist"],
                                    dec_counts["hold"],
                                    dec_counts["reject"],
                                    dec_counts["unreviewed"],
                                ],
                            }
                        )
                        fig_donut = px.pie(
                            donut_df,
                            names="Status",
                            values="Jumlah",
                            hole=0.55,
                            color="Status",
                            color_discrete_map={
                                "Shortlist": "#16A34A",
                                "Hold": "#F59E0B",
                                "Reject": "#DC2626",
                                "Menunggu Tinjauan": "#94A3B8",
                            },
                        )
                        fig_donut.update_traces(textposition="inside", textinfo="percent+value")
                        fig_donut.update_layout(
                            height=380,
                            margin=dict(l=10, r=10, t=20, b=20),
                            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
                        )
                        st.plotly_chart(fig_donut, use_container_width=True)

                    # ---- 4. Histogram Distribusi Skor ----
                    st.markdown("#### Histogram Distribusi Skor Pemeringkatan")
                    fig_hist = px.histogram(
                        pd.DataFrame({"Skor Gabungan": scores}),
                        x="Skor Gabungan",
                        nbins=min(20, max(6, total_cands // 2)),
                        color_discrete_sequence=["#3B82F6"],
                    )
                    fig_hist.add_vline(
                        x=avg_score,
                        line_dash="dash",
                        line_color="#DC2626",
                        annotation_text=f"Rata-rata: {avg_score:.3f}",
                        annotation_position="top right",
                    )
                    fig_hist.update_layout(
                        height=280,
                        margin=dict(l=10, r=15, t=20, b=30),
                        xaxis_title="Skor Gabungan",
                        yaxis_title="Jumlah Kandidat",
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)

                    st.divider()

                    # ---- Tabel Peringkat Lengkap ----
                    st.subheader("Daftar Peringkat Kandidat & Panel Tinjauan HITL")
                    df_rank = pd.DataFrame(
                        [
                            {
                                "Peringkat": r["rank_position"],
                                "Kode Anonim": r["candidate_code"],
                                "Kategori Prediksi": r["predicted_category"],
                                "Skor Gabungan": round(r["final_score"], 4),
                                "Cosine": round(r["cosine_score"], 4),
                                "Skill Coverage": f"{r['skill_coverage'] * 100:.0f}%",
                                "Keputusan HITL": (
                                    r["latest_decision"]["decision"].upper()
                                    if r["latest_decision"]
                                    else "MENUNGGU TINJAUAN"
                                ),
                            }
                            for r in rankings
                        ]
                    )
                    st.dataframe(df_rank, use_container_width=True, hide_index=True)

                    # ---- 5. Candidate Deep Dive: Top-3 Category Bar, Local SHAP Bar & Skill Checklist ----
                    cand_opts = {
                        f"#{r['rank_position']} | {r['candidate_code']} (Skor {r['final_score']:.4f} · {r['predicted_category']})": r
                        for r in rankings
                    }
                    chosen_lbl = st.selectbox("Pilih Kandidat untuk Analisis XAI & Keputusan HITL", list(cand_opts.keys()))
                    cand = cand_opts[chosen_lbl]
                    rid = cand["ranking_id"]
                    if rid not in st.session_state["review_start_ts"]:
                        st.session_state["review_start_ts"][rid] = time.time()

                    exp_resp = api_request(
                        "GET",
                        f"/rankings/{selected_job['id']}/candidate/{cand['resume_id']}/explain",
                        headers=api_headers(token),
                        timeout=20,
                    )
                    exp_data = exp_resp.json() if exp_resp.status_code == 200 else {}

                    col_top3, col_chk = st.columns([3, 2])
                    with col_top3:
                        st.markdown(f"#### Probabilitas Top-3 Kategori — `{cand['candidate_code']}`")
                        top3 = exp_data.get("top3_categories", [])
                        if top3:
                            df_t3 = pd.DataFrame(top3).iloc[::-1]
                            fig_t3 = go.Figure(
                                go.Bar(
                                    y=df_t3["category"],
                                    x=df_t3["probability"] * 100.0,
                                    orientation="h",
                                    marker_color=["#93C5FD", "#60A5FA", "#1D4ED8"][-len(df_t3) :],
                                    text=df_t3["probability"].map(lambda p: f"{p * 100:.1f}%"),
                                    textposition="outside",
                                )
                            )
                            fig_t3.update_layout(
                                height=240,
                                margin=dict(l=10, r=45, t=10, b=30),
                                xaxis_title="Probabilitas (%)",
                                xaxis=dict(range=[0, 105]),
                                yaxis_title="",
                            )
                            st.plotly_chart(fig_t3, use_container_width=True)
                        else:
                            st.info("Probabilitas Top-3 belum tersedia.")

                    with col_chk:
                        st.markdown("#### Skill Checklist Keterampilan Wajib")
                        render_skill_checklist(cand["matched_skills"], cand["missing_skills"])

                    # ---- 6. Local SHAP Bar Chart (plus TF-IDF Lexical Companion) ----
                    st.markdown(f"#### Local SHAP Bar Chart — `{cand['candidate_code']}` (`{cand['predicted_category']}`)")
                    col_shap, col_words = st.columns(2)
                    with col_shap:
                        shap_s = exp_data.get("shap_sbert") or {}
                        dims = shap_s.get("top_embedding_dimensions", [])
                        if dims:
                            df_sh = pd.DataFrame(dims).iloc[::-1]
                            colors_sh = ["#16A34A" if v >= 0 else "#DC2626" for v in df_sh["shap_value"]]
                            fig_sh = go.Figure(
                                go.Bar(
                                    y=df_sh["dimension"],
                                    x=df_sh["shap_value"],
                                    orientation="h",
                                    marker_color=colors_sh,
                                    text=df_sh["shap_value"].map(lambda v: f"{v:+.4f}"),
                                    textposition="outside",
                                )
                            )
                            fig_sh.update_layout(
                                title=f"SHAP {shap_s.get('explainer_type', '')} (Top-10 Dimensi Embedding 384-d)",
                                height=320,
                                margin=dict(l=10, r=50, t=35, b=30),
                                xaxis_title="Nilai Kontribusi SHAP",
                                yaxis_title="",
                            )
                            st.plotly_chart(fig_sh, use_container_width=True)
                            st.caption(
                                f"Net SHAP: `{shap_s.get('net_shap_contribution')}` "
                                f"(Positif: `{shap_s.get('sum_positive_shap')}`, Negatif: `{shap_s.get('sum_negative_shap')}`). "
                                f"{shap_s.get('note', '')}"
                            )
                        else:
                            st.info(shap_s.get("error", "Data SHAP tidak tersedia untuk kandidat ini."))

                    with col_words:
                        tfidf_w = exp_data.get("tfidf_word_contributions") or {}
                        pos_terms = tfidf_w.get("top_positive_terms", [])
                        neg_terms = tfidf_w.get("top_negative_terms", [])
                        combined_terms = pos_terms[:6] + neg_terms[:4]
                        if combined_terms:
                            df_w = pd.DataFrame(combined_terms).sort_values("contribution")
                            colors_w = ["#16A34A" if v >= 0 else "#DC2626" for v in df_w["contribution"]]
                            fig_w = go.Figure(
                                go.Bar(
                                    y=df_w["term"],
                                    x=df_w["contribution"],
                                    orientation="h",
                                    marker_color=colors_w,
                                    text=df_w["contribution"].map(lambda v: f"{v:+.3f}"),
                                    textposition="outside",
                                )
                            )
                            fig_w.update_layout(
                                title="Kontribusi Kata Tingkat Leksikal (TF-IDF Pendamping)",
                                height=320,
                                margin=dict(l=10, r=45, t=35, b=30),
                                xaxis_title="Kontribusi Bobot Kata",
                                yaxis_title="",
                            )
                            st.plotly_chart(fig_w, use_container_width=True)
                            st.caption("Kata kunci yang mendorong/menurunkan kecocokan terhadap kategori prediksi.")
                        else:
                            st.info("Kontribusi kata TF-IDF tidak tersedia.")

                    # ---- Form Keputusan HITL ----
                    with st.form(f"decision_form_{rid}"):
                        decision = st.radio(
                            "Keputusan Perekrut (Wajib Manual — Tidak Ada Penolakan Otomatis)",
                            options=["shortlist", "hold", "reject"],
                            horizontal=True,
                        )
                        reason = st.text_area(
                            "Alasan Keputusan (Wajib diisi untuk audit log append-only)",
                            placeholder="Jelaskan kesesuaian pengalaman dan keterampilan kandidat...",
                        )
                        if st.form_submit_button("Simpan Keputusan HITL", type="primary"):
                            elapsed_sec = round(
                                max(0.5, time.time() - st.session_state["review_start_ts"].get(rid, time.time())),
                                2,
                            )
                            d_resp = api_request(
                                "POST",
                                "/decisions",
                                headers=api_headers(token),
                                json={
                                    "ranking_id": rid,
                                    "decision": decision,
                                    "reason_text": reason,
                                    "is_random_sample": False,
                                    "review_seconds": elapsed_sec,
                                },
                                timeout=10,
                            )
                            if d_resp.status_code == 201:
                                st.success(
                                    f"Keputusan '{decision.upper()}' tersimpan ke audit log "
                                    f"(durasi tinjau: {elapsed_sec}s)."
                                )
                                st.session_state["review_start_ts"].pop(rid, None)
                                st.rerun()
                            else:
                                st.error(d_resp.json().get("detail", d_resp.text))

# ---- TAB 3: Tinjauan Sampel Acak (Mitigasi R3 & R5) ----
if "sample" in tab_map:
    with tab_map["sample"]:
        st.subheader("Tinjauan Sampel Acak di Luar 20 Peringkat Teratas (Mitigasi R3)")
        jobs = fetch_jobs()
        if jobs:
            job_options = {f"#{j['id']} — {j['title']}": j for j in jobs}
            sel_s = st.selectbox("Pilih Lowongan", list(job_options.keys()), key="sample_job_sel")
            s_job = job_options[sel_s]
            if st.button("Ambil Sampel Acak"):
                s_resp = api_request(
                    "GET",
                    f"/rankings/{s_job['id']}/sample?sample_size=5",
                    headers=api_headers(token),
                    timeout=10,
                )
                if s_resp.status_code == 200:
                    st.session_state["random_samples"] = s_resp.json()
                    for item in st.session_state["random_samples"].get("samples", []):
                        st.session_state["review_start_ts"][f"sample_{item['ranking_id']}"] = time.time()

            sample_data = st.session_state.get("random_samples")
            if sample_data:
                st.info(sample_data.get("note", ""))
                for item in sample_data.get("samples", []):
                    with st.expander(
                        f"Rank #{item['rank_position']} — {item['candidate_code']} "
                        f"(Skor: {item['final_score']:.4f}, Kategori: {item['predicted_category']})"
                    ):
                        render_skill_badges(item["matched_skills"], item["missing_skills"])
                        with st.form(f"sample_dec_{item['ranking_id']}"):
                            dec = st.selectbox(
                                "Keputusan",
                                ["shortlist", "hold", "reject"],
                                key=f"sd_{item['ranking_id']}",
                            )
                            rsn = st.text_input("Alasan (wajib)", key=f"sr_{item['ranking_id']}")
                            if st.form_submit_button("Catat Tinjauan Sampel"):
                                start_t = st.session_state["review_start_ts"].get(
                                    f"sample_{item['ranking_id']}", time.time()
                                )
                                rev_sec = round(max(0.5, time.time() - start_t), 2)
                                r_dec = api_request(
                                    "POST",
                                    "/decisions",
                                    headers=api_headers(token),
                                    json={
                                        "ranking_id": item["ranking_id"],
                                        "decision": dec,
                                        "reason_text": rsn,
                                        "is_random_sample": True,
                                        "review_seconds": rev_sec,
                                    },
                                    timeout=10,
                                )
                                if r_dec.status_code == 201:
                                    st.success(f"Tercatat (review_seconds={rev_sec}s).")
                                else:
                                    st.error(r_dec.text)

# ---- TAB 4: Analitik Model & Audit Fairness ----
if "eval" in tab_map:
    with tab_map["eval"]:
        st.subheader("Analitik Model, Perbandingan S1–S7 & Audit Fairness Kontrafaktual")
        ev_resp = api_request("GET", "/admin/evaluation", headers=api_headers(token), timeout=20)
        if ev_resp.status_code == 200:
            ev_payload = ev_resp.json()
            m1, m2, m3 = st.columns(3)
            m1.metric("Model Aktif", ev_payload.get("active_model_version", "-"))
            agr = ev_payload.get("recruiter_agreement_ratio_top10")
            m2.metric(
                "Kesepakatan Perekrut (Top-10)",
                f"{agr * 100:.1f}%" if agr is not None else "Belum ada data",
                delta="Di bawah ambang 60% (R4)" if (agr is not None and agr < 0.60) else "Normal (>= 60%)",
            )
            m3.metric("Mode Cadangan TF-IDF", "Ya" if ev_payload.get("using_fallback") else "Tidak")

            eval_res = ev_payload.get("evaluation_results", {})

            # ---- 1. Grouped Bar Chart Perbandingan Model (Klasifikasi & Ranking) ----
            st.divider()
            st.markdown("#### 1. Grouped Bar Chart — Perbandingan Performa Model (S1–S7 & Ranking S3–S4b)")
            col_cls, col_rnk = st.columns([3, 2])

            cls_res = eval_res.get("classification", {})
            with col_cls:
                cls_label_map = {
                    "S1_tfidf_baseline": "S1 TF-IDF",
                    "S2_sbert_logreg_poc": "S2 SBERT LogReg",
                    "S5_sbert_linearsvc": "S5 LinearSVC",
                    "S6_sbert_xgboost": "S6 XGBoost",
                    "S7a_merge_finance_accountant": "S7a (23 kelas)",
                    "S7b_merge_overlapping_clusters": "S7b (19 kelas)",
                }
                cls_rows = []
                for k, nice in cls_label_map.items():
                    v = cls_res.get(k)
                    if isinstance(v, dict) and "macro_f1" in v:
                        cls_rows.append({"Skenario": nice, "Metrik": "Macro-F1", "Nilai": v["macro_f1"]})
                        cls_rows.append({"Skenario": nice, "Metrik": "Accuracy", "Nilai": v["accuracy"]})
                if cls_rows:
                    fig_cls = px.bar(
                        pd.DataFrame(cls_rows),
                        x="Skenario",
                        y="Nilai",
                        color="Metrik",
                        barmode="group",
                        text_auto=".4f",
                        color_discrete_map={"Macro-F1": "#2563EB", "Accuracy": "#0EA5E9"},
                        title="Klasifikasi Kategori CV (Macro-F1 vs Accuracy)",
                    )
                    fig_cls.add_hline(
                        y=0.80,
                        line_dash="dash",
                        line_color="#DC2626",
                        annotation_text="Target H1 (0,80)",
                    )
                    fig_cls.update_layout(height=370, yaxis=dict(range=[0, 1.0]), margin=dict(l=10, r=10, t=40, b=30))
                    st.plotly_chart(fig_cls, use_container_width=True)

            rank_res = eval_res.get("ranking", {}).get("scenarios", {})
            with col_rnk:
                rnk_label_map = {
                    "S3_tfidf_cos": "S3 TF-IDF Cos",
                    "S4a_sbert_cos": "S4a SBERT Cos",
                    "S4b_sbert_combined": "S4b Gabungan",
                }
                rnk_rows = []
                for k, nice in rnk_label_map.items():
                    v = rank_res.get(k)
                    if isinstance(v, dict):
                        rnk_rows.append({"Skenario": nice, "Metrik": "NDCG@10", "Nilai": v.get("ndcg@10", 0)})
                        rnk_rows.append({"Skenario": nice, "Metrik": "Precision@10", "Nilai": v.get("precision@10", 0)})
                if rnk_rows:
                    fig_rnk = px.bar(
                        pd.DataFrame(rnk_rows),
                        x="Skenario",
                        y="Nilai",
                        color="Metrik",
                        barmode="group",
                        text_auto=".4f",
                        color_discrete_map={"NDCG@10": "#10B981", "Precision@10": "#F59E0B"},
                        title="Pemeringkatan (NDCG@10 vs Precision@10)",
                    )
                    fig_rnk.add_hline(
                        y=0.75,
                        line_dash="dash",
                        line_color="#DC2626",
                        annotation_text="Target H2 (0,75)",
                    )
                    fig_rnk.update_layout(height=370, yaxis=dict(range=[0, 1.0]), margin=dict(l=10, r=10, t=40, b=30))
                    st.plotly_chart(fig_rnk, use_container_width=True)

            # ---- 2. Heatmap Normalized Confusion Matrix ----
            st.divider()
            st.markdown("#### 2. Heatmap Normalized Confusion Matrix")
            cms = eval_res.get("confusion_matrices", {})
            if cms:
                cm_names = {
                    "S2_sbert_logreg_poc": "S2 — SBERT + Logistic Regression (PoC, 24 Kategori)",
                    "S5_sbert_linearsvc": "S5 — SBERT + LinearSVC Tuned (Aktif, 24 Kategori)",
                    "S7b_merge_overlapping_clusters": "S7b — SBERT + LinearSVC Gabung Klaster (19 Kategori)",
                }
                avail = [k for k in cm_names if k in cms]
                chosen_cm_key = st.selectbox(
                    "Pilih Model Confusion Matrix",
                    options=avail,
                    format_func=lambda k: cm_names[k],
                )
                cm_obj = cms[chosen_cm_key]
                labels = cm_obj["labels"]
                mat = cm_obj["matrix"]

                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=mat,
                        x=labels,
                        y=labels,
                        colorscale="Blues",
                        zmin=0.0,
                        zmax=1.0,
                        text=[[f"{val:.2f}" if val >= 0.05 else "" for val in row] for row in mat],
                        texttemplate="%{text}",
                        textfont={"size": 9},
                        hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Proporsi: %{z:.3f}<extra></extra>",
                    )
                )
                fig_cm.update_layout(
                    height=680,
                    xaxis_title="Kategori Prediksi",
                    yaxis_title="Kategori Aktual",
                    yaxis=dict(autorange="reversed"),
                    xaxis=dict(tickangle=-45),
                    margin=dict(l=10, r=10, t=20, b=90),
                )
                st.plotly_chart(fig_cm, use_container_width=True)
            else:
                st.info("Data confusion matrix belum tersedia di evaluation_results.json.")

            # ---- 3. Grouped Bar Chart Uji Kontrafaktual Gender (Pra vs Pasca-Anonimisasi) ----
            st.divider()
            st.markdown("#### 3. Grouped Bar Chart — Uji Kontrafaktual Gender (Pra vs Pasca-Anonimisasi)")
            fair = eval_res.get("fairness", {})
            if fair:
                cond_map = [
                    ("U1_no_anonymization_poc_s2", "U1 Pra-Anonimisasi (PoC S2)"),
                    ("U1_no_anonymization_improved", "U1 Pra-Anonimisasi (S5 LinearSVC)"),
                    ("U2_post_anonymization", "U2 Pasca-Anonimisasi"),
                    ("U3_residual_gender_terms", "U3 Istilah Gender Residual"),
                ]
                cf_score_rows = []
                cf_flip_rows = []
                for key, lbl in cond_map:
                    item = fair.get(key)
                    if item:
                        cf_score_rows.append({"Kondisi": lbl, "Metrik": "ΔCF Rata-rata", "Nilai": item["delta_cf_mean"]})
                        cf_score_rows.append({"Kondisi": lbl, "Metrik": "ΔCF Maksimum", "Nilai": item["delta_cf_max"]})
                        cf_flip_rows.append({"Kondisi": lbl, "Class Flip (%)": item["class_flip_pct"]})

                col_cf1, col_cf2 = st.columns(2)
                with col_cf1:
                    fig_cf_delta = px.bar(
                        pd.DataFrame(cf_score_rows),
                        x="Kondisi",
                        y="Nilai",
                        color="Metrik",
                        barmode="group",
                        text_auto=".4f",
                        color_discrete_map={"ΔCF Rata-rata": "#2563EB", "ΔCF Maksimum": "#F97316"},
                        title="Sensitivitas Skor Kontrafaktual (ΔCF Mean & Max)",
                    )
                    fig_cf_delta.add_hline(
                        y=0.02,
                        line_dash="dash",
                        line_color="#DC2626",
                        annotation_text="Ambang H4 (≤ 0,02)",
                    )
                    fig_cf_delta.update_layout(height=360, xaxis_tickangle=-15, margin=dict(l=10, r=10, t=40, b=50))
                    st.plotly_chart(fig_cf_delta, use_container_width=True)

                with col_cf2:
                    fig_cf_flip = px.bar(
                        pd.DataFrame(cf_flip_rows),
                        x="Kondisi",
                        y="Class Flip (%)",
                        text_auto=".2f",
                        color="Kondisi",
                        color_discrete_sequence=["#EF4444", "#F59E0B", "#16A34A", "#8B5CF6"],
                        title="Persentase Perubahan Kategori Prediksi (Class Flip %)",
                    )
                    fig_cf_flip.update_layout(
                        height=360,
                        showlegend=False,
                        xaxis_tickangle=-15,
                        yaxis=dict(range=[0, max(8.0, max(r["Class Flip (%)"] for r in cf_flip_rows) + 1.5)]),
                        margin=dict(l=10, r=10, t=40, b=50),
                    )
                    st.plotly_chart(fig_cf_flip, use_container_width=True)

                st.caption(fair.get("interpretation_note", ""))

            # ---- Audit Log History ----
            st.divider()
            logs = ev_payload.get("audit_logs", [])
            st.markdown("#### Riwayat Audit Log Keputusan HITL (Append-Only)")
            if logs:
                st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
            else:
                st.info("Belum ada keputusan HITL yang tercatat.")
        else:
            st.error(ev_resp.text)

# ---- TAB 5: Hak Subjek Data (Admin Only) ----
if "dsr" in tab_map:
    with tab_map["dsr"]:
        st.subheader("Pengelolaan Hak Subjek Data (UU PDP) & Retensi 12 Bulan")
        cand_code = st.text_input("Kode Anonim Kandidat (mis. CAND-XXXXXXXXXX)")
        c_acc, c_del, c_purge = st.columns(3)
        with c_acc:
            if st.button("Akses Data Subjek (GET)", disabled=not cand_code):
                r = api_request("GET", f"/subjects/{cand_code}", headers=api_headers(token), timeout=10)
                if r.status_code == 200:
                    st.json(r.json())
                else:
                    st.error(r.text)
        with c_del:
            if st.button("Hapus Data Subjek (DELETE)", disabled=not cand_code):
                r = api_request("DELETE", f"/subjects/{cand_code}", headers=api_headers(token), timeout=10)
                if r.status_code == 200:
                    st.success(f"Data kandidat `{cand_code}` berhasil dihapus.")
                else:
                    st.error(r.text)
        with c_purge:
            if st.button("Jalankan Purge Retensi Kedaluwarsa"):
                r = api_request("POST", "/admin/purge-expired", headers=api_headers(token), timeout=10)
                if r.status_code == 200:
                    st.success(f"Jumlah CV kedaluwarsa dihapus: {r.json()['purged_resumes']}")
                else:
                    st.error(r.text)
