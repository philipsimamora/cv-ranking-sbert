"""Layer 3: FastAPI application entry point with Prometheus instrumentation."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Response
from sqlalchemy import text

from src.api.routes import router
from src.config import settings
from src.data.database import (
    AuditLog,
    Job,
    Ranking,
    Resume,
    default_retention_until,
    encrypt_clean_text,
    get_session_factory,
    init_db,
)
from src.data.synthetic_labels import load_synthetic_jobs, match_skills
from src.modeling.ranker import build_job_query, compute_combined_score, model_service
from src.monitoring.metrics import CV_ACTIVE_MODEL_INFO, drift_tracker, render_prometheus_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _seed_synthetic_jobs_if_empty() -> None:
    if not settings.jobs_synthetic_path.exists():
        return
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        if db.query(Job).count() > 0:
            return
        jobs = load_synthetic_jobs()
        for item in jobs:
            query = build_job_query(item["description"], item["mandatory_skills"])
            emb = model_service.embed_text(query)
            db.add(
                Job(
                    title=item["title"],
                    category=item["category"],
                    description=item["description"],
                    mandatory_skills=item["mandatory_skills"],
                    embedding=emb,
                )
            )
        db.commit()
        logger.info("Seeded %d synthetic jobs into database.", len(jobs))


def _seed_demo_resumes_if_empty() -> None:
    """Seed 30 pre-anonymized real held-out test CVs in standalone cloud demo mode."""
    if os.getenv("AUTO_SEED_DEMO", "false").lower() != "true":
        return
    demo_path = settings.project_root / "data" / "demo_resumes.json"
    if not demo_path.exists():
        return
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        if db.query(Resume).count() > 0:
            return
        jobs = db.query(Job).order_by(Job.id).all()
        if not jobs:
            return

        records = json.loads(demo_path.read_text(encoding="utf-8"))
        resume_rows: list[tuple[Resume, str, np.ndarray | None]] = []
        for rec in records:
            clean_txt = str(rec["clean_text"])
            pred = model_service.predict_category(clean_txt)
            emb_vec = np.asarray(pred.embedding, dtype=np.float32) if pred.embedding is not None else None
            res = Resume(
                candidate_code=str(rec["candidate_code"]),
                clean_text=encrypt_clean_text(db, clean_txt),
                embedding=pred.embedding,
                predicted_category=pred.predicted_category,
                confidence=pred.confidence,
                model_version=pred.model_version,
                retention_until=default_retention_until(),
            )
            db.add(res)
            resume_rows.append((res, clean_txt, emb_vec))
        db.flush()

        first_job_rankings: list[Ranking] = []
        for job in jobs:
            job_vec = np.asarray(job.embedding, dtype=np.float32) if job.embedding else None
            if job_vec is not None:
                norm = np.linalg.norm(job_vec)
                if norm > 0:
                    job_vec = job_vec / norm

            scored: list[tuple[float, float, float, list[str], list[str], int]] = []
            for res, clean_txt, emb_vec in resume_rows:
                cov, matched, missing = match_skills(clean_txt, list(job.mandatory_skills))
                if emb_vec is not None and job_vec is not None:
                    en = np.linalg.norm(emb_vec)
                    cos = float(np.dot(emb_vec / en, job_vec)) if en > 0 else 0.0
                else:
                    cos = 0.0
                final = compute_combined_score(cos, cov)
                scored.append((final, cos, cov, matched, missing, res.id))

            scored.sort(key=lambda x: x[0], reverse=True)
            for pos, (final, cos, cov, matched, missing, rid) in enumerate(scored, start=1):
                rk = Ranking(
                    job_id=job.id,
                    resume_id=rid,
                    rank_position=pos,
                    cosine_score=round(cos, 6),
                    skill_coverage=round(cov, 6),
                    final_score=round(final, 6),
                    matched_skills=matched,
                    missing_skills=missing,
                    model_version=model_service.model_version,
                )
                db.add(rk)
                if job.id == jobs[0].id:
                    first_job_rankings.append(rk)
        db.flush()

        # Seed realistic sample HITL decisions on first job so Donut Chart & KPIs are populated
        if db.query(AuditLog).count() == 0 and len(first_job_rankings) >= 6:
            sample_decisions = [
                (0, "shortlist", "Keterampilan teknis dan pengalaman relevan dengan persyaratan utama lowongan.", 38.5),
                (1, "shortlist", "Kecocokan semantik tinggi serta memenuhi sebagian besar skill wajib.", 44.2),
                (2, "shortlist", "Portofolio proyek sesuai target peran dan kategori prediksi akurat.", 31.0),
                (3, "hold", "Perlu klarifikasi tambahan terkait pengalaman produksi saat wawancara awal.", 29.4),
                (4, "shortlist", "Kompetensi inti terpenuhi dengan rekam jejak proyek yang konsisten.", 41.8),
                (5, "reject", "Fokus pengalaman dominan di domain berbeda dari kebutuhan posisi saat ini.", 26.7),
            ]
            for idx, dec, reason, secs in sample_decisions:
                rk = first_job_rankings[idx]
                db.add(
                    AuditLog(
                        ranking_id=rk.id,
                        recruiter_username="recruiter",
                        decision=dec,
                        reason_text=reason,
                        rank_position=rk.rank_position,
                        is_random_sample=False,
                        review_seconds=secs,
                    )
                )
        db.commit()
        logger.info("Auto-seeded %d anonymized demo CVs across %d jobs.", len(resume_rows), len(jobs))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(seed_defaults=True)
    try:
        model_service.load()
        CV_ACTIVE_MODEL_INFO.info(
            {
                "model_version": model_service.model_version,
                "using_fallback": str(model_service.using_fallback).lower(),
            }
        )
        _seed_synthetic_jobs_if_empty()
        _seed_demo_resumes_if_empty()
    except Exception as exc:
        logger.warning("Startup model initialization warning: %s", exc)
    drift_tracker.load_reference()
    yield


app = FastAPI(
    title="CV-Match SBERT API (Staging)",
    description="Layanan inferensi klasifikasi dan pemeringkatan CV berbasis Sentence-BERT (5-Layer AI Architecture).",
    version="1.1.0",
    lifespan=lifespan,
)

# Routes mounted at root; Caddy `handle_path /api/*` strips `/api` prefix cleanly
app.include_router(router)


@app.get("/")
def root_status() -> dict[str, str]:
    """Root probe endpoint for cloud container platforms (e.g. Hugging Face Spaces)."""
    return {
        "service": "cv-match-sbert-api",
        "version": "1.1.0",
        "status": "running",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
def health_check() -> dict[str, object]:
    db_ok = False
    try:
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
            db_ok = True
    except Exception as exc:
        logger.error("Health check DB error: %s", exc)
    return {
        "status": "ok" if db_ok else "degraded",
        "db_ok": db_ok,
        "model_version": model_service.model_version,
        "using_fallback": model_service.using_fallback,
    }


@app.get("/metrics")
def prometheus_metrics() -> Response:
    """Internal Prometheus scrape endpoint (not exposed through Caddy proxy)."""
    payload, media_type = render_prometheus_metrics()
    return Response(content=payload, media_type=media_type)
