"""Layer 3: FastAPI application entry point with Prometheus instrumentation."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from sqlalchemy import text

from src.api.routes import router
from src.config import settings
from src.data.database import Job, get_session_factory, init_db
from src.data.synthetic_labels import load_synthetic_jobs
from src.modeling.ranker import build_job_query, model_service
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
