"""Layer 3: FastAPI service endpoints following SDD Section 4.3."""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import and_, desc, or_
from sqlalchemy.orm import Session

from src.api.security import AuthenticatedUser, get_current_user, require_roles, verify_api_key
from src.config import settings
from src.data.anonymizer import anonymize_text
from src.data.database import (
    AuditLog,
    Job,
    Ranking,
    Resume,
    User,
    compute_recruiter_agreement_ratio,
    create_anonymized_resume,
    decrypt_clean_text,
    get_db,
    handle_dsr,
    purge_expired,
    record_decision,
    update_resume_embedding_and_prediction,
    verify_password,
)
from src.data.extractor import (
    ExtractionValidationError,
    extract_cv_raw_lines,
    validate_job_description,
)
from src.governance.auth import create_access_token
from src.modeling.explainer import explain_sbert_shap, explain_tfidf_words
from src.modeling.ranker import build_job_query, model_service
from src.monitoring.metrics import (
    CV_INFERENCE_LATENCY_SECONDS,
    CV_RECRUITER_AGREEMENT_RATIO,
    CV_REQUESTS_TOTAL,
    drift_tracker,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ---- Request/Response Schemas ----

class LoginRequest(BaseModel):
    username: str
    password: str


class JobCreateRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    category: str = Field(..., min_length=2, max_length=100)
    description: str = Field(..., min_length=10)
    mandatory_skills: list[str] = Field(..., min_length=1)


class DecisionCreateRequest(BaseModel):
    ranking_id: int
    decision: str = Field(..., pattern="^(shortlist|hold|reject)$")
    reason_text: str = Field(..., min_length=1)
    is_random_sample: bool = False
    review_seconds: float = Field(default=0.0, ge=0.0)


class SubjectRectifyRequest(BaseModel):
    clean_text: str = Field(..., min_length=50)


class DriftUpdateRequest(BaseModel):
    scores: list[float] = Field(..., min_length=1)
    condition: str = "manual"
    replace_window: bool = False


# ---- Auth Endpoint ----

@router.post("/auth/login")
def login(
    payload: LoginRequest,
    _api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Authenticate user and issue short-lived signed JWT token."""
    user = db.query(User).filter(User.username == payload.username).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Username atau password salah.",
        )
    token = create_access_token(username=user.username, role=user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": user.username,
        "role": user.role,
        "expires_in_minutes": settings.jwt_expire_minutes,
    }


# ---- Job Endpoints ----

@router.get("/jobs")
def list_jobs(
    _user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    jobs = db.query(Job).order_by(desc(Job.created_at)).all()
    return [
        {
            "id": j.id,
            "title": j.title,
            "category": j.category,
            "description": j.description,
            "mandatory_skills": j.mandatory_skills,
            "created_at": j.created_at.isoformat() if j.created_at else None,
        }
        for j in jobs
    ]


@router.post("/jobs", status_code=status.HTTP_201_CREATED)
def create_job(
    payload: JobCreateRequest,
    _user: AuthenticatedUser = Depends(require_roles("hiring_manager", "admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Create a job posting after applying text normalization & validation (SDD 2.2 & 4.3)."""
    try:
        clean_title, clean_desc, clean_skills = validate_job_description(
            payload.title, payload.description, payload.mandatory_skills
        )
    except ExtractionValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    query = build_job_query(clean_desc, clean_skills)
    job_emb = model_service.embed_text(query)

    job = Job(
        title=clean_title,
        category=payload.category.strip().upper(),
        description=clean_desc,
        mandatory_skills=clean_skills,
        embedding=job_emb,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return {
        "id": job.id,
        "title": job.title,
        "category": job.category,
        "description": job.description,
        "mandatory_skills": job.mandatory_skills,
        "created_at": job.created_at.isoformat() if job.created_at else None,
    }


# ---- Resume Upload & Ranking ----

def _compute_live_rank_position(db: Session, job_id: int, final_score: float, ranking_id: int) -> int:
    """Compute live dense rank position via single COUNT query (avoids O(N) full-table UPDATE)."""
    ahead = (
        db.query(Ranking)
        .filter(
            Ranking.job_id == job_id,
            or_(
                Ranking.final_score > final_score,
                and_(Ranking.final_score == final_score, Ranking.id < ranking_id),
            ),
        )
        .count()
    )
    return ahead + 1


@router.post("/resumes/rank")
async def upload_and_rank_resumes(
    job_id: int = Form(...),
    files: list[UploadFile] = File(...),
    _user: AuthenticatedUser = Depends(require_roles("recruiter", "admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Upload 1 or more CVs (PDF/DOCX/TXT), anonymize in memory, embed, classify, and rank.

    Strictly follows SDD 2.2:
    1. Extract & validate (>= 50 words, <= 5 MB) strictly in memory.
    2. Anonymize PII before persistence & embedding (raw bytes discarded).
    3. Persist anonymized clean_text (pgcrypto encrypted on Postgres) to resumes.
    4. Read clean text, compute 384-d SBERT embedding, store vector + category prediction.
    5. Compute combined ranking score + matched/missing skills, persist to rankings.
    6. NEVER auto-reject any candidate (HITL only).
    """
    job = db.query(Job).filter(Job.id == job_id).first()
    if job is None:
        CV_REQUESTS_TOTAL.labels(status="validation_error").inc()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Lowongan id={job_id} tidak ditemukan.")

    if not files:
        CV_REQUESTS_TOTAL.labels(status="validation_error").inc()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Minimal satu berkas CV wajib diunggah.")

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    observed_scores: list[float] = []

    for upload in files:
        t0 = time.perf_counter()
        filename = upload.filename or "resume.txt"
        try:
            raw_bytes = await upload.read()
            # Step 1: Extract & validate in memory
            raw_text_lines = extract_cv_raw_lines(raw_bytes, filename)
            # Explicitly release raw bytes reference (no raw CV storage zone)
            del raw_bytes

            # Step 2: Mandatory PII anonymization
            clean_text = anonymize_text(raw_text_lines, use_ner=True)

            # Step 3: Persist anonymized CV to PostgreSQL first (SDD 2.2 #3)
            resume_row = create_anonymized_resume(db, clean_text=clean_text)

            # Step 4: Read clean_text from DB -> embed -> classify (SDD 2.2 #4)
            stored_clean = decrypt_clean_text(db, resume_row.clean_text)
            pred = model_service.predict_category(stored_clean)
            update_resume_embedding_and_prediction(
                db,
                resume_id=resume_row.id,
                embedding=pred.embedding or [],
                predicted_category=pred.predicted_category,
                confidence=pred.confidence,
                model_version=pred.model_version,
            )

            # Step 5: Ranking & Explainability (matched/missing skills)
            rank_info = model_service.rank_single(
                clean_text=stored_clean,
                cv_embedding=pred.embedding,
                job_description=job.description,
                mandatory_skills=list(job.mandatory_skills),
                job_embedding=job.embedding,
            )

            ranking_row = Ranking(
                job_id=job.id,
                resume_id=resume_row.id,
                rank_position=0,
                cosine_score=rank_info["cosine_score"],
                skill_coverage=rank_info["skill_coverage"],
                final_score=rank_info["final_score"],
                matched_skills=rank_info["matched_skills"],
                missing_skills=rank_info["missing_skills"],
                model_version=rank_info["model_version"],
            )
            db.add(ranking_row)
            db.commit()
            db.refresh(ranking_row)

            elapsed = time.perf_counter() - t0
            CV_INFERENCE_LATENCY_SECONDS.observe(elapsed)
            CV_REQUESTS_TOTAL.labels(status="success").inc()
            observed_scores.append(rank_info["final_score"])

            results.append({
                "ranking_id": ranking_row.id,
                "resume_id": resume_row.id,
                "candidate_code": resume_row.candidate_code,
                "filename": filename,
                "predicted_category": pred.predicted_category,
                "confidence": pred.confidence,
                "cosine_score": rank_info["cosine_score"],
                "skill_coverage": rank_info["skill_coverage"],
                "final_score": rank_info["final_score"],
                "matched_skills": rank_info["matched_skills"],
                "missing_skills": rank_info["missing_skills"],
                "model_version": rank_info["model_version"],
                "latency_seconds": round(elapsed, 4),
                "auto_rejected": False,  # System NEVER auto-rejects
            })
        except ExtractionValidationError as exc:
            CV_REQUESTS_TOTAL.labels(status="validation_error").inc()
            errors.append({"filename": filename, "error": str(exc)})
        except Exception as exc:
            logger.exception("System error while ranking %s", filename)
            CV_REQUESTS_TOTAL.labels(status="system_error").inc()
            errors.append({"filename": filename, "error": f"Kesalahan internal: {exc}"})

    if results:
        for item in results:
            item["rank_position"] = _compute_live_rank_position(
                db, job.id, item["final_score"], item["ranking_id"]
            )
        results.sort(key=lambda x: x["rank_position"])

    if observed_scores:
        drift_tracker.observe_scores(observed_scores)

    if not results and errors:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"message": "Semua berkas CV gagal divalidasi.", "errors": errors},
        )

    return {
        "job_id": job.id,
        "job_title": job.title,
        "processed_count": len(results),
        "error_count": len(errors),
        "results": results,
        "errors": errors,
    }


def _serialize_rankings(
    db: Session,
    rows: list[Ranking],
    rank_positions: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    if not rows:
        return []
    resume_ids = [r.resume_id for r in rows]
    resumes = {res.id: res for res in db.query(Resume).filter(Resume.id.in_(resume_ids)).all()}
    ranking_ids = [r.id for r in rows]
    logs = (
        db.query(AuditLog)
        .filter(AuditLog.ranking_id.in_(ranking_ids))
        .order_by(desc(AuditLog.created_at))
        .all()
    )
    latest_log: dict[int, AuditLog] = {}
    for lg in logs:
        if lg.ranking_id not in latest_log:
            latest_log[lg.ranking_id] = lg

    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        res = resumes.get(r.resume_id)
        lg = latest_log.get(r.id)
        pos = rank_positions[r.id] if (rank_positions and r.id in rank_positions) else idx
        out.append({
            "ranking_id": r.id,
            "job_id": r.job_id,
            "resume_id": r.resume_id,
            "candidate_code": res.candidate_code if res else None,
            "rank_position": pos,
            "predicted_category": res.predicted_category if res else None,
            "confidence": res.confidence if res else None,
            "cosine_score": r.cosine_score,
            "skill_coverage": r.skill_coverage,
            "final_score": r.final_score,
            "matched_skills": r.matched_skills,
            "missing_skills": r.missing_skills,
            "model_version": r.model_version,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "latest_decision": (
                {
                    "decision": lg.decision,
                    "reason_text": lg.reason_text,
                    "recruiter_username": lg.recruiter_username,
                    "is_random_sample": lg.is_random_sample,
                    "review_seconds": lg.review_seconds,
                    "created_at": lg.created_at.isoformat() if lg.created_at else None,
                }
                if lg
                else None
            ),
        })
    return out


@router.get("/rankings/{job_id}")
def get_rankings(
    job_id: int,
    _user: AuthenticatedUser = Depends(require_roles("recruiter", "admin", "validator")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    job = db.query(Job).filter(Job.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lowongan tidak ditemukan.")
    rows = (
        db.query(Ranking)
        .filter(Ranking.job_id == job_id)
        .order_by(desc(Ranking.final_score), Ranking.id)
        .all()
    )
    return {
        "job": {
            "id": job.id,
            "title": job.title,
            "category": job.category,
            "mandatory_skills": job.mandatory_skills,
        },
        "ranking_alpha": settings.ranking_alpha,
        "total_candidates": len(rows),
        "rankings": _serialize_rankings(db, rows),
    }


@router.get("/rankings/{job_id}/candidate/{resume_id}/explain")
def explain_ranked_candidate(
    job_id: int,
    resume_id: int,
    _user: AuthenticatedUser = Depends(require_roles("recruiter", "admin", "validator")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return Top-3 category probabilities, Local SHAP (SBERT), TF-IDF words, and skill checklist."""
    ranking = (
        db.query(Ranking)
        .filter(Ranking.job_id == job_id, Ranking.resume_id == resume_id)
        .first()
    )
    if ranking is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Peringkat kandidat tidak ditemukan.")
    resume = db.query(Resume).filter(Resume.id == resume_id).first()
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Data CV kandidat tidak ditemukan.")

    clean_text = decrypt_clean_text(db, resume.clean_text)
    model_service.load()
    top3 = model_service.predict_top_k(clean_text, embedding=resume.embedding, k=3)

    shap_info = None
    if not model_service.using_fallback and model_service.sbert_bundle and resume.embedding:
        try:
            shap_info = explain_sbert_shap(
                model_service.sbert_bundle,
                resume.embedding,
                predicted_category=resume.predicted_category,
                top_dims=10,
            )
        except Exception as exc:
            shap_info = {"error": f"SHAP tidak tersedia: {exc}"}

    tfidf_words = None
    if model_service.tfidf_bundle:
        try:
            tfidf_words = explain_tfidf_words(
                model_service.tfidf_bundle,
                clean_text,
                predicted_category=resume.predicted_category,
                top_k=8,
            )
        except Exception as exc:
            tfidf_words = {"error": str(exc)}

    return {
        "ranking_id": ranking.id,
        "resume_id": resume.id,
        "candidate_code": resume.candidate_code,
        "predicted_category": resume.predicted_category,
        "confidence": resume.confidence,
        "top3_categories": top3,
        "cosine_score": ranking.cosine_score,
        "skill_coverage": ranking.skill_coverage,
        "final_score": ranking.final_score,
        "ranking_alpha": settings.ranking_alpha,
        "matched_skills": ranking.matched_skills,
        "missing_skills": ranking.missing_skills,
        "shap_sbert": shap_info,
        "tfidf_word_contributions": tfidf_words,
    }


@router.get("/rankings/{job_id}/sample")
def get_random_sample_outside_top20(
    job_id: int,
    sample_size: int = Query(default=5, ge=1, le=20),
    _user: AuthenticatedUser = Depends(require_roles("recruiter", "admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Random sample of candidates ranked outside Top-20 to mitigate R3 (missed talent)."""
    job = db.query(Job).filter(Job.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lowongan tidak ditemukan.")

    all_ordered = (
        db.query(Ranking)
        .filter(Ranking.job_id == job_id)
        .order_by(desc(Ranking.final_score), Ranking.id)
        .all()
    )
    rank_map = {r.id: pos for pos, r in enumerate(all_ordered, start=1)}

    outside_top20 = all_ordered[20:]
    pool_note = "Sampel acak diambil dari kandidat di luar 20 peringkat teratas (rank > 20)."
    pool = outside_top20
    if not pool:
        if len(all_ordered) > 1:
            pool = all_ordered[len(all_ordered) // 2 :]
            pool_note = (
                "Jumlah kandidat pada lowongan ini <= 20; menampilkan sampel acak dari "
                "paruh bawah peringkat untuk tinjauan audit R3."
            )
        else:
            pool = all_ordered
            pool_note = "Belum tersedia kandidat di luar 20 peringkat teratas."

    chosen = random.sample(pool, k=min(sample_size, len(pool))) if pool else []
    return {
        "job_id": job.id,
        "pool_size": len(pool),
        "note": pool_note,
        "samples": _serialize_rankings(db, chosen, rank_positions=rank_map),
    }


# ---- HITL Decisions ----

@router.post("/decisions", status_code=status.HTTP_201_CREATED)
def submit_decision(
    payload: DecisionCreateRequest,
    user: AuthenticatedUser = Depends(require_roles("recruiter", "admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Record mandatory-reason HITL recruiter decision into append-only audit_logs."""
    if not payload.reason_text or not payload.reason_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Alasan keputusan (reason_text) wajib diisi dan tidak boleh kosong.",
        )
    try:
        log = record_decision(
            db,
            ranking_id=payload.ranking_id,
            recruiter_username=user.username,
            decision=payload.decision,
            reason_text=payload.reason_text,
            is_random_sample=payload.is_random_sample,
            review_seconds=payload.review_seconds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    ratio = compute_recruiter_agreement_ratio(db, top_k=10)
    if ratio is not None:
        CV_RECRUITER_AGREEMENT_RATIO.set(round(ratio, 4))

    return {
        "audit_log_id": log.id,
        "ranking_id": log.ranking_id,
        "recruiter_username": log.recruiter_username,
        "decision": log.decision,
        "reason_text": log.reason_text,
        "rank_position": log.rank_position,
        "is_random_sample": log.is_random_sample,
        "review_seconds": log.review_seconds,
        "recruiter_agreement_ratio_top10": round(ratio, 4) if ratio is not None else None,
        "created_at": log.created_at.isoformat() if log.created_at else None,
    }


# ---- Validator & Admin Evaluation / Audit / Explainability ----

@router.get("/admin/evaluation")
def get_admin_evaluation(
    resume_id: int | None = Query(default=None),
    _user: AuthenticatedUser = Depends(require_roles("validator", "admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return model metrics, fairness audit, audit log history, and optional SHAP/TF-IDF XAI."""
    eval_path = settings.models_dir / "evaluation_results.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}

    drift_path = settings.reports_dir / "drift_summary.json"
    drift_data = json.loads(drift_path.read_text(encoding="utf-8")) if drift_path.exists() else {}

    logs = db.query(AuditLog).order_by(desc(AuditLog.created_at)).limit(100).all()
    agreement = compute_recruiter_agreement_ratio(db, top_k=10)

    shap_info = None
    tfidf_words = None
    target_resume = None
    if resume_id is not None:
        target_resume = db.query(Resume).filter(Resume.id == resume_id).first()
    else:
        target_resume = db.query(Resume).order_by(desc(Resume.uploaded_at)).first()

    if target_resume is not None:
        clean = decrypt_clean_text(db, target_resume.clean_text)
        model_service.load()
        if not model_service.using_fallback and model_service.sbert_bundle and target_resume.embedding:
            try:
                shap_info = explain_sbert_shap(
                    model_service.sbert_bundle,
                    target_resume.embedding,
                    predicted_category=target_resume.predicted_category,
                )
            except Exception as exc:
                shap_info = {"error": f"SHAP tidak tersedia: {exc}"}
        if model_service.tfidf_bundle:
            try:
                tfidf_words = explain_tfidf_words(
                    model_service.tfidf_bundle,
                    clean,
                    predicted_category=target_resume.predicted_category,
                )
            except Exception as exc:
                tfidf_words = {"error": str(exc)}

    return {
        "active_model_version": model_service.model_version,
        "using_fallback": model_service.using_fallback,
        "recruiter_agreement_ratio_top10": round(agreement, 4) if agreement is not None else None,
        "agreement_warning_threshold": settings.agreement_warning_threshold,
        "evaluation_results": eval_data,
        "drift_summary": drift_data,
        "sample_explainability": {
            "resume_id": target_resume.id if target_resume else None,
            "candidate_code": target_resume.candidate_code if target_resume else None,
            "shap_sbert": shap_info,
            "tfidf_word_contributions": tfidf_words,
        },
        "audit_logs": [
            {
                "id": lg.id,
                "ranking_id": lg.ranking_id,
                "recruiter_username": lg.recruiter_username,
                "decision": lg.decision,
                "reason_text": lg.reason_text,
                "rank_position": lg.rank_position,
                "is_random_sample": lg.is_random_sample,
                "review_seconds": lg.review_seconds,
                "created_at": lg.created_at.isoformat() if lg.created_at else None,
            }
            for lg in logs
        ],
    }


@router.post("/admin/drift/update")
def update_live_drift_metrics(
    payload: DriftUpdateRequest,
    _user: AuthenticatedUser = Depends(require_roles("admin", "validator")),
) -> dict[str, Any]:
    """Observe batch ranking scores and update live Prometheus PSI gauge (used by drift_sim.py)."""
    obs = drift_tracker.observe_scores(payload.scores, replace_window=payload.replace_window)
    return {
        "condition": payload.condition,
        **obs,
        "alert_triggered": bool(obs["psi"] > settings.psi_warning_threshold),
    }


@router.post("/admin/purge-expired")
def trigger_retention_purge(
    _user: AuthenticatedUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    deleted_count = purge_expired(db)
    return {"purged_resumes": deleted_count}


# ---- UU PDP Data Subject Requests (/subjects/{candidate_code}) ----

@router.get("/subjects/{candidate_code}")
def subject_access(
    candidate_code: str,
    user: AuthenticatedUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return handle_dsr(db, candidate_code, "access", handled_by=user.username)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/subjects/{candidate_code}")
def subject_rectify(
    candidate_code: str,
    payload: SubjectRectifyRequest,
    user: AuthenticatedUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    anonymized = anonymize_text(payload.clean_text, use_ner=True)
    try:
        return handle_dsr(
            db,
            candidate_code,
            "rectify",
            handled_by=user.username,
            rectified_clean_text=anonymized,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/subjects/{candidate_code}")
def subject_delete(
    candidate_code: str,
    user: AuthenticatedUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return handle_dsr(db, candidate_code, "delete", handled_by=user.username)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
