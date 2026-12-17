"""Seed staging PostgreSQL with all ~497 real anonymized held-out test PDFs across all 5 jobs.

Replaces synthetic k6 load-test rows so the Recruiter Dashboard (KPI cards,
Top-10 Stacked Bar, Score Histogram, HITL Donut Chart, Top-3 Category Bar,
Local SHAP & Skill Checklist) reflects 100% real, unbiased PDFs from
dataset/archive/data/.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config import settings
from src.data.database import (
    AuditLog,
    Job,
    Ranking,
    Resume,
    compute_recruiter_agreement_ratio,
    default_retention_until,
    encrypt_clean_text,
    get_session_factory,
    init_db,
)
from src.data.synthetic_labels import match_skills
from src.modeling.embedder import embed_single
from src.modeling.ranker import build_job_query, compute_combined_score
from src.monitoring.metrics import CV_RECRUITER_AGREEMENT_RATIO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def seed_real_test_pdfs() -> None:
    init_db(seed_defaults=True)
    test_csv = settings.processed_dir / "pdf_test_anonymized.csv"
    emb_npz = settings.processed_dir / "pdf_sbert_embeddings.npz"
    if not test_csv.exists() or not emb_npz.exists():
        raise FileNotFoundError("Run src.modeling.evaluate_full_pdfs first.")

    test_df = pd.read_csv(test_csv)
    Ete = np.load(emb_npz)["Ete"]
    assert len(test_df) == len(Ete), "Mismatch between test CSV and embeddings."

    bundle = joblib.load(settings.models_dir / "sbert_improved.joblib")
    clf = bundle["classifier"]
    cal_clf = bundle.get("calibrated_classifier")
    model_version = bundle.get("model_version", "s5_sbert_linearsvc_v1")

    preds = clf.predict(Ete)
    if cal_clf is not None and hasattr(cal_clf, "predict_proba"):
        probs = cal_clf.predict_proba(Ete)
        confs = probs.max(axis=1)
    else:
        scores = clf.decision_function(Ete)
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        confs = (exp_s / exp_s.sum(axis=1, keepdims=True)).max(axis=1)

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        # Remove synthetic k6 dummy resumes/rankings cleanly (keep users, jobs, audit_logs intact)
        deleted_r = db.query(Ranking).delete()
        deleted_res = db.query(Resume).delete()
        db.commit()
        logger.info("Cleaned old rankings=%d and resumes=%d from staging DB.", deleted_r, deleted_res)

        jobs = db.query(Job).order_by(Job.id).all()
        if not jobs:
            raise RuntimeError("No jobs found in DB; start cv-api first to seed jobs.")

        # Ensure every job has a valid 384-d SBERT embedding
        job_vecs: dict[int, np.ndarray] = {}
        for job in jobs:
            if not job.embedding or len(job.embedding) != 384:
                q = build_job_query(job.description, list(job.mandatory_skills))
                v = embed_single(q)
                job.embedding = [float(x) for x in v.tolist()]
                job_vecs[job.id] = v
            else:
                v = np.asarray(job.embedding, dtype=np.float32)
                norm = np.linalg.norm(v)
                job_vecs[job.id] = v / norm if norm > 0 else v
        db.commit()

        now = datetime.now(timezone.utc)
        ret = default_retention_until(now)

        # Insert all ~497 real anonymized test PDFs (encrypted with pgcrypto on Postgres)
        resume_rows: list[Resume] = []
        for idx, row in test_df.iterrows():
            code = f"PDF-{row['id']}"
            enc_text = encrypt_clean_text(db, str(row["clean_text"]))
            res = Resume(
                candidate_code=code,
                clean_text=enc_text,
                embedding=[float(x) for x in Ete[idx].tolist()],
                predicted_category=str(preds[idx]),
                confidence=round(float(confs[idx]), 6),
                model_version=model_version,
                uploaded_at=now,
                retention_until=ret,
            )
            db.add(res)
            resume_rows.append(res)
        db.commit()
        for res in resume_rows:
            db.refresh(res)
        logger.info("Inserted %d real anonymized test PDFs (pgcrypto encrypted) into resumes.", len(resume_rows))

        # Rank all ~497 test PDFs against each of the 5 jobs
        alpha = settings.ranking_alpha
        total_rankings = 0
        for job in jobs:
            jv = job_vecs[job.id]
            cos_scores = (Ete @ jv).astype(np.float64)
            skills = list(job.mandatory_skills)
            scored_items = []
            for idx, res in enumerate(resume_rows):
                cov, matched, missing = match_skills(str(test_df.iloc[idx]["clean_text"]), skills)
                final = compute_combined_score(float(cos_scores[idx]), cov, alpha=alpha)
                scored_items.append((final, float(cos_scores[idx]), cov, matched, missing, res.id))

            scored_items.sort(key=lambda x: x[0], reverse=True)
            ranking_objs = []
            for pos, (final, cos, cov, matched, missing, res_id) in enumerate(scored_items, start=1):
                ranking_objs.append(
                    Ranking(
                        job_id=job.id,
                        resume_id=res_id,
                        rank_position=pos,
                        cosine_score=round(cos, 6),
                        skill_coverage=round(cov, 6),
                        final_score=round(final, 6),
                        matched_skills=matched,
                        missing_skills=missing,
                        model_version=model_version,
                        created_at=now,
                    )
                )
            db.add_all(ranking_objs)
            db.commit()
            total_rankings += len(ranking_objs)
            logger.info("Ranked %d real PDFs for job #%d (%s) | top_score=%.4f", len(ranking_objs), job.id, job.title, scored_items[0][0])

        # Add clean sample HITL decisions on Top-10 of Job #1 (Web Developer) so Donut Chart & Agreement Ratio are realistic
        top_web = (
            db.query(Ranking)
            .filter(Ranking.job_id == jobs[0].id)
            .order_by(Ranking.rank_position)
            .limit(10)
            .all()
        )
        sample_decisions = [
            (0, "shortlist", "Pengalaman kuat dalam pengembangan web, API, dan database SQL.", 28.4, False),
            (1, "shortlist", "Keterampilan teknis sesuai kebutuhan inti Web Developer.", 31.2, False),
            (2, "shortlist", "Latar belakang IT relevan dengan cakupan keterampilan tinggi.", 25.0, False),
            (3, "shortlist", "Memenuhi mayoritas keterampilan wajib dan pengalaman proyek web.", 22.8, False),
            (4, "hold", "Keterampilan cukup baik namun pengalaman API masih terbatas.", 35.6, False),
            (5, "shortlist", "Kandidat relevan untuk tahap wawancara teknis.", 27.1, False),
            (6, "shortlist", "Pengalaman jaringan dan pengembangan web memadai.", 24.5, False),
            (7, "reject", "Fokus pengalaman lebih ke administrasi umum dibanding pengembangan web.", 41.0, False),
        ]
        for idx_d, dec, reason, rev_s, is_rand in sample_decisions:
            if idx_d < len(top_web):
                rk = top_web[idx_d]
                db.add(
                    AuditLog(
                        ranking_id=rk.id,
                        recruiter_username="recruiter",
                        decision=dec,
                        reason_text=reason,
                        rank_position=rk.rank_position,
                        is_random_sample=is_rand,
                        review_seconds=rev_s,
                        created_at=now,
                    )
                )
        db.commit()

        ratio = compute_recruiter_agreement_ratio(db, top_k=10)
        if ratio is not None:
            CV_RECRUITER_AGREEMENT_RATIO.set(round(ratio, 4))
        row_cnt = db.execute(text("SELECT count(*) FROM resumes")).scalar()
        logger.info("Staging DB ready: resumes=%d, rankings=%d, top10_agreement=%.4f", row_cnt, total_rankings, ratio or 0.0)


if __name__ == "__main__":
    seed_real_test_pdfs()
