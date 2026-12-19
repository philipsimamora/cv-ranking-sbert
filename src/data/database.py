"""Layer 1 & Layer 5: PostgreSQL schema, pgcrypto encryption, CRUD, audit log, and retention purge."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    and_,
    create_engine,
    or_,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.config import settings

logger = logging.getLogger(__name__)

# Use JSONB on PostgreSQL and standard JSON on SQLite (for isolated unit tests)
JSONType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(32), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        CheckConstraint(
            "role IN ('admin', 'hiring_manager', 'recruiter', 'validator')",
            name="ck_users_role",
        ),
    )


class Job(Base):
    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(200), nullable=False)
    category = Column(String(100), nullable=False)
    description = Column(Text, nullable=False)
    mandatory_skills = Column(JSONType, nullable=False)
    embedding = Column(JSONType, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class Resume(Base):
    __tablename__ = "resumes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    candidate_code = Column(String(64), unique=True, nullable=False, index=True)
    # Stored encrypted with pgcrypto pgp_sym_encrypt (armored) on PostgreSQL
    clean_text = Column(Text, nullable=False)
    embedding = Column(JSONType, nullable=True)
    predicted_category = Column(String(100), nullable=True)
    confidence = Column(Float, nullable=True)
    model_version = Column(String(100), nullable=True)
    uploaded_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    retention_until = Column(DateTime(timezone=True), nullable=False)


class Ranking(Base):
    __tablename__ = "rankings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(Integer, ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    resume_id = Column(Integer, ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False, index=True)
    rank_position = Column(Integer, nullable=False)
    cosine_score = Column(Float, nullable=False)
    skill_coverage = Column(Float, nullable=False)
    final_score = Column(Float, nullable=False)
    matched_skills = Column(JSONType, nullable=False)
    missing_skills = Column(JSONType, nullable=False)
    model_version = Column(String(100), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class AuditLog(Base):
    """Append-only table for HITL recruiter decisions (no UPDATE/DELETE for cv_app)."""

    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    # Kept without ON DELETE CASCADE so audit trail persists even after retention purge
    ranking_id = Column(Integer, nullable=False, index=True)
    recruiter_username = Column(String(100), nullable=False)
    decision = Column(String(20), nullable=False)
    reason_text = Column(Text, nullable=False)
    rank_position = Column(Integer, nullable=False)
    is_random_sample = Column(Boolean, default=False, nullable=False)
    review_seconds = Column(Float, nullable=False, default=0.0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        CheckConstraint("decision IN ('shortlist', 'hold', 'reject')", name="ck_audit_decision"),
        CheckConstraint("length(trim(reason_text)) > 0", name="ck_audit_reason_nonempty"),
    )


class DataSubjectRequest(Base):
    __tablename__ = "data_subject_requests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    candidate_code = Column(String(64), nullable=False, index=True)
    request_type = Column(String(20), nullable=False)
    status = Column(String(32), nullable=False, default="completed")
    handled_by = Column(String(100), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        CheckConstraint("request_type IN ('access', 'rectify', 'delete')", name="ck_dsr_type"),
    )


def create_db_engine(database_url: str | None = None):
    url = database_url or settings.get_database_url(role="app")
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


_engine = None
_SessionLocal = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_db_engine()
    return _engine


def get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False)
    return _SessionLocal


def configure_database(database_url: str) -> None:
    """Rebind global engine/session factory (used by tests or CLI scripts)."""
    global _engine, _SessionLocal
    _engine = create_db_engine(database_url)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)


def get_db():
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def is_postgres(db: Session) -> bool:
    return db.bind is not None and db.bind.dialect.name == "postgresql"


def encrypt_clean_text(db: Session, plaintext: str) -> str:
    """Encrypt clean_text using PostgreSQL pgcrypto (pgp_sym_encrypt + armor) when on Postgres."""
    if is_postgres(db):
        row = db.execute(
            text("SELECT armor(pgp_sym_encrypt(:pt, :key))"),
            {"pt": plaintext, "key": settings.pgcrypto_key},
        ).fetchone()
        if row and row[0]:
            return str(row[0])
    return plaintext


def decrypt_clean_text(db: Session, stored_text: str) -> str:
    """Decrypt clean_text using PostgreSQL pgcrypto when armored PGP payload is present."""
    if is_postgres(db) and stored_text.startswith("-----BEGIN PGP MESSAGE-----"):
        row = db.execute(
            text("SELECT pgp_sym_decrypt(dearmor(:ct), :key)"),
            {"ct": stored_text, "key": settings.pgcrypto_key},
        ).fetchone()
        if row and row[0] is not None:
            return str(row[0])
    return stored_text


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


DEFAULT_STAGING_USERS = [
    ("admin", "admin123!", "admin"),
    ("hiring_manager", "hm123!", "hiring_manager"),
    ("recruiter", "recruiter123!", "recruiter"),
    ("validator", "validator123!", "validator"),
]


def init_db(seed_defaults: bool = True) -> None:
    """Enable pgcrypto on Postgres, create tables if missing, and seed default RBAC users."""
    engine = get_engine()
    if engine.dialect.name == "postgresql":
        try:
            with engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto"))
        except Exception as exc:
            logger.warning("Could not ensure pgcrypto extension automatically: %s", exc)
    Base.metadata.create_all(bind=engine)
    if not seed_defaults:
        return
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        for username, plain_pw, role in DEFAULT_STAGING_USERS:
            existing = db.query(User).filter(User.username == username).first()
            if existing is None:
                db.add(User(username=username, password_hash=hash_password(plain_pw), role=role))
        db.commit()


def generate_candidate_code() -> str:
    return f"CAND-{uuid.uuid4().hex[:10].upper()}"


def default_retention_until(base_time: datetime | None = None) -> datetime:
    now = base_time or datetime.now(timezone.utc)
    # 12 months policy (365 days) per SDD 4.1 #4
    return now + timedelta(days=30 * settings.retention_months)


def create_anonymized_resume(
    db: Session,
    clean_text: str,
    embedding: list[float] | None = None,
    predicted_category: str | None = None,
    confidence: float | None = None,
    model_version: str | None = None,
    candidate_code: str | None = None,
) -> Resume:
    """Persist anonymized CV text (encrypted with pgcrypto on Postgres) and return row."""
    code = candidate_code or generate_candidate_code()
    stored_text = encrypt_clean_text(db, clean_text)
    now = datetime.now(timezone.utc)
    resume = Resume(
        candidate_code=code,
        clean_text=stored_text,
        embedding=embedding,
        predicted_category=predicted_category,
        confidence=confidence,
        model_version=model_version,
        uploaded_at=now,
        retention_until=default_retention_until(now),
    )
    db.add(resume)
    db.commit()
    db.refresh(resume)
    return resume


def update_resume_embedding_and_prediction(
    db: Session,
    resume_id: int,
    embedding: list[float],
    predicted_category: str,
    confidence: float,
    model_version: str,
) -> Resume:
    """Update vector and classification prediction following SDD 2.2 flow step 4."""
    resume = db.query(Resume).filter(Resume.id == resume_id).first()
    if resume is None:
        raise ValueError(f"Resume id={resume_id} not found.")
    resume.embedding = embedding
    resume.predicted_category = predicted_category
    resume.confidence = confidence
    resume.model_version = model_version
    db.commit()
    db.refresh(resume)
    return resume


def record_decision(
    db: Session,
    ranking_id: int,
    recruiter_username: str,
    decision: str,
    reason_text: str,
    is_random_sample: bool = False,
    review_seconds: float = 0.0,
) -> AuditLog:
    """Append a recruiter HITL decision to audit_logs and update retention for reject/hold."""
    clean_reason = (reason_text or "").strip()
    if not clean_reason:
        raise ValueError("Alasan keputusan (reason_text) wajib diisi.")
    if decision not in ("shortlist", "hold", "reject"):
        raise ValueError("Keputusan harus salah satu dari: shortlist, hold, reject.")

    ranking = db.query(Ranking).filter(Ranking.id == ranking_id).first()
    if ranking is None:
        raise ValueError(f"Ranking id={ranking_id} tidak ditemukan.")

    live_rank = (
        db.query(Ranking)
        .filter(
            Ranking.job_id == ranking.job_id,
            or_(
                Ranking.final_score > ranking.final_score,
                and_(Ranking.final_score == ranking.final_score, Ranking.id < ranking.id),
            ),
        )
        .count()
        + 1
    )

    now = datetime.now(timezone.utc)
    log = AuditLog(
        ranking_id=ranking.id,
        recruiter_username=recruiter_username,
        decision=decision,
        reason_text=clean_reason,
        rank_position=live_rank,
        is_random_sample=is_random_sample,
        review_seconds=max(0.0, float(review_seconds)),
        created_at=now,
    )
    db.add(log)

    # SDD 4.1 #4: update retention_until upon reject/hold decision
    if decision in ("reject", "hold"):
        resume = db.query(Resume).filter(Resume.id == ranking.resume_id).first()
        if resume is not None:
            resume.retention_until = default_retention_until(now)

    db.commit()
    db.refresh(log)
    return log


def compute_recruiter_agreement_ratio(db: Session, top_k: int = 10) -> float | None:
    """Working definition (SDD 4.4 #1): proportion of reviewed top-10 candidates shortlisted."""
    logs = db.query(AuditLog).filter(AuditLog.rank_position <= top_k).all()
    if not logs:
        return None
    shortlisted = sum(1 for item in logs if item.decision == "shortlist")
    return shortlisted / len(logs)


def purge_expired(db: Session, now: datetime | None = None) -> int:
    """Scheduled retention job: delete expired resumes (audit_logs stay intact)."""
    cutoff = now or datetime.now(timezone.utc)
    expired = db.query(Resume).filter(Resume.retention_until < cutoff).all()
    count = len(expired)
    for res in expired:
        db.delete(res)
    db.commit()
    return count


def handle_dsr(
    db: Session,
    candidate_code: str,
    request_type: str,
    handled_by: str,
    rectified_clean_text: str | None = None,
) -> dict[str, Any]:
    """Process UU PDP Data Subject Requests: access, rectify, or delete."""
    resume = db.query(Resume).filter(Resume.candidate_code == candidate_code).first()
    if resume is None:
        raise ValueError(f"Kandidat dengan kode '{candidate_code}' tidak ditemukan.")

    result: dict[str, Any] = {"candidate_code": candidate_code, "request_type": request_type}
    if request_type == "access":
        result["data"] = {
            "candidate_code": resume.candidate_code,
            "clean_text": decrypt_clean_text(db, resume.clean_text),
            "predicted_category": resume.predicted_category,
            "confidence": resume.confidence,
            "model_version": resume.model_version,
            "uploaded_at": resume.uploaded_at.isoformat() if resume.uploaded_at else None,
            "retention_until": resume.retention_until.isoformat() if resume.retention_until else None,
        }
    elif request_type == "rectify":
        if not rectified_clean_text or not rectified_clean_text.strip():
            raise ValueError("Teks perbaikan wajib disediakan untuk permintaan rectify.")
        resume.clean_text = encrypt_clean_text(db, rectified_clean_text)
        result["status"] = "rectified"
    elif request_type == "delete":
        db.delete(resume)
        result["status"] = "deleted"
    else:
        raise ValueError("request_type harus salah satu dari: access, rectify, delete.")

    dsr = DataSubjectRequest(
        candidate_code=candidate_code,
        request_type=request_type,
        status="completed",
        handled_by=handled_by,
    )
    db.add(dsr)
    db.commit()
    return result
