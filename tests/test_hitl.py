"""AC-6: Human-in-the-Loop (HITL) tests — no auto-rejection, mandatory reason, retention purge."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import settings
from src.data.database import (
    AuditLog,
    Resume,
    configure_database,
    get_session_factory,
    init_db,
    purge_expired,
)
from src.modeling.ranker import PredictionResult, model_service


class _StubModelService:
    model_version = "stub_hitl_sbert"
    using_fallback = False

    def load(self, force_fallback: bool = False) -> None:
        return None

    def embed_text(self, text: str) -> list[float]:
        return [0.2] * 16

    def predict_category(self, clean_text: str, embedding=None) -> PredictionResult:
        return PredictionResult(
            predicted_category="INFORMATION-TECHNOLOGY",
            confidence=0.88,
            model_version=self.model_version,
            embedding=[0.2] * 16,
            is_fallback=False,
        )

    def rank_single(self, clean_text, cv_embedding, job_description, mandatory_skills, job_embedding=None, alpha=None):
        return {
            "cosine_score": 0.15,
            "skill_coverage": 0.0,
            "final_score": 0.105,  # Intentionally very low score to prove NO auto-rejection
            "matched_skills": [],
            "missing_skills": list(mandatory_skills),
            "model_version": self.model_version,
        }


@pytest.fixture()
def hitl_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_hitl.sqlite"
    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db(seed_defaults=True)

    stub = _StubModelService()
    monkeypatch.setattr(model_service, "load", stub.load)
    monkeypatch.setattr(model_service, "embed_text", stub.embed_text)
    monkeypatch.setattr(model_service, "predict_category", stub.predict_category)
    monkeypatch.setattr(model_service, "rank_single", stub.rank_single)
    monkeypatch.setattr(model_service, "model_version", stub.model_version)
    monkeypatch.setattr(model_service, "using_fallback", False)

    with TestClient(app) as client:
        yield client


def _auth_headers(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post(
        "/auth/login",
        headers={"X-API-Key": settings.api_key},
        json={"username": username, "password": password},
    )
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"X-API-Key": settings.api_key, "Authorization": f"Bearer {token}"}


def test_no_auto_rejection_and_reject_requires_reason(hitl_client: TestClient):
    hm_headers = _auth_headers(hitl_client, "hiring_manager", "hm123!")
    rec_headers = _auth_headers(hitl_client, "recruiter", "recruiter123!")

    job_resp = hitl_client.post(
        "/jobs",
        headers=hm_headers,
        json={
            "title": "Web Developer",
            "category": "INFORMATION-TECHNOLOGY",
            "description": "Develop web applications, APIs, and SQL databases.",
            "mandatory_skills": ["javascript", "html", "sql", "python", "api", "network"],
        },
    )
    assert job_resp.status_code == 201
    job_id = job_resp.json()["id"]

    # Upload a low-matching valid CV (>= 50 words)
    cv_text = " ".join(
        [
            "Experienced culinary assistant managing bakery schedules, pastry inventories, "
            "customer counter service, hygiene compliance, and daily kitchen preparation."
        ]
        * 5
    )
    rank_resp = hitl_client.post(
        "/resumes/rank",
        headers=rec_headers,
        data={"job_id": str(job_id)},
        files=[("files", ("low_score_cv.txt", cv_text.encode("utf-8"), "text/plain"))],
    )
    assert rank_resp.status_code == 200, rank_resp.text
    payload = rank_resp.json()
    assert payload["processed_count"] == 1
    first = payload["results"][0]
    assert first["auto_rejected"] is False
    ranking_id = first["ranking_id"]

    # Verify ZERO automatic decisions exist in audit_logs (AC-6)
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        assert db.query(AuditLog).count() == 0

    # Reject without reason_text -> MUST FAIL (422)
    r_empty = hitl_client.post(
        "/decisions",
        headers=rec_headers,
        json={"ranking_id": ranking_id, "decision": "reject", "reason_text": ""},
    )
    assert r_empty.status_code == 422

    # Reject with whitespace-only reason_text -> MUST FAIL (422)
    r_ws = hitl_client.post(
        "/decisions",
        headers=rec_headers,
        json={"ranking_id": ranking_id, "decision": "reject", "reason_text": "    "},
    )
    assert r_ws.status_code == 422

    # Still zero rows in audit_logs
    with SessionLocal() as db:
        assert db.query(AuditLog).count() == 0

    # Reject WITH valid reason_text -> MUST SUCCEED (201)
    r_ok = hitl_client.post(
        "/decisions",
        headers=rec_headers,
        json={
            "ranking_id": ranking_id,
            "decision": "reject",
            "reason_text": "Pengalaman kandidat tidak sesuai kebutuhan pengembangan web dan API.",
            "is_random_sample": True,
            "review_seconds": 18.5,
        },
    )
    assert r_ok.status_code == 201, r_ok.text
    assert r_ok.json()["decision"] == "reject"
    assert r_ok.json()["review_seconds"] == 18.5
    assert r_ok.json()["is_random_sample"] is True

    # Retention purge removes expired resumes while preserving append-only audit_logs
    with SessionLocal() as db:
        res = db.query(Resume).first()
        assert res is not None
        res.retention_until = datetime.now(timezone.utc) - timedelta(days=1)
        db.commit()

        purged = purge_expired(db)
        assert purged == 1
        assert db.query(Resume).count() == 0
        # Append-only audit log remains preserved
        assert db.query(AuditLog).count() == 1
