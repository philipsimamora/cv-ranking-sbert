"""AC-7: Security tests (401 without API Key, 403 on RBAC role violation, HTTPS-only UI)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import settings
from src.data.database import configure_database, init_db
from src.modeling.ranker import PredictionResult, model_service


class _StubModelService:
    """Fast deterministic stub so security/HITL API tests don't reload SBERT weights."""

    model_version = "stub_sbert_test"
    using_fallback = False

    def load(self, force_fallback: bool = False) -> None:
        return None

    def embed_text(self, text: str) -> list[float]:
        return [0.1] * 16

    def predict_category(self, clean_text: str, embedding=None) -> PredictionResult:
        return PredictionResult(
            predicted_category="INFORMATION-TECHNOLOGY",
            confidence=0.91,
            model_version=self.model_version,
            embedding=[0.1] * 16,
            is_fallback=False,
        )

    def rank_single(self, clean_text, cv_embedding, job_description, mandatory_skills, job_embedding=None, alpha=None):
        return {
            "cosine_score": 0.72,
            "skill_coverage": 0.5,
            "final_score": 0.654,
            "matched_skills": mandatory_skills[: len(mandatory_skills) // 2],
            "missing_skills": mandatory_skills[len(mandatory_skills) // 2 :],
            "model_version": self.model_version,
        }


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_security.sqlite"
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


def _login(client: TestClient, username: str, password: str) -> str:
    resp = client.post(
        "/auth/login",
        headers={"X-API-Key": settings.api_key},
        json={"username": username, "password": password},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


def test_missing_or_invalid_api_key_returns_401(api_client: TestClient):
    # /health does not require API key
    assert api_client.get("/health").status_code == 200

    # Protected endpoints must reject missing API key with 401
    r_login = api_client.post("/auth/login", json={"username": "admin", "password": "admin123!"})
    assert r_login.status_code == 401

    r_jobs = api_client.get("/jobs")
    assert r_jobs.status_code == 401

    r_bad_key = api_client.get("/jobs", headers={"X-API-Key": "invalid-key"})
    assert r_bad_key.status_code == 401


def test_rbac_role_violations_return_403(api_client: TestClient):
    hm_token = _login(api_client, "hiring_manager", "hm123!")
    rec_token = _login(api_client, "recruiter", "recruiter123!")
    val_token = _login(api_client, "validator", "validator123!")

    hm_headers = {"X-API-Key": settings.api_key, "Authorization": f"Bearer {hm_token}"}
    rec_headers = {"X-API-Key": settings.api_key, "Authorization": f"Bearer {rec_token}"}
    val_headers = {"X-API-Key": settings.api_key, "Authorization": f"Bearer {val_token}"}

    # Hiring manager CAN create jobs
    job_payload = {
        "title": "Backend Engineer",
        "category": "INFORMATION-TECHNOLOGY",
        "description": "Build and maintain FastAPI microservices and PostgreSQL databases.",
        "mandatory_skills": ["python", "fastapi", "sql", "docker"],
    }
    r_create = api_client.post("/jobs", headers=hm_headers, json=job_payload)
    assert r_create.status_code == 201

    # Recruiter CANNOT create jobs -> 403
    assert api_client.post("/jobs", headers=rec_headers, json=job_payload).status_code == 403

    # Recruiter CANNOT access validator/admin evaluation -> 403
    assert api_client.get("/admin/evaluation", headers=rec_headers).status_code == 403

    # Validator CAN access evaluation -> 200
    assert api_client.get("/admin/evaluation", headers=val_headers).status_code == 200

    # Validator CANNOT delete data subjects (admin only) -> 403
    assert api_client.delete("/subjects/CAND-NONEXISTENT", headers=val_headers).status_code == 403

    # Hiring manager CANNOT submit recruiter decisions -> 403
    assert (
        api_client.post(
            "/decisions",
            headers=hm_headers,
            json={"ranking_id": 1, "decision": "shortlist", "reason_text": "Unauthorized role"},
        ).status_code
        == 403
    )


def test_https_proxy_enforces_tls_and_blocks_external_metrics():
    caddyfile = (settings.project_root / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    compose = (settings.project_root / "docker-compose.yml").read_text(encoding="utf-8")

    assert "tls internal" in caddyfile
    assert "/metrics" in caddyfile and "403" in caddyfile
    # cv-ui must not expose host port 8501 directly (only reachable via Caddy HTTPS)
    assert "8501:8501" not in compose
