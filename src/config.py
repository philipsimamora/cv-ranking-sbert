"""Centralized configuration for CV Ranking SBERT staging system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # Paths
    project_root: Path = PROJECT_ROOT
    raw_data_path: Path = PROJECT_ROOT / "data" / "raw" / "Resume.csv"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    jobs_synthetic_path: Path = PROJECT_ROOT / "data" / "jobs_synthetic.json"
    models_dir: Path = PROJECT_ROOT / "models"
    mlruns_dir: Path = PROJECT_ROOT / "mlruns"
    reports_dir: Path = PROJECT_ROOT / "monitoring" / "reports"

    # Database
    db_host: str = os.getenv("DB_HOST", "127.0.0.1")
    db_port: int = int(os.getenv("DB_PORT", "5432"))
    db_name: str = os.getenv("POSTGRES_DB", "cv_ranking")
    db_app_user: str = os.getenv("DB_APP_USER", "cv_app")
    db_app_password: str = os.getenv("DB_APP_PASSWORD", "staging_cv_app_2026_secure")
    db_auditor_user: str = os.getenv("DB_AUDITOR_USER", "cv_auditor")
    db_auditor_password: str = os.getenv("DB_AUDITOR_PASSWORD", "staging_cv_auditor_2026_secure")
    db_sslmode: str = os.getenv("DB_SSLMODE", "prefer")
    database_url_override: str = os.getenv("DATABASE_URL", "")
    pgcrypto_key: str = os.getenv("PGCRYPTO_KEY", "cvrank-pgcrypto-key-2026-aes256-staging")

    # Security
    api_key: str = os.getenv("API_KEY", "cvrank-staging-apikey-9f4e2a7c8b1d3e5f6a0c2d4e6f8a1b3c")
    jwt_secret: str = os.getenv("JWT_SECRET", "cvrank-staging-jwt-secret-7c3b5a9e1f2d4c6a8b0e2f4a6c8d0e2f")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

    # Modeling & Ranking
    sbert_model_name: str = os.getenv("SBERT_MODEL_NAME", "all-MiniLM-L6-v2")
    chunk_words: int = 200
    max_chunks: int = 8
    ranking_alpha: float = float(os.getenv("RANKING_ALPHA", "0.7"))
    active_model_path: str = os.getenv("ACTIVE_MODEL_PATH", "models/sbert_improved.joblib")
    fallback_model_path: str = os.getenv("FALLBACK_MODEL_PATH", "models/tfidf_baseline.joblib")

    # Data Validation & Retention
    min_word_count: int = int(os.getenv("MIN_WORD_COUNT", "50"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "5"))
    retention_months: int = int(os.getenv("RETENTION_MONTHS", "12"))

    # Monitoring & Drift
    psi_bins: int = 10
    psi_warning_threshold: float = float(os.getenv("PSI_WARNING_THRESHOLD", "0.20"))
    agreement_warning_threshold: float = float(os.getenv("AGREEMENT_WARNING_THRESHOLD", "0.60"))

    # Cost Estimation (SNATI paper: Rp 1.500/hour for 2 vCPU server)
    hourly_cost_idr: float = 1500.0

    # UI -> API URL
    api_url: str = os.getenv("API_URL", "http://127.0.0.1:8080")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def get_database_url(self, role: str = "app") -> str:
        if self.database_url_override:
            url = self.database_url_override.strip()
            if url.startswith("postgres://"):
                url = "postgresql+psycopg2://" + url[len("postgres://") :]
            elif url.startswith("postgresql://"):
                url = "postgresql+psycopg2://" + url[len("postgresql://") :]
            return url
        user = self.db_app_user if role == "app" else self.db_auditor_user
        password = self.db_app_password if role == "app" else self.db_auditor_password
        return (
            f"postgresql+psycopg2://{user}:{password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}?sslmode={self.db_sslmode}"
        )


settings = Settings()
