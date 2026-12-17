"""Layer 2: Combined CV ranking (cosine similarity + mandatory skill coverage) & model service."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.config import settings
from src.data.synthetic_labels import match_skills
from src.modeling.embedder import embed_chunked, embed_single, get_sbert_model

logger = logging.getLogger(__name__)


def build_job_query(description: str, mandatory_skills: list[str]) -> str:
    """Build ranking query string matching PoC script line 77."""
    if mandatory_skills:
        return f"{description} Skills: {', '.join(mandatory_skills)}"
    return description


def compute_combined_score(
    cosine_score: float,
    skill_coverage: float,
    alpha: float | None = None,
) -> float:
    """Equation (3): S_combined = alpha * S_cos + (1 - alpha) * C_skill."""
    a = settings.ranking_alpha if alpha is None else alpha
    return float(a * cosine_score + (1.0 - a) * skill_coverage)


def score_candidate(
    cv_text: str,
    cv_vector: np.ndarray,
    job_vector: np.ndarray,
    mandatory_skills: list[str],
    alpha: float | None = None,
) -> dict[str, Any]:
    """Compute cosine similarity, skill coverage, combined score, and matched/missing skills."""
    cv_norm = np.linalg.norm(cv_vector)
    job_norm = np.linalg.norm(job_vector)
    if cv_norm == 0 or job_norm == 0:
        cos = 0.0
    else:
        cos = float(np.dot(cv_vector, job_vector) / (cv_norm * job_norm))

    coverage, matched, missing = match_skills(cv_text, mandatory_skills)
    final = compute_combined_score(cos, coverage, alpha=alpha)
    return {
        "cosine_score": round(cos, 6),
        "skill_coverage": round(coverage, 6),
        "final_score": round(final, 6),
        "matched_skills": matched,
        "missing_skills": missing,
    }


@dataclass
class PredictionResult:
    predicted_category: str
    confidence: float
    model_version: str
    embedding: list[float] | None
    is_fallback: bool


class ModelService:
    """Loads SBERT + improved classifier with automatic fallback to TF-IDF (SDD 4.2 #4)."""

    def __init__(self) -> None:
        self.sbert_model = None
        self.sbert_bundle: dict[str, Any] | None = None
        self.tfidf_bundle: dict[str, Any] | None = None
        self.using_fallback: bool = False
        self.model_version: str = "uninitialized"
        self._loaded: bool = False

    def load(self, force_fallback: bool = False) -> None:
        if self._loaded and not force_fallback:
            return

        # Always try to load TF-IDF bundle (used both as fallback and for word-level XAI)
        fallback_path = Path(settings.project_root) / settings.fallback_model_path
        if fallback_path.exists():
            self.tfidf_bundle = joblib.load(fallback_path)

        if force_fallback:
            self._activate_fallback("forced_fallback")
            self._loaded = True
            return

        active_path = Path(settings.project_root) / settings.active_model_path
        poc_path = Path(settings.project_root) / "models" / "sbert_logreg.joblib"
        target_path = active_path if active_path.exists() else poc_path

        try:
            self.sbert_model = get_sbert_model()
            if not target_path.exists():
                raise FileNotFoundError(f"SBERT classifier artifact not found at {target_path}")
            self.sbert_bundle = joblib.load(target_path)
            self.using_fallback = False
            self.model_version = self.sbert_bundle.get("model_version", target_path.stem)
            logger.info("ModelService loaded SBERT model: %s", self.model_version)
        except Exception as exc:
            logger.error("Failed to load SBERT stack (%s); falling back to TF-IDF.", exc)
            self._activate_fallback(str(exc))

        self._loaded = True

    def _activate_fallback(self, reason: str) -> None:
        if self.tfidf_bundle is None:
            raise RuntimeError(f"SBERT failed ({reason}) and TF-IDF fallback bundle is missing.")
        self.using_fallback = True
        self.model_version = self.tfidf_bundle.get("model_version", "tfidf_fallback_s1")
        logger.warning("ModelService active in TF-IDF fallback mode: %s", self.model_version)

    def embed_text(self, text: str) -> list[float] | None:
        self.load()
        if self.using_fallback or self.sbert_model is None:
            return None
        vec = embed_single(text, model=self.sbert_model)
        return [float(x) for x in vec.tolist()]

    def embed_texts(self, texts: list[str]) -> np.ndarray | None:
        self.load()
        if self.using_fallback or self.sbert_model is None:
            return None
        return embed_chunked(texts, model=self.sbert_model)

    def predict_category(self, clean_text: str, embedding: list[float] | None = None) -> PredictionResult:
        self.load()
        if not self.using_fallback and self.sbert_bundle is not None:
            vec = (
                np.asarray(embedding, dtype=np.float32)
                if embedding is not None
                else embed_single(clean_text, model=self.sbert_model)
            )
            X = vec.reshape(1, -1)
            clf = self.sbert_bundle["classifier"]
            label_encoder = self.sbert_bundle.get("label_encoder")

            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X)[0]
                best_idx = int(np.argmax(probs))
                confidence = float(probs[best_idx])
                raw_pred = clf.classes_[best_idx]
            elif hasattr(clf, "decision_function"):
                scores = clf.decision_function(X)[0]
                # Softmax over decision margins as monotonic confidence proxy
                shifted = scores - np.max(scores)
                exp_s = np.exp(shifted)
                probs = exp_s / np.sum(exp_s)
                best_idx = int(np.argmax(probs))
                confidence = float(probs[best_idx])
                raw_pred = clf.classes_[best_idx]
            else:
                raw_pred = clf.predict(X)[0]
                confidence = 1.0

            category = (
                str(label_encoder.inverse_transform([raw_pred])[0])
                if label_encoder is not None
                else str(raw_pred)
            )
            return PredictionResult(
                predicted_category=category,
                confidence=round(confidence, 6),
                model_version=self.model_version,
                embedding=[float(x) for x in vec.tolist()],
                is_fallback=False,
            )

        # Fallback: TF-IDF S1/S3
        vectorizer = self.tfidf_bundle["vectorizer"]
        clf = self.tfidf_bundle["classifier"]
        X_t = vectorizer.transform([clean_text])
        probs = clf.predict_proba(X_t)[0]
        best_idx = int(np.argmax(probs))
        return PredictionResult(
            predicted_category=str(clf.classes_[best_idx]),
            confidence=round(float(probs[best_idx]), 6),
            model_version=self.model_version,
            embedding=None,
            is_fallback=True,
        )

    def predict_top_k(
        self,
        clean_text: str,
        embedding: list[float] | None = None,
        k: int = 3,
    ) -> list[dict[str, Any]]:
        """Return top-k predicted categories with calibrated/softmax probabilities."""
        self.load()
        if not self.using_fallback and self.sbert_bundle is not None:
            vec = (
                np.asarray(embedding, dtype=np.float32)
                if embedding is not None and len(embedding) > 0
                else embed_single(clean_text, model=self.sbert_model)
            )
            X = vec.reshape(1, -1)
            # Prefer calibrated classifier when available for smooth probabilities
            clf = self.sbert_bundle.get("calibrated_classifier") or self.sbert_bundle["classifier"]
            label_encoder = self.sbert_bundle.get("label_encoder")

            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X)[0]
                classes = clf.classes_
            elif hasattr(clf, "decision_function"):
                scores = clf.decision_function(X)[0]
                shifted = scores - np.max(scores)
                exp_s = np.exp(shifted)
                probs = exp_s / np.sum(exp_s)
                classes = clf.classes_
            else:
                pred = clf.predict(X)[0]
                cat = str(label_encoder.inverse_transform([pred])[0]) if label_encoder is not None else str(pred)
                return [{"category": cat, "probability": 1.0}]

            top_idx = np.argsort(-probs)[:k]
            out: list[dict[str, Any]] = []
            for idx in top_idx:
                raw_cls = classes[int(idx)]
                cat = str(label_encoder.inverse_transform([raw_cls])[0]) if label_encoder is not None else str(raw_cls)
                out.append({"category": cat, "probability": round(float(probs[int(idx)]), 4)})
            return out

        vectorizer = self.tfidf_bundle["vectorizer"]
        clf = self.tfidf_bundle["classifier"]
        probs = clf.predict_proba(vectorizer.transform([clean_text]))[0]
        top_idx = np.argsort(-probs)[:k]
        return [
            {"category": str(clf.classes_[int(i)]), "probability": round(float(probs[int(i)]), 4)}
            for i in top_idx
        ]

    def rank_single(
        self,
        clean_text: str,
        cv_embedding: list[float] | None,
        job_description: str,
        mandatory_skills: list[str],
        job_embedding: list[float] | None = None,
        alpha: float | None = None,
    ) -> dict[str, Any]:
        self.load()
        query = build_job_query(job_description, mandatory_skills)

        if not self.using_fallback and self.sbert_model is not None:
            cv_vec = (
                np.asarray(cv_embedding, dtype=np.float32)
                if cv_embedding is not None
                else embed_single(clean_text, model=self.sbert_model)
            )
            job_vec = (
                np.asarray(job_embedding, dtype=np.float32)
                if job_embedding is not None
                else embed_single(query, model=self.sbert_model)
            )
            res = score_candidate(clean_text, cv_vec, job_vec, mandatory_skills, alpha=alpha)
            res["model_version"] = self.model_version
            return res

        # TF-IDF fallback cosine + skill coverage
        vectorizer = self.tfidf_bundle["vectorizer"]
        q_vec = vectorizer.transform([query])
        d_vec = vectorizer.transform([clean_text])
        cos = float(cosine_similarity(q_vec, d_vec)[0, 0])
        coverage, matched, missing = match_skills(clean_text, mandatory_skills)
        final = compute_combined_score(cos, coverage, alpha=alpha)
        return {
            "cosine_score": round(cos, 6),
            "skill_coverage": round(coverage, 6),
            "final_score": round(final, 6),
            "matched_skills": matched,
            "missing_skills": missing,
            "model_version": self.model_version,
        }


model_service = ModelService()
