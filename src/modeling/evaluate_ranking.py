"""Layer 2: Ranking evaluation (S3 TF-IDF cosine, S4a SBERT cosine, S4b SBERT combined)."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score
from sklearn.metrics.pairwise import cosine_similarity

from src.config import settings
from src.data.synthetic_labels import build_relevance_labels, load_synthetic_jobs
from src.modeling.embedder import embed_chunked
from src.modeling.ranker import build_job_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_ranking_scenarios(
    test_texts: list[str],
    test_categories: list[str],
    tfidf_vectorizer,
    Xte_tfidf,
    Ete_sbert: np.ndarray,
    alpha: float | None = None,
    log_to_mlflow: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute NDCG@10 and Precision@10 for S3, S4a, and S4b across the 5 synthetic jobs."""
    a = settings.ranking_alpha if alpha is None else alpha
    jobs = load_synthetic_jobs()

    scenario_keys = {
        "S3_tfidf_cos": "tfidf_cos",
        "S4a_sbert_cos": "sbert_cos",
        "S4b_sbert_combined": "sbert_combined",
    }
    ndcg_scores: dict[str, list[float]] = {k: [] for k in scenario_keys}
    p10_scores: dict[str, list[float]] = {k: [] for k in scenario_keys}
    per_job_details: dict[str, dict[str, Any]] = {}
    all_reference_combined_scores: list[float] = []

    for job in jobs:
        title = job["title"]
        target_cat = job["category"]
        desc = job["description"]
        skills = job["mandatory_skills"]
        query = build_job_query(desc, skills)

        rel, cov = build_relevance_labels(test_texts, test_categories, target_cat, skills)

        s_tfidf = cosine_similarity(tfidf_vectorizer.transform([query]), Xte_tfidf).ravel()
        q_emb = embed_chunked([query], show_progress_bar=False)
        s_sbert_cos = (Ete_sbert @ q_emb.T).ravel()
        s_sbert_comb = a * s_sbert_cos + (1.0 - a) * cov

        all_reference_combined_scores.extend([float(x) for x in s_sbert_comb.tolist()])

        scores_map = {
            "S3_tfidf_cos": s_tfidf,
            "S4a_sbert_cos": s_sbert_cos,
            "S4b_sbert_combined": s_sbert_comb,
        }
        job_detail: dict[str, Any] = {"category": target_cat, "skills": skills}
        for key, scores in scores_map.items():
            ndcg_val = float(ndcg_score([rel], [scores], k=10))
            top10_idx = np.argsort(-scores)[:10]
            p10_val = float((rel[top10_idx] >= 1).mean())
            ndcg_scores[key].append(ndcg_val)
            p10_scores[key].append(p10_val)
            job_detail[key] = {
                "ndcg@10": round(ndcg_val, 4),
                "precision@10": round(p10_val, 4),
            }
        per_job_details[title] = job_detail

    summary: dict[str, Any] = {
        "alpha": a,
        "caveat": (
            "Label relevansi sintetis (0/1/2) menggunakan daftar keterampilan wajib yang sama "
            "dengan komponen C_skill pada S4b; sehingga NDCG@10 S4b mengukur kesesuaian "
            "terhadap aturan pelabelan tersebut (SDD 4.2 #6 & Bab 9 #2)."
        ),
        "scenarios": {},
        "per_job": per_job_details,
    }

    for key in scenario_keys:
        mean_ndcg = round(float(np.mean(ndcg_scores[key])), 4)
        mean_p10 = round(float(np.mean(p10_scores[key])), 4)
        summary["scenarios"][key] = {
            "ndcg@10": mean_ndcg,
            "precision@10": mean_p10,
        }
        if log_to_mlflow:
            with mlflow.start_run(run_name=key):
                mlflow.log_params({"scenario": key, "alpha": a if key == "S4b_sbert_combined" else 1.0})
                mlflow.log_metrics({"ndcg_at_10": mean_ndcg, "precision_at_10": mean_p10})
        logger.info("%s -> NDCG@10=%.4f, Precision@10=%.4f", key, mean_ndcg, mean_p10)

    # Store reference score percentiles/histogram edges for PSI drift monitoring (10 bins)
    ref_arr = np.asarray(all_reference_combined_scores, dtype=np.float64)
    reference_payload = {
        "alpha": a,
        "n_samples": int(len(ref_arr)),
        "mean": round(float(ref_arr.mean()), 6),
        "std": round(float(ref_arr.std()), 6),
        "scores": [round(float(x), 6) for x in ref_arr.tolist()],
    }
    return summary, reference_payload


def main() -> None:
    test_df = pd.read_csv(settings.processed_dir / "test_split.csv")
    emb_data = np.load(settings.processed_dir / "sbert_embeddings.npz")
    tfidf_bundle = joblib.load(settings.models_dir / "tfidf_baseline.joblib")
    vectorizer = tfidf_bundle["vectorizer"]
    Xte_t = vectorizer.transform(test_df["text_clean"].tolist())

    mlflow.set_tracking_uri(settings.mlruns_dir.as_uri())
    mlflow.set_experiment("cv-ranking-sbert-staging")

    summary, ref_payload = evaluate_ranking_scenarios(
        test_texts=test_df["text_clean"].tolist(),
        test_categories=test_df["Category"].tolist(),
        tfidf_vectorizer=vectorizer,
        Xte_tfidf=Xte_t,
        Ete_sbert=emb_data["Ete"],
        alpha=settings.ranking_alpha,
        log_to_mlflow=True,
    )

    eval_path = settings.models_dir / "evaluation_results.json"
    existing = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    existing["ranking"] = summary
    eval_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    ref_path = settings.models_dir / "reference_scores.json"
    ref_path.write_text(json.dumps(ref_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary["scenarios"], indent=2))


if __name__ == "__main__":
    main()
