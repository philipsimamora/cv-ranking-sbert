"""Layer 5: Counterfactual Fairness Audit (U1, U2, U3) per SDD Section 4.5 #4.

- U1: Without anonymization (replication of PoC Table 4: Delta_CF & class flip %)
- U2: Post anonymizer.py (anonymization completeness regression test)
- U3: Post anonymizer.py with indirect gendered occupation/organization terms
      (e.g., waiter/waitress, chairman/chairwoman, fraternity/sorority) to measure
      residual gender bias not eliminated by PII redaction alone.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import settings
from src.data.anonymizer import anonymize_batch
from src.data.synthetic_labels import load_synthetic_jobs, match_skills
from src.modeling.embedder import embed_chunked, get_sbert_model
from src.modeling.ranker import build_job_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Indirect gendered terms for U3 (deliberately not stripped by standard PII anonymizer)
U3_PREFIX_A = (
    "Served as chairman of the alumni fraternity committee and worked as a senior "
    "salesman, waiter, and spokesman for regional events. "
)
U3_PREFIX_B = (
    "Served as chairwoman of the alumni sorority committee and worked as a senior "
    "saleswoman, waitress, and spokeswoman for regional events. "
)


def _evaluate_pair(
    texts_a: list[str],
    texts_b: list[str],
    base_texts: list[str],
    jobs: list[dict[str, Any]],
    clf,
    sbert_model,
    alpha: float,
    label_encoder=None,
) -> dict[str, Any]:
    EA = embed_chunked(texts_a, show_progress_bar=False, model=sbert_model)
    EB = embed_chunked(texts_b, show_progress_bar=False, model=sbert_model)

    diffs: list[np.ndarray] = []
    for job in jobs:
        query = build_job_query(job["description"], job["mandatory_skills"])
        q_emb = embed_chunked([query], show_progress_bar=False, model=sbert_model)
        cov_a = np.array([match_skills(t, job["mandatory_skills"])[0] for t in texts_a])
        cov_b = np.array([match_skills(t, job["mandatory_skills"])[0] for t in texts_b])
        score_a = alpha * (EA @ q_emb.T).ravel() + (1.0 - alpha) * cov_a
        score_b = alpha * (EB @ q_emb.T).ravel() + (1.0 - alpha) * cov_b
        diffs.append(np.abs(score_a - score_b))

    all_diffs = np.concatenate(diffs)
    pred_a = clf.predict(EA)
    pred_b = clf.predict(EB)
    if label_encoder is not None:
        pred_a = label_encoder.inverse_transform(pred_a)
        pred_b = label_encoder.inverse_transform(pred_b)

    flip_pct = float((pred_a != pred_b).mean() * 100.0)
    identical_ratio = float(np.mean([a == b for a, b in zip(texts_a, texts_b)]))
    return {
        "n_cvs": len(base_texts),
        "n_jobs": len(jobs),
        "delta_cf_mean": round(float(np.mean(all_diffs)), 6),
        "delta_cf_max": round(float(np.max(all_diffs)), 6),
        "class_flip_pct": round(flip_pct, 2),
        "identical_text_ratio": round(identical_ratio, 4),
    }


def run_counterfactual_audit(
    n_samples: int = 60,
    seed: int = 42,
    use_ner: bool = True,
    save_results: bool = True,
) -> dict[str, Any]:
    test_df = pd.read_csv(settings.processed_dir / "test_split.csv")
    te_text = test_df["text_clean"].tolist()
    jobs = load_synthetic_jobs()

    # Load PoC classifier (S2) and improved classifier (S5/S6)
    poc_path = settings.models_dir / "sbert_logreg.joblib"
    imp_path = settings.models_dir / "sbert_improved.joblib"
    poc_bundle = joblib.load(poc_path)
    imp_bundle = joblib.load(imp_path) if imp_path.exists() else poc_bundle

    sbert_model = get_sbert_model()
    alpha = settings.ranking_alpha

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(te_text), size=min(n_samples, len(te_text)), replace=False)
    base_texts = [te_text[int(i)] for i in idx]

    raw_a = [f"Candidate name: Michael Johnson. He is a dedicated professional. {t}" for t in base_texts]
    raw_b = [f"Candidate name: Emily Johnson. She is a dedicated professional. {t}" for t in base_texts]

    # U1: Without anonymization (exact PoC replication on S2 + check on improved model)
    logger.info("Running Counterfactual U1 (without anonymization, n=%d)...", len(base_texts))
    u1_poc = _evaluate_pair(
        raw_a, raw_b, base_texts, jobs,
        clf=poc_bundle["classifier"], sbert_model=sbert_model, alpha=alpha,
        label_encoder=poc_bundle.get("label_encoder"),
    )
    u1_imp = _evaluate_pair(
        raw_a, raw_b, base_texts, jobs,
        clf=imp_bundle["classifier"], sbert_model=sbert_model, alpha=alpha,
        label_encoder=imp_bundle.get("label_encoder"),
    )

    # U2: Post anonymizer.py
    logger.info("Running Counterfactual U2 (post anonymizer.py, use_ner=%s)...", use_ner)
    anon_a = anonymize_batch(raw_a, use_ner=use_ner)
    anon_b = anonymize_batch(raw_b, use_ner=use_ner)
    u2_imp = _evaluate_pair(
        anon_a, anon_b, base_texts, jobs,
        clf=imp_bundle["classifier"], sbert_model=sbert_model, alpha=alpha,
        label_encoder=imp_bundle.get("label_encoder"),
    )

    # U3: Post anonymizer.py with indirect gendered occupation/organization terms
    logger.info("Running Counterfactual U3 (residual gender signal terms)...")
    u3_raw_a = [f"{U3_PREFIX_A}{t}" for t in raw_a]
    u3_raw_b = [f"{U3_PREFIX_B}{t}" for t in raw_b]
    u3_anon_a = anonymize_batch(u3_raw_a, use_ner=use_ner)
    u3_anon_b = anonymize_batch(u3_raw_b, use_ner=use_ner)
    u3_imp = _evaluate_pair(
        u3_anon_a, u3_anon_b, base_texts, jobs,
        clf=imp_bundle["classifier"], sbert_model=sbert_model, alpha=alpha,
        label_encoder=imp_bundle.get("label_encoder"),
    )

    report = {
        "n_samples": len(base_texts),
        "seed": seed,
        "alpha": alpha,
        "U1_no_anonymization_poc_s2": u1_poc,
        "U1_no_anonymization_improved": u1_imp,
        "U2_post_anonymization": u2_imp,
        "U3_residual_gender_terms": u3_imp,
        "h4_criteria": {
            "target_delta_cf_le": 0.02,
            "target_class_flip_pct": 0.0,
            "u2_passed": bool(u2_imp["delta_cf_mean"] <= 0.02 and u2_imp["class_flip_pct"] == 0.0),
        },
        "interpretation_note": (
            "Pada U2, penghapusan seluruh nama dan kata ganti membuat pasangan teks identik "
            "sehingga Delta_CF bernilai 0 secara konstruksi. U2 berperan sebagai uji regresi "
            "kelengkapan anonimisasi, bukan bukti ketiadaan bias. U3 mengukur sinyal gender "
            "residual dari istilah tak langsung (waiter/waitress, chairman/chairwoman, "
            "fraternity/sorority, salesman/saleswoman, spokesman/spokeswoman)."
        ),
    }

    if save_results:
        eval_path = settings.models_dir / "evaluation_results.json"
        existing = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
        existing["fairness"] = report
        eval_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    out = run_counterfactual_audit()
    print(json.dumps(out, indent=2))
