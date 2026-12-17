"""Layer 2: Explainability (Matched/Missing Skills for recruiters; SHAP & TF-IDF words for validators)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.data.synthetic_labels import match_skills

logger = logging.getLogger(__name__)


def explain_for_recruiter(cv_text: str, mandatory_skills: list[str]) -> dict[str, Any]:
    """Primary human-readable explanation for recruiters (SDD Section 1.3 #3 & 4.2 #5)."""
    coverage, matched, missing = match_skills(cv_text, mandatory_skills)
    return {
        "skill_coverage": round(coverage, 4),
        "matched_skills": matched,
        "missing_skills": missing,
        "summary": (
            f"Memenuhi {len(matched)}/{len(mandatory_skills)} keterampilan wajib "
            f"({coverage * 100:.1f}%)."
        ),
    }


def explain_tfidf_words(
    tfidf_bundle: dict[str, Any],
    clean_text: str,
    predicted_category: str | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Word-level explanation using the TF-IDF Logistic Regression weights."""
    vectorizer = tfidf_bundle["vectorizer"]
    clf = tfidf_bundle["classifier"]
    X = vectorizer.transform([clean_text])
    classes = list(clf.classes_)

    if predicted_category and predicted_category in classes:
        class_idx = classes.index(predicted_category)
        target_cat = predicted_category
    else:
        probs = clf.predict_proba(X)[0]
        class_idx = int(np.argmax(probs))
        target_cat = str(classes[class_idx])

    feature_names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[class_idx]
    row = X.tocoo()

    contribs: list[tuple[str, float]] = []
    for col_idx, val in zip(row.col, row.data):
        contribs.append((str(feature_names[col_idx]), float(val * coefs[col_idx])))

    contribs.sort(key=lambda item: item[1], reverse=True)
    positive = [{"term": t, "contribution": round(w, 5)} for t, w in contribs[:top_k] if w > 0]
    negative = [
        {"term": t, "contribution": round(w, 5)}
        for t, w in sorted(contribs, key=lambda item: item[1])[:top_k]
        if w < 0
    ]
    return {
        "category": target_cat,
        "top_positive_terms": positive,
        "top_negative_terms": negative,
    }


def explain_sbert_shap(
    sbert_bundle: dict[str, Any],
    embedding: list[float] | np.ndarray,
    predicted_category: str | None = None,
    top_dims: int = 10,
) -> dict[str, Any]:
    """Secondary validator explanation via SHAP over 384-d SBERT embeddings (SDD 4.2 #5)."""
    import shap

    vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    # Use raw linear estimator if wrapped in CalibratedClassifierCV
    base_estimator = sbert_bundle.get("shap_estimator") or sbert_bundle["classifier"]
    background = sbert_bundle.get("shap_background")
    if background is None:
        background = np.zeros((1, vec.shape[1]), dtype=np.float32)
    else:
        background = np.asarray(background, dtype=np.float32)

    label_encoder = sbert_bundle.get("label_encoder")
    if label_encoder is not None:
        classes = [str(c) for c in label_encoder.classes_]
    else:
        classes = [str(c) for c in base_estimator.classes_]

    if predicted_category and predicted_category in classes:
        class_idx = classes.index(predicted_category)
        target_cat = predicted_category
    else:
        raw_pred = base_estimator.predict(vec)[0]
        target_cat = (
            str(label_encoder.inverse_transform([raw_pred])[0])
            if label_encoder is not None
            else str(raw_pred)
        )
        class_idx = classes.index(target_cat)

    est_name = type(base_estimator).__name__.lower()
    if "xgb" in est_name or "tree" in est_name or "forest" in est_name:
        explainer = shap.TreeExplainer(base_estimator)
        shap_vals = explainer.shap_values(vec)
        expected = explainer.expected_value
    else:
        explainer = shap.LinearExplainer(base_estimator, background)
        shap_vals = explainer.shap_values(vec)
        expected = explainer.expected_value

    # Normalize multi-class SHAP output shape across SHAP versions
    if isinstance(shap_vals, list):
        vals = np.asarray(shap_vals[class_idx]).reshape(-1)
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            # shape (1, n_features, n_classes)
            vals = arr[0, :, class_idx]
        elif arr.ndim == 2:
            vals = arr[0]
        else:
            vals = arr.reshape(-1)

    if isinstance(expected, (list, np.ndarray)):
        base_val = float(np.asarray(expected).reshape(-1)[min(class_idx, len(np.asarray(expected).reshape(-1)) - 1)])
    else:
        base_val = float(expected)

    order = np.argsort(-np.abs(vals))[:top_dims]
    top_dimensions = [
        {"dimension": f"emb_{int(d)}", "shap_value": round(float(vals[d]), 6)}
        for d in order
    ]
    return {
        "category": target_cat,
        "explainer_type": type(explainer).__name__,
        "base_value": round(base_val, 6),
        "sum_positive_shap": round(float(vals[vals > 0].sum()), 6),
        "sum_negative_shap": round(float(vals[vals < 0].sum()), 6),
        "net_shap_contribution": round(float(vals.sum()), 6),
        "top_embedding_dimensions": top_dimensions,
        "note": (
            "Nilai SHAP dihitung pada 384 dimensi embedding SBERT dan hanya bermakna "
            "sebagai kontribusi agregat terhadap kelas prediksi bagi validator model; "
            "untuk perekrut, gunakan penjelasan utama matched/missing skills."
        ),
    }
