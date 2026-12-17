"""Layer 2: Training & Evaluation Pipeline for Scenarios S1-S7 with MLflow tracking.

Implements SDD Section 4.2 #2:
- Data cleaning replicating script_python_poc_sebelumnya.py (2,481 valid CVs from 2,484)
- Stratified 80/20 split (1,984 train / 497 test, random_state=42)
- S1: TF-IDF (20k, 1-2 ngram, english stopwords, sublinear_tf) + LogReg (C=5, balanced)
- S2: SBERT (all-MiniLM-L6-v2, 200w x max 8, L2) + LogReg (C=10, balanced) [PoC replication]
- S3, S4a, S4b: Ranking evaluation (TF-IDF cos, SBERT cos, SBERT combined alpha=0.7)
- S5: SBERT + LinearSVC with hyperparameter tuning
- S6: SBERT + XGBoost with hyperparameter tuning
- S7: Best of S5/S6 (or S2) + merging overlapping categories (FINANCE + ACCOUNTANT, plus
      top confused pairs report)
"""

from __future__ import annotations

import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.config import settings
from src.modeling.embedder import embed_chunked
from src.modeling.evaluate_ranking import evaluate_ranking_scenarios

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_and_clean_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    """Clean Resume.csv matching PoC script lines 10-16."""
    path = csv_path or settings.raw_data_path
    df = pd.read_csv(path)
    raw_count = len(df)
    df = df.dropna(subset=["Resume_str", "Category"]).copy()
    df["text_clean"] = df["Resume_str"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text_clean"].str.split().str.len() >= settings.min_word_count]
    df = df.drop_duplicates(subset="text_clean").reset_index(drop=True)
    logger.info(
        "Dataset loaded: raw=%d -> cleaned=%d | categories=%d",
        raw_count,
        len(df),
        df["Category"].nunique(),
    )
    return df


def get_or_compute_split_and_embeddings(
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Create/load stratified 80/20 split and cached 384-d SBERT embeddings."""
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    train_csv = settings.processed_dir / "train_split.csv"
    test_csv = settings.processed_dir / "test_split.csv"
    emb_npz = settings.processed_dir / "sbert_embeddings.npz"

    if not force_recompute and train_csv.exists() and test_csv.exists() and emb_npz.exists():
        logger.info("Loading cached train/test split and SBERT embeddings from %s", settings.processed_dir)
        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)
        data = np.load(emb_npz)
        return train_df, test_df, data["Etr"], data["Ete"]

    df = load_and_clean_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text_clean"],
        df["Category"],
        test_size=0.2,
        stratify=df["Category"],
        random_state=42,
    )
    train_df = pd.DataFrame({"text_clean": X_tr.values, "Category": y_tr.values})
    test_df = pd.DataFrame({"text_clean": X_te.values, "Category": y_te.values})
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    logger.info("Encoding %d train CVs and %d test CVs with %s...", len(train_df), len(test_df), settings.sbert_model_name)
    t0 = time.perf_counter()
    Etr = embed_chunked(train_df["text_clean"].tolist(), show_progress_bar=True)
    Ete = embed_chunked(test_df["text_clean"].tolist(), show_progress_bar=True)
    logger.info("SBERT encoding completed in %.2fs", time.perf_counter() - t0)

    np.savez_compressed(emb_npz, Etr=Etr, Ete=Ete)
    return train_df, test_df, Etr, Ete


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        normalize="true",
        xticks_rotation=90,
        values_format=".2f",
        ax=ax,
        colorbar=False,
    )
    plt.title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def identify_top_confused_pairs(y_true: np.ndarray, y_pred: np.ndarray, top_n: int = 5) -> list[dict[str, Any]]:
    """Inspect confusion matrix off-diagonal entries to justify S7 overlapping category merges."""
    labels = sorted(list(set(y_true) | set(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pairs: dict[tuple[str, str], int] = {}
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            mutual = int(cm[i, j] + cm[j, i])
            if mutual > 0:
                pairs[(labels[i], labels[j])] = mutual
    ranked = sorted(pairs.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [
        {"pair": [a, b], "mutual_errors": count}
        for (a, b), count in ranked
    ]


def run_training_pipeline(force_recompute: bool = False) -> dict[str, Any]:
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.mlruns_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(settings.mlruns_dir.as_uri())
    mlflow.set_experiment("cv-ranking-sbert-staging")

    train_df, test_df, Etr, Ete = get_or_compute_split_and_embeddings(force_recompute=force_recompute)
    X_tr = train_df["text_clean"].tolist()
    X_te = test_df["text_clean"].tolist()
    y_tr = train_df["Category"].values
    y_te = test_df["Category"].values

    # Small representative background sample for LinearExplainer SHAP (100 samples)
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(Etr), size=min(100, len(Etr)), replace=False)
    shap_background = Etr[bg_idx].astype(np.float32)

    results: dict[str, Any] = {
        "metadata": {
            "total_cleaned_cvs": int(len(train_df) + len(test_df)),
            "train_size": int(len(train_df)),
            "test_size": int(len(test_df)),
            "num_categories": int(train_df["Category"].nunique()),
            "sbert_model": settings.sbert_model_name,
            "ranking_alpha": settings.ranking_alpha,
            "python_version": platform.python_version(),
        },
        "classification": {},
        "ranking": {},
    }

    # ------------------------------------------------------------------
    # S1: Baseline TF-IDF + Logistic Regression
    # ------------------------------------------------------------------
    logger.info("Running S1: TF-IDF + Logistic Regression (baseline & fallback)...")
    with mlflow.start_run(run_name="S1_tfidf_baseline"):
        tfidf = TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        Xtr_t = tfidf.fit_transform(X_tr)
        Xte_t = tfidf.transform(X_te)
        clf_t = LogisticRegression(max_iter=2000, class_weight="balanced", C=5, random_state=42)
        clf_t.fit(Xtr_t, y_tr)
        pred_t = clf_t.predict(Xte_t)

        s1_f1 = round(float(f1_score(y_te, pred_t, average="macro")), 4)
        s1_acc = round(float(accuracy_score(y_te, pred_t)), 4)
        mlflow.log_params({
            "scenario": "S1",
            "representation": "tfidf",
            "max_features": 20000,
            "ngram_range": "1-2",
            "classifier": "LogisticRegression",
            "C": 5,
            "class_weight": "balanced",
        })
        mlflow.log_metrics({"macro_f1": s1_f1, "accuracy": s1_acc})

        tfidf_path = settings.models_dir / "tfidf_baseline.joblib"
        joblib.dump(
            {
                "vectorizer": tfidf,
                "classifier": clf_t,
                "model_version": "s1_tfidf_logreg_v1",
                "metrics": {"macro_f1": s1_f1, "accuracy": s1_acc},
            },
            tfidf_path,
        )
        mlflow.log_artifact(str(tfidf_path))

        results["classification"]["S1_tfidf_baseline"] = {
            "macro_f1": s1_f1,
            "accuracy": s1_acc,
            "artifact": str(tfidf_path.relative_to(settings.project_root)),
        }
        logger.info("S1 complete: macro_f1=%.4f, accuracy=%.4f", s1_f1, s1_acc)

    # ------------------------------------------------------------------
    # S2: SBERT + Logistic Regression (PoC Replication)
    # ------------------------------------------------------------------
    logger.info("Running S2: SBERT + Logistic Regression (PoC replication)...")
    with mlflow.start_run(run_name="S2_sbert_logreg_poc"):
        clf_s = LogisticRegression(max_iter=3000, class_weight="balanced", C=10, random_state=42)
        clf_s.fit(Etr, y_tr)
        pred_s = clf_s.predict(Ete)

        s2_f1 = round(float(f1_score(y_te, pred_s, average="macro")), 4)
        s2_acc = round(float(accuracy_score(y_te, pred_s)), 4)
        mlflow.log_params({
            "scenario": "S2",
            "representation": settings.sbert_model_name,
            "chunk_words": settings.chunk_words,
            "max_chunks": settings.max_chunks,
            "classifier": "LogisticRegression",
            "C": 10,
            "class_weight": "balanced",
        })
        mlflow.log_metrics({"macro_f1": s2_f1, "accuracy": s2_acc})

        s2_path = settings.models_dir / "sbert_logreg.joblib"
        joblib.dump(
            {
                "classifier": clf_s,
                "shap_estimator": clf_s,
                "shap_background": shap_background,
                "model_version": "s2_sbert_logreg_poc_v1",
                "metrics": {"macro_f1": s2_f1, "accuracy": s2_acc},
            },
            s2_path,
        )

        cm_path = settings.models_dir / "confusion_sbert.png"
        save_confusion_matrix(y_te, pred_s, "Confusion Matrix SBERT S2 (ternormalisasi)", cm_path)
        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(s2_path))

        top_confused = identify_top_confused_pairs(y_te, pred_s, top_n=8)
        results["classification"]["S2_sbert_logreg_poc"] = {
            "macro_f1": s2_f1,
            "accuracy": s2_acc,
            "top_confused_pairs": top_confused,
            "classification_report": classification_report(y_te, pred_s, output_dict=True, zero_division=0),
            "artifact": str(s2_path.relative_to(settings.project_root)),
        }
        logger.info("S2 complete: macro_f1=%.4f, accuracy=%.4f", s2_f1, s2_acc)

    # ------------------------------------------------------------------
    # S3, S4a, S4b: Ranking Evaluation (TF-IDF cos, SBERT cos, SBERT combined)
    # ------------------------------------------------------------------
    logger.info("Running S3, S4a, S4b: Ranking evaluation on 5 synthetic jobs...")
    ranking_res, ref_scores = evaluate_ranking_scenarios(
        test_texts=X_te,
        test_categories=list(y_te),
        tfidf_vectorizer=tfidf,
        Xte_tfidf=Xte_t,
        Ete_sbert=Ete,
        alpha=settings.ranking_alpha,
        log_to_mlflow=True,
    )
    results["ranking"] = ranking_res

    ref_scores_path = settings.models_dir / "reference_scores.json"
    with open(ref_scores_path, "w", encoding="utf-8") as fh:
        json.dump(ref_scores, fh, indent=2)

    # ------------------------------------------------------------------
    # S5: Post-PoC Improvement 1 - SBERT + LinearSVC (Hyperparameter Tuning)
    # ------------------------------------------------------------------
    logger.info("Running S5: SBERT + LinearSVC with GridSearchCV...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with mlflow.start_run(run_name="S5_sbert_linearsvc_tuned"):
        param_grid_svc = {
            "C": [0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
            "class_weight": ["balanced", None],
        }
        grid_svc = GridSearchCV(
            LinearSVC(max_iter=5000, random_state=42),
            param_grid=param_grid_svc,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
        )
        grid_svc.fit(Etr, y_tr)
        best_svc = grid_svc.best_estimator_
        pred_svc = best_svc.predict(Ete)

        s5_f1 = round(float(f1_score(y_te, pred_svc, average="macro")), 4)
        s5_acc = round(float(accuracy_score(y_te, pred_svc)), 4)
        s5_cv_f1 = round(float(grid_svc.best_score_), 4)

        # Calibrated wrapper for calibrated probability confidence while keeping raw LinearSVC for SHAP
        cal_svc = CalibratedClassifierCV(best_svc, cv=5, method="sigmoid")
        cal_svc.fit(Etr, y_tr)
        pred_cal = cal_svc.predict(Ete)
        s5_cal_f1 = round(float(f1_score(y_te, pred_cal, average="macro")), 4)

        mlflow.log_params({
            "scenario": "S5",
            "representation": settings.sbert_model_name,
            "classifier": "LinearSVC",
            **{f"best_{k}": str(v) for k, v in grid_svc.best_params_.items()},
        })
        mlflow.log_metrics({
            "cv_macro_f1": s5_cv_f1,
            "macro_f1": s5_f1,
            "calibrated_macro_f1": s5_cal_f1,
            "accuracy": s5_acc,
        })

        results["classification"]["S5_sbert_linearsvc"] = {
            "best_params": grid_svc.best_params_,
            "cv_macro_f1": s5_cv_f1,
            "macro_f1": s5_f1,
            "calibrated_macro_f1": s5_cal_f1,
            "accuracy": s5_acc,
        }
        logger.info("S5 complete: best_params=%s, macro_f1=%.4f, accuracy=%.4f", grid_svc.best_params_, s5_f1, s5_acc)

    # ------------------------------------------------------------------
    # S6: Post-PoC Improvement 1 - SBERT + XGBoost (Hyperparameter Tuning)
    # ------------------------------------------------------------------
    logger.info("Running S6: SBERT + XGBoost with hyperparameter tuning...")
    le = LabelEncoder()
    y_tr_enc = le.fit_transform(y_tr)

    with mlflow.start_run(run_name="S6_sbert_xgboost_tuned"):
        xgb_candidates = [
            {"max_depth": 3, "learning_rate": 0.1, "n_estimators": 100, "subsample": 0.8, "colsample_bytree": 0.4},
            {"max_depth": 3, "learning_rate": 0.2, "n_estimators": 120, "subsample": 0.8, "colsample_bytree": 0.4},
            {"max_depth": 5, "learning_rate": 0.1, "n_estimators": 100, "subsample": 0.8, "colsample_bytree": 0.4},
            {"max_depth": 4, "learning_rate": 0.15, "n_estimators": 120, "subsample": 0.8, "colsample_bytree": 0.5},
        ]
        skf_xgb = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        best_xgb_score = -1.0
        best_xgb_params: dict[str, Any] = xgb_candidates[0]

        for idx_c, params in enumerate(xgb_candidates, start=1):
            fold_scores: list[float] = []
            for tr_i, va_i in skf_xgb.split(Etr, y_tr_enc):
                m_xgb = XGBClassifier(
                    objective="multi:softprob",
                    num_class=len(le.classes_),
                    eval_metric="mlogloss",
                    tree_method="hist",
                    n_jobs=8,
                    random_state=42,
                    **params,
                )
                m_xgb.fit(Etr[tr_i], y_tr_enc[tr_i])
                p_va = m_xgb.predict(Etr[va_i])
                fold_scores.append(float(f1_score(y_tr_enc[va_i], p_va, average="macro")))
            mean_cv = float(np.mean(fold_scores))
            logger.info("S6 candidate %d/%d %s -> 3-fold CV macro_f1=%.4f", idx_c, len(xgb_candidates), params, mean_cv)
            if mean_cv > best_xgb_score:
                best_xgb_score = mean_cv
                best_xgb_params = params

        best_xgb = XGBClassifier(
            objective="multi:softprob",
            num_class=len(le.classes_),
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=8,
            random_state=42,
            **best_xgb_params,
        )
        best_xgb.fit(Etr, y_tr_enc)
        pred_xgb_enc = best_xgb.predict(Ete)
        pred_xgb = le.inverse_transform(pred_xgb_enc)

        s6_f1 = round(float(f1_score(y_te, pred_xgb, average="macro")), 4)
        s6_acc = round(float(accuracy_score(y_te, pred_xgb)), 4)
        s6_cv_f1 = round(best_xgb_score, 4)

        mlflow.log_params({
            "scenario": "S6",
            "representation": settings.sbert_model_name,
            "classifier": "XGBClassifier",
            **{f"best_{k}": str(v) for k, v in best_xgb_params.items()},
        })
        mlflow.log_metrics({
            "cv_macro_f1": s6_cv_f1,
            "macro_f1": s6_f1,
            "accuracy": s6_acc,
        })

        results["classification"]["S6_sbert_xgboost"] = {
            "best_params": best_xgb_params,
            "cv_macro_f1": s6_cv_f1,
            "macro_f1": s6_f1,
            "accuracy": s6_acc,
        }
        logger.info("S6 complete: best_params=%s, macro_f1=%.4f, accuracy=%.4f", best_xgb_params, s6_f1, s6_acc)

    # Select best 24-class post-PoC model for production serving (models/sbert_improved.joblib)
    improved_path = settings.models_dir / "sbert_improved.joblib"
    if s5_f1 >= s6_f1:
        best_post_poc_name = "S5_sbert_linearsvc"
        best_post_poc_bundle = {
            "classifier": best_svc,
            "calibrated_classifier": cal_svc,
            "shap_estimator": best_svc,
            "shap_background": shap_background,
            "model_version": "s5_sbert_linearsvc_v1",
            "metrics": {"macro_f1": s5_f1, "accuracy": s5_acc},
            "best_params": grid_svc.best_params_,
        }
    else:
        best_post_poc_name = "S6_sbert_xgboost"
        best_post_poc_bundle = {
            "classifier": best_xgb,
            "label_encoder": le,
            "shap_estimator": best_xgb,
            "shap_background": shap_background,
            "model_version": "s6_sbert_xgboost_v1",
            "metrics": {"macro_f1": s6_f1, "accuracy": s6_acc},
            "best_params": best_xgb_params,
        }
    joblib.dump(best_post_poc_bundle, improved_path)
    results["classification"]["selected_serving_model"] = {
        "scenario": best_post_poc_name,
        "model_version": best_post_poc_bundle["model_version"],
        "artifact": str(improved_path.relative_to(settings.project_root)),
        "metrics": best_post_poc_bundle["metrics"],
    }

    # ------------------------------------------------------------------
    # S7: Post-PoC Improvement 2 - Merging Overlapping Categories
    # ------------------------------------------------------------------
    # S7a: Domain merge explicitly named in SDD (FINANCE + ACCOUNTANT)
    # S7b: Extended merge of empirically overlapping pairs (FINANCE+ACCOUNTANT+BANKING,
    #      SALES+BUSINESS-DEVELOPMENT, DESIGNER+DIGITAL-MEDIA, ARTS+PUBLIC-RELATIONS)
    merge_configs = {
        "S7a_merge_finance_accountant": {
            "FINANCE": "FINANCE_ACCOUNTING",
            "ACCOUNTANT": "FINANCE_ACCOUNTING",
        },
        "S7b_merge_overlapping_clusters": {
            "FINANCE": "FINANCE_BANKING_ACCOUNTING",
            "ACCOUNTANT": "FINANCE_BANKING_ACCOUNTING",
            "BANKING": "FINANCE_BANKING_ACCOUNTING",
            "SALES": "SALES_BIZDEV",
            "BUSINESS-DEVELOPMENT": "SALES_BIZDEV",
            "DESIGNER": "CREATIVE_DIGITAL_MEDIA",
            "DIGITAL-MEDIA": "CREATIVE_DIGITAL_MEDIA",
            "ARTS": "CREATIVE_DIGITAL_MEDIA",
        },
    }

    for s7_name, merge_map in merge_configs.items():
        logger.info("Running %s with merge map %s...", s7_name, merge_map)
        y_tr_m = np.array([merge_map.get(lbl, lbl) for lbl in y_tr])
        y_te_m = np.array([merge_map.get(lbl, lbl) for lbl in y_te])

        with mlflow.start_run(run_name=s7_name):
            if best_post_poc_name == "S5_sbert_linearsvc":
                clf_m = LinearSVC(max_iter=5000, random_state=42, **grid_svc.best_params_)
                clf_m.fit(Etr, y_tr_m)
                pred_m = clf_m.predict(Ete)
                le_m = None
            else:
                le_m = LabelEncoder()
                y_tr_me = le_m.fit_transform(y_tr_m)
                clf_m = XGBClassifier(
                    objective="multi:softprob",
                    num_class=len(le_m.classes_),
                    eval_metric="mlogloss",
                    tree_method="hist",
                    n_jobs=8,
                    random_state=42,
                    **best_xgb_params,
                )
                clf_m.fit(Etr, y_tr_me)
                pred_m = le_m.inverse_transform(clf_m.predict(Ete))

            s7_f1 = round(float(f1_score(y_te_m, pred_m, average="macro")), 4)
            s7_acc = round(float(accuracy_score(y_te_m, pred_m)), 4)
            num_cls = int(len(set(y_tr_m)))

            mlflow.log_params({
                "scenario": s7_name,
                "base_model": best_post_poc_name,
                "num_categories_after_merge": num_cls,
                "merge_map": json.dumps(merge_map),
            })
            mlflow.log_metrics({"macro_f1": s7_f1, "accuracy": s7_acc})

            if s7_name == "S7b_merge_overlapping_clusters":
                s7_path = settings.models_dir / "sbert_s7_merged.joblib"
                joblib.dump(
                    {
                        "classifier": clf_m,
                        "label_encoder": le_m,
                        "merge_map": merge_map,
                        "model_version": "s7_sbert_merged_v1",
                        "metrics": {"macro_f1": s7_f1, "accuracy": s7_acc},
                    },
                    s7_path,
                )
                cm_s7_path = settings.models_dir / "confusion_sbert_s7.png"
                save_confusion_matrix(
                    y_te_m,
                    pred_m,
                    f"Confusion Matrix {s7_name} ({num_cls} kategori)",
                    cm_s7_path,
                )
                mlflow.log_artifact(str(cm_s7_path))
                mlflow.log_artifact(str(s7_path))

            results["classification"][s7_name] = {
                "base_model": best_post_poc_name,
                "num_categories": num_cls,
                "merge_map": merge_map,
                "macro_f1": s7_f1,
                "accuracy": s7_acc,
            }
            logger.info("%s complete: classes=%d, macro_f1=%.4f, accuracy=%.4f", s7_name, num_cls, s7_f1, s7_acc)

    # Save consolidated evaluation results
    eval_path = settings.models_dir / "evaluation_results.json"
    existing: dict[str, Any] = {}
    if eval_path.exists():
        try:
            existing = json.loads(eval_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(results)
    eval_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    logger.info("Saved evaluation results to %s", eval_path)
    return existing


if __name__ == "__main__":
    run_training_pipeline()
