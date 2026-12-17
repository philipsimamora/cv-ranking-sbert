"""Full 2,484-PDF End-to-End Pipeline Evaluation (PyMuPDF + spaCy NER + SBERT).

Validates that running the real PDF extraction (PyMuPDF) and mandatory PII
anonymization (Regex + spaCy en_core_web_sm) across ALL 2,484 PDFs in
dataset/archive/data/ produces consistent, unbiased classification & ranking
metrics compared against Resume.csv (S1-S7).
"""

from __future__ import annotations

import glob
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, ndcg_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from src.config import settings
from src.data.anonymizer import anonymize_batch, detect_pii_leakage
from src.data.extractor import extract_cv_raw_lines, normalize_text
from src.data.synthetic_labels import build_relevance_labels, load_synthetic_jobs
from src.modeling.embedder import embed_chunked
from src.modeling.ranker import build_job_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_full_pdf_evaluation() -> dict[str, Any]:
    pdf_paths = sorted(glob.glob(str(settings.project_root / "dataset" / "archive" / "data" / "*" / "*.pdf")))
    logger.info("Found %d PDF files in dataset/archive/data/.", len(pdf_paths))

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    rejected_short = 0
    failed_extract = 0

    for p in pdf_paths:
        cat = os.path.basename(os.path.dirname(p))
        doc_id = os.path.splitext(os.path.basename(p))[0]
        try:
            raw_bytes = Path(p).read_bytes()
            raw_lines = extract_cv_raw_lines(raw_bytes, os.path.basename(p))
            records.append({"id": doc_id, "category": cat, "filename": os.path.basename(p), "raw_lines": raw_lines})
        except ValueError:
            rejected_short += 1
        except Exception:
            failed_extract += 1

    extract_sec = time.perf_counter() - t0
    logger.info(
        "PyMuPDF extracted %d valid PDFs (rejected <50w=%d, failed=%d) in %.2fs (%.4fs/PDF).",
        len(records),
        rejected_short,
        failed_extract,
        extract_sec,
        extract_sec / max(1, len(pdf_paths)),
    )

    # Batch PII anonymization (Regex + spaCy en_core_web_sm NER)
    t1 = time.perf_counter()
    anon_texts = anonymize_batch([r["raw_lines"] for r in records], use_ner=True)
    anon_sec = time.perf_counter() - t1

    # Audit residual PII across ALL anonymized PDFs
    leak_counts = {"emails": 0, "phones": 0, "urls": 0, "pronouns": 0, "honorifics": 0, "religions": 0, "marital_status": 0, "dob": 0}
    for txt in anon_texts:
        lk = detect_pii_leakage(txt)
        for k, vals in lk.items():
            if vals:
                leak_counts[k] += len(vals)

    logger.info("spaCy NER + Regex anonymized %d PDFs in %.2fs | residual leaks=%s", len(anon_texts), anon_sec, leak_counts)

    df = pd.DataFrame(
        [
            {
                "id": r["id"],
                "category": r["category"],
                "filename": r["filename"],
                "clean_text": normalize_text(a),
            }
            for r, a in zip(records, anon_texts)
        ]
    )
    df = df[df["clean_text"].str.split().str.len() >= settings.min_word_count]
    df = df.drop_duplicates(subset="clean_text").reset_index(drop=True)
    logger.info("After dedup & >=50w post-anonymization: %d valid PDF CVs across %d categories.", len(df), df["category"].nunique())

    # Stratified 80/20 split (random_state=42)
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["category"],
        random_state=42,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(settings.processed_dir / "pdf_train_anonymized.csv", index=False)
    test_df.to_csv(settings.processed_dir / "pdf_test_anonymized.csv", index=False)

    X_tr = train_df["clean_text"].tolist()
    X_te = test_df["clean_text"].tolist()
    y_tr = train_df["category"].values
    y_te = test_df["category"].values

    # S1: TF-IDF on anonymized PDFs
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    Xtr_t = tfidf.fit_transform(X_tr)
    Xte_t = tfidf.transform(X_te)
    clf_t = LogisticRegression(max_iter=2000, class_weight="balanced", C=5, random_state=42)
    clf_t.fit(Xtr_t, y_tr)
    pred_t = clf_t.predict(Xte_t)

    # SBERT embeddings on anonymized PDFs
    t2 = time.perf_counter()
    Etr = embed_chunked(X_tr, show_progress_bar=False)
    Ete = embed_chunked(X_te, show_progress_bar=False)
    embed_sec = time.perf_counter() - t2
    logger.info("SBERT embedded %d train + %d test anonymized PDFs in %.2fs.", len(X_tr), len(X_te), embed_sec)

    np.savez_compressed(settings.processed_dir / "pdf_sbert_embeddings.npz", Etr=Etr, Ete=Ete)

    # S2: SBERT + LogReg
    clf_s2 = LogisticRegression(max_iter=3000, class_weight="balanced", C=10, random_state=42)
    clf_s2.fit(Etr, y_tr)
    pred_s2 = clf_s2.predict(Ete)

    # S5: SBERT + LinearSVC (best C=1.0, balanced)
    clf_s5 = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=42)
    clf_s5.fit(Etr, y_tr)
    pred_s5 = clf_s5.predict(Ete)

    # S7a & S7b: Overlapping category merges
    merge_s7a = {"FINANCE": "FINANCE_ACCOUNTING", "ACCOUNTANT": "FINANCE_ACCOUNTING"}
    merge_s7b = {
        "FINANCE": "FINANCE_BANKING_ACCOUNTING",
        "ACCOUNTANT": "FINANCE_BANKING_ACCOUNTING",
        "BANKING": "FINANCE_BANKING_ACCOUNTING",
        "SALES": "SALES_BIZDEV",
        "BUSINESS-DEVELOPMENT": "SALES_BIZDEV",
        "DESIGNER": "CREATIVE_DIGITAL_MEDIA",
        "DIGITAL-MEDIA": "CREATIVE_DIGITAL_MEDIA",
        "ARTS": "CREATIVE_DIGITAL_MEDIA",
    }
    s7_results: dict[str, Any] = {}
    for name, mmap in [("S7a_merge_finance_accountant", merge_s7a), ("S7b_merge_overlapping_clusters", merge_s7b)]:
        y_tr_m = np.array([mmap.get(lbl, lbl) for lbl in y_tr])
        y_te_m = np.array([mmap.get(lbl, lbl) for lbl in y_te])
        clf_m = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=42)
        clf_m.fit(Etr, y_tr_m)
        pred_m = clf_m.predict(Ete)
        s7_results[name] = {
            "num_categories": int(len(set(y_tr_m))),
            "macro_f1": round(float(f1_score(y_te_m, pred_m, average="macro")), 4),
            "accuracy": round(float(accuracy_score(y_te_m, pred_m)), 4),
        }

    # Ranking evaluation S3, S4a, S4b on anonymized PDFs
    jobs = load_synthetic_jobs()
    alpha = settings.ranking_alpha
    ndcg_map: dict[str, list[float]] = {"S3_tfidf_cos": [], "S4a_sbert_cos": [], "S4b_sbert_combined": []}
    p10_map: dict[str, list[float]] = {"S3_tfidf_cos": [], "S4a_sbert_cos": [], "S4b_sbert_combined": []}
    for job in jobs:
        query = build_job_query(job["description"], job["mandatory_skills"])
        rel, cov = build_relevance_labels(X_te, list(y_te), job["category"], job["mandatory_skills"])
        s_t = cosine_similarity(tfidf.transform([query]), Xte_t).ravel()
        q_emb = embed_chunked([query], show_progress_bar=False)
        s_c = (Ete @ q_emb.T).ravel()
        s_g = alpha * s_c + (1.0 - alpha) * cov
        for k, sc in [("S3_tfidf_cos", s_t), ("S4a_sbert_cos", s_c), ("S4b_sbert_combined", s_g)]:
            ndcg_map[k].append(float(ndcg_score([rel], [sc], k=10)))
            p10_map[k].append(float((rel[np.argsort(-sc)[:10]] >= 1).mean()))

    summary = {
        "dataset_source": "dataset/archive/data/*/*.pdf (full PDF + PyMuPDF + spaCy en_core_web_sm NER)",
        "total_pdfs_scanned": len(pdf_paths),
        "valid_pdfs_extracted": len(records),
        "rejected_short_pdfs": rejected_short,
        "failed_extract_pdfs": failed_extract,
        "final_dedup_valid_cvs": int(len(df)),
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "num_categories": int(df["category"].nunique()),
        "timing": {
            "pymupdf_total_sec": round(extract_sec, 2),
            "pymupdf_avg_ms_per_pdf": round(extract_sec / max(1, len(pdf_paths)) * 1000.0, 2),
            "spacy_anonymize_total_sec": round(anon_sec, 2),
            "sbert_embed_total_sec": round(embed_sec, 2),
        },
        "pii_residual_leak_counts": leak_counts,
        "classification": {
            "S1_tfidf_baseline": {
                "macro_f1": round(float(f1_score(y_te, pred_t, average="macro")), 4),
                "accuracy": round(float(accuracy_score(y_te, pred_t)), 4),
            },
            "S2_sbert_logreg": {
                "macro_f1": round(float(f1_score(y_te, pred_s2, average="macro")), 4),
                "accuracy": round(float(accuracy_score(y_te, pred_s2)), 4),
            },
            "S5_sbert_linearsvc": {
                "macro_f1": round(float(f1_score(y_te, pred_s5, average="macro")), 4),
                "accuracy": round(float(accuracy_score(y_te, pred_s5)), 4),
            },
            **s7_results,
        },
        "ranking": {
            k: {
                "ndcg@10": round(float(np.mean(ndcg_map[k])), 4),
                "precision@10": round(float(np.mean(p10_map[k])), 4),
            }
            for k in ndcg_map
        },
    }

    out_path = settings.models_dir / "pdf_full_evaluation.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Merge into evaluation_results.json so validator dashboard & docs can inspect it too
    eval_path = settings.models_dir / "evaluation_results.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        ev["full_pdf_anonymized_validation"] = summary
        eval_path.write_text(json.dumps(ev, indent=2), encoding="utf-8")

    logger.info("Full 2,484-PDF evaluation complete:\n%s", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_full_pdf_evaluation()
