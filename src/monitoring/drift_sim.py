"""Layer 4: Score Drift Simulation & Evidently HTML Reports (SDD Section 4.4 #3 & AC-5).

Simulates three conditions against the reference ranking score distribution:
1. Control (same-domain held-out batch) -> expected PSI < 0.10
2. Domain Shift (out-of-domain categories only) -> expected PSI > 0.20
3. Random / Nonsense Text -> expected PSI > 0.20

Generates Evidently HTML reports under monitoring/reports/ and pushes live PSI
observations to cv-api so the PSI spike is visible in Prometheus & Grafana.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import string
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import settings
from src.data.synthetic_labels import load_synthetic_jobs, match_skills
from src.modeling.embedder import embed_chunked, get_sbert_model
from src.modeling.ranker import build_job_query
from src.monitoring.metrics import compute_psi

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _generate_random_texts(n: int, words_per_doc: int = 80, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    vocab = [
        "".join(rng.choices(string.ascii_lowercase, k=rng.randint(4, 10)))
        for _ in range(300)
    ]
    return [" ".join(rng.choices(vocab, k=words_per_doc)) for _ in range(n)]


def _score_batch_for_jobs(
    texts: list[str],
    jobs: list[dict[str, Any]],
    sbert_model,
    alpha: float,
) -> list[float]:
    E = embed_chunked(texts, show_progress_bar=False, model=sbert_model)
    scores: list[float] = []
    for job in jobs:
        query = build_job_query(job["description"], job["mandatory_skills"])
        q_emb = embed_chunked([query], show_progress_bar=False, model=sbert_model)
        cos = (E @ q_emb.T).ravel()
        cov = np.array([match_skills(t, job["mandatory_skills"])[0] for t in texts])
        comb = alpha * cos + (1.0 - alpha) * cov
        scores.extend([float(x) for x in comb.tolist()])
    return scores


def _generate_evidently_report(
    ref_scores: list[float],
    cur_scores: list[float],
    out_html_path,
    condition_name: str,
) -> dict[str, Any]:
    """Build Evidently DataDrift HTML report across versions safely."""
    ref_df = pd.DataFrame({"ranking_score": ref_scores})
    cur_df = pd.DataFrame({"ranking_score": cur_scores})

    report_meta: dict[str, Any] = {"condition": condition_name, "html_report": str(out_html_path)}
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=cur_df)
        report.save_html(str(out_html_path))
        as_dict = report.as_dict()
        # Extract drift flag & p-value/statscore if available
        metrics_list = as_dict.get("metrics", [])
        if metrics_list:
            first_res = metrics_list[0].get("result", {})
            report_meta["dataset_drift_detected"] = first_res.get("dataset_drift")
            report_meta["share_of_drifted_columns"] = first_res.get("share_of_drifted_columns")
    except Exception as exc:
        logger.warning("Evidently 0.6.x preset failed (%s); attempting fallback API.", exc)
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report([DataDriftPreset()])
        snapshot = report.run(reference_data=ref_df, current_data=cur_df)
        snapshot.save_html(str(out_html_path))
        report_meta["dataset_drift_detected"] = None
    return report_meta


def _push_to_api(api_url: str, scores: list[float], condition: str, token: str) -> dict[str, Any] | None:
    try:
        resp = requests.post(
            f"{api_url.rstrip('/')}/admin/drift/update",
            headers={"X-API-Key": settings.api_key, "Authorization": f"Bearer {token}"},
            json={"scores": scores, "condition": condition, "replace_window": True},
            timeout=15,
        )
        if resp.status_code == 200:
            return resp.json()
        logger.warning("Failed to push drift observation (%s): %s", resp.status_code, resp.text)
    except Exception as exc:
        logger.warning("API unreachable for live PSI push (%s): %s", api_url, exc)
    return None


def _login_admin(api_url: str) -> str | None:
    try:
        resp = requests.post(
            f"{api_url.rstrip('/')}/auth/login",
            headers={"X-API-Key": settings.api_key},
            json={"username": "admin", "password": "admin123!"},
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json().get("access_token")
    except Exception:
        return None
    return None


def run_drift_simulation(
    batch_size: int = 80,
    push_live: bool = True,
    api_url: str = "http://127.0.0.1:8080",
    pause_seconds: float = 0.0,
) -> dict[str, Any]:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    ref_path = settings.models_dir / "reference_scores.json"
    ref_payload = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_scores = [float(x) for x in ref_payload["scores"]]

    test_df = pd.read_csv(settings.processed_dir / "test_split.csv")
    jobs = load_synthetic_jobs()
    sbert_model = get_sbert_model()
    alpha = settings.ranking_alpha

    # Condition 1: Control (stratified sample from same test domain across all 5 jobs)
    rng = np.random.default_rng(42)
    ctrl_idx = rng.choice(len(test_df), size=min(batch_size, len(test_df)), replace=False)
    ctrl_texts = test_df.iloc[ctrl_idx]["text_clean"].tolist()
    ctrl_scores = _score_batch_for_jobs(ctrl_texts, jobs, sbert_model, alpha)

    # Condition 2: Domain Shift (CVs strictly from out-of-domain categories scored against IT Web Dev job)
    # Using categories completely absent from the 5 target jobs: AGRICULTURE, APPAREL, FITNESS, AVIATION, ARTS
    target_cats = {j["category"] for j in jobs}
    ood_df = test_df[test_df["Category"].isin(["AGRICULTURE", "APPAREL", "FITNESS", "AVIATION", "ARTS", "CHEF"])]
    if len(ood_df) < batch_size:
        ood_df = test_df[~test_df["Category"].isin(target_cats)]
    ood_texts = ood_df["text_clean"].tolist()[:batch_size]
    # Score out-of-domain resumes against the Web Developer (IT) job to simulate severe domain shift
    it_job = [jobs[0]]
    domain_shift_scores = _score_batch_for_jobs(ood_texts, it_job, sbert_model, alpha)

    # Condition 3: Random / nonsense text scored against all 5 jobs
    rand_texts = _generate_random_texts(batch_size, words_per_doc=80, seed=123)
    random_scores = _score_batch_for_jobs(rand_texts, jobs, sbert_model, alpha)

    conditions = {
        "control_same_domain": {
            "description": "Sampel acak dari domain uji yang sama pada 5 lowongan sintetis",
            "scores": ctrl_scores,
            "html": settings.reports_dir / "drift_control.html",
        },
        "domain_shift": {
            "description": "CV kategori non-IT (out-of-domain) dipetakan ke lowongan Web Developer",
            "scores": domain_shift_scores,
            "html": settings.reports_dir / "drift_domain_shift.html",
        },
        "random_text": {
            "description": "Teks acak tanpa makna semantik (80 kata acak per dokumen)",
            "scores": random_scores,
            "html": settings.reports_dir / "drift_random_text.html",
        },
    }

    token = _login_admin(api_url) if push_live else None
    summary: dict[str, Any] = {
        "parameters": {
            "batch_size": batch_size,
            "psi_bins": settings.psi_bins,
            "psi_warning_threshold": settings.psi_warning_threshold,
            "reference_n_samples": len(ref_scores),
            "reference_mean": round(float(np.mean(ref_scores)), 6),
        },
        "conditions": {},
    }

    for cond_name, cfg in conditions.items():
        scores = cfg["scores"]
        psi_val = compute_psi(ref_scores, scores, bins=settings.psi_bins)
        ev_meta = _generate_evidently_report(ref_scores, scores, cfg["html"], cond_name)

        live_resp = None
        if token is not None:
            live_resp = _push_to_api(api_url, scores, cond_name, token)
            if pause_seconds > 0:
                time.sleep(pause_seconds)

        summary["conditions"][cond_name] = {
            "description": cfg["description"],
            "n_scores": len(scores),
            "score_mean": round(float(np.mean(scores)), 6),
            "score_std": round(float(np.std(scores)), 6),
            "psi": psi_val,
            "alert_triggered": bool(psi_val > settings.psi_warning_threshold),
            "evidently": ev_meta,
            "live_push": live_resp,
        }
        logger.info(
            "Drift condition '%s': mean=%.4f, PSI=%.4f (alert=%s)",
            cond_name,
            float(np.mean(scores)),
            psi_val,
            psi_val > settings.psi_warning_threshold,
        )

    ac5_control_ok = summary["conditions"]["control_same_domain"]["psi"] < 0.10
    ac5_shift_ok = summary["conditions"]["domain_shift"]["psi"] > 0.20
    ac5_random_ok = summary["conditions"]["random_text"]["psi"] > 0.20
    summary["ac5_passed"] = bool(ac5_control_ok and ac5_shift_ok and ac5_random_ok)

    summary_path = settings.reports_dir / "drift_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Also merge into evaluation_results.json
    eval_path = settings.models_dir / "evaluation_results.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        ev["drift_simulation"] = summary
        eval_path.write_text(json.dumps(ev, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run score drift simulation & Evidently reports")
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--api-url", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--pause", type=float, default=0.0, help="Seconds between conditions for Prometheus scraping")
    args = parser.parse_args()
    out = run_drift_simulation(
        batch_size=args.batch_size,
        push_live=not args.no_push,
        api_url=args.api_url,
        pause_seconds=args.pause,
    )
    print(json.dumps(out, indent=2))
