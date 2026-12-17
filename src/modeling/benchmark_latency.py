"""Layer 2: CPU Latency & Cost Benchmark on 100 test CVs (SDD Section 4.2 #7 & H3)."""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import settings
from src.modeling.embedder import embed_chunked, embed_single, get_sbert_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_latency_benchmark(n_samples: int = 100) -> dict[str, Any]:
    test_df = pd.read_csv(settings.processed_dir / "test_split.csv")
    sample = test_df["text_clean"].tolist()[:n_samples]

    tfidf_bundle = joblib.load(settings.models_dir / "tfidf_baseline.joblib")
    vectorizer = tfidf_bundle["vectorizer"]
    clf_tfidf = tfidf_bundle["classifier"]

    improved_path = settings.models_dir / "sbert_improved.joblib"
    poc_path = settings.models_dir / "sbert_logreg.joblib"
    sbert_bundle = joblib.load(improved_path if improved_path.exists() else poc_path)
    clf_sbert = sbert_bundle["classifier"]
    sbert_model = get_sbert_model()

    # Warm-up (avoid counting initial model JIT/cache overhead)
    _ = embed_single(sample[0], model=sbert_model)
    _ = clf_tfidf.predict(vectorizer.transform([sample[0]]))

    # 1. Batch latency matching PoC script (100 CVs)
    t0 = time.perf_counter()
    _ = clf_tfidf.predict(vectorizer.transform(sample))
    lat_tfidf_batch = (time.perf_counter() - t0) / len(sample)

    t0 = time.perf_counter()
    embs_batch = embed_chunked(sample, show_progress_bar=False, model=sbert_model)
    _ = clf_sbert.predict(embs_batch)
    lat_sbert_batch = (time.perf_counter() - t0) / len(sample)

    # 2. Single-CV online inference latency distribution (P50, P95, mean) across 100 CVs
    single_latencies_sbert: list[float] = []
    for text in sample:
        ts = time.perf_counter()
        v = embed_single(text, model=sbert_model).reshape(1, -1)
        _ = clf_sbert.predict(v)
        single_latencies_sbert.append(time.perf_counter() - ts)

    arr = np.asarray(single_latencies_sbert, dtype=np.float64)
    mean_single = float(arr.mean())
    p50_single = float(np.percentile(arr, 50))
    p95_single = float(np.percentile(arr, 95))

    rate = settings.hourly_cost_idr
    cost_tfidf = round(lat_tfidf_batch * 1000 / 3600 * rate, 2)
    cost_sbert_batch = round(lat_sbert_batch * 1000 / 3600 * rate, 2)
    cost_sbert_single = round(mean_single * 1000 / 3600 * rate, 2)

    bench = {
        "n_samples": len(sample),
        "host_cpu_count": os.cpu_count(),
        "host_platform": platform.platform(),
        "host_processor": platform.processor(),
        "hourly_cost_idr": rate,
        "batch_latency_sec_per_cv": {
            "tfidf": round(lat_tfidf_batch, 5),
            "sbert": round(lat_sbert_batch, 5),
        },
        "online_single_cv_sbert_sec": {
            "mean": round(mean_single, 5),
            "p50": round(p50_single, 5),
            "p95": round(p95_single, 5),
            "max": round(float(arr.max()), 5),
        },
        "estimated_cost_idr_per_1000_cv": {
            "tfidf_batch": cost_tfidf,
            "sbert_batch": cost_sbert_batch,
            "sbert_online_single": cost_sbert_single,
        },
        "h3_target_le_1s_passed": bool(mean_single <= 1.0 and lat_sbert_batch <= 1.0),
    }

    eval_path = settings.models_dir / "evaluation_results.json"
    existing = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    existing["latency_benchmark"] = bench
    eval_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    logger.info("Latency benchmark complete: %s", json.dumps(bench, indent=2))
    return bench


if __name__ == "__main__":
    run_latency_benchmark()
