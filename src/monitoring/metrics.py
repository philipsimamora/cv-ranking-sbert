"""Layer 4: Prometheus metrics exporter & PSI drift calculator (SDD Section 4.4)."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Sequence

import numpy as np
from prometheus_client import Counter, Gauge, Histogram, Info, generate_latest, CONTENT_TYPE_LATEST

from src.config import settings

# ---- Prometheus Metrics matching SDD Section 4.4 #1 ----

CV_INFERENCE_LATENCY_SECONDS = Histogram(
    "cv_inference_latency_seconds",
    "End-to-end inference latency per CV in seconds (H3 target <= 1.0s)",
    buckets=(0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
)

CV_REQUESTS_TOTAL = Counter(
    "cv_requests_total",
    "Total CV ranking/inference requests by outcome status",
    ["status"],  # success, validation_error, system_error
)

CV_RANKING_SCORE = Histogram(
    "cv_ranking_score",
    "Distribution of combined CV ranking scores",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

CV_RANKING_SCORE_MEAN = Gauge(
    "cv_ranking_score_mean",
    "Rolling mean of combined CV ranking scores",
)

CV_DRIFT_PSI_GAUGE = Gauge(
    "cv_drift_psi_gauge",
    "Population Stability Index (PSI) of ranking scores vs reference distribution (warning > 0.20)",
)

CV_RECRUITER_AGREEMENT_RATIO = Gauge(
    "cv_recruiter_agreement_ratio",
    "Proportion of reviewed top-10 candidates shortlisted (working definition; retraining warning < 0.60)",
)

CV_ACTIVE_MODEL_INFO = Info(
    "cv_active_model",
    "Metadata of currently active classification/ranking model",
)

CV_CONTAINER_CPU_PERCENT = Gauge(
    "cv_container_cpu_percent",
    "Container CPU utilization percentage relative to allocated vCPU quota",
)

CV_CONTAINER_MEMORY_PERCENT = Gauge(
    "cv_container_memory_percent",
    "Container RAM utilization percentage relative to container memory limit",
)

CV_CONTAINER_MEMORY_USED_MB = Gauge(
    "cv_container_memory_used_mb",
    "Container RAM currently used in megabytes",
)

CV_CONTAINER_MEMORY_LIMIT_MB = Gauge(
    "cv_container_memory_limit_mb",
    "Container RAM limit in megabytes",
)

# Initialize status counters so Grafana/Prometheus sees all series from startup
for _st in ("success", "validation_error", "system_error"):
    CV_REQUESTS_TOTAL.labels(status=_st).inc(0)

CV_DRIFT_PSI_GAUGE.set(0.0)
CV_RANKING_SCORE_MEAN.set(0.0)
CV_RECRUITER_AGREEMENT_RATIO.set(1.0)


def compute_psi(
    reference_scores: Sequence[float],
    current_scores: Sequence[float],
    bins: int | None = None,
) -> float:
    """Compute Population Stability Index (PSI) across 10 reference quantile bins."""
    n_bins = bins or settings.psi_bins
    ref = np.asarray(reference_scores, dtype=np.float64)
    cur = np.asarray(current_scores, dtype=np.float64)
    if ref.size < 2 or cur.size < 1:
        return 0.0

    # Quantile-based bin edges on reference distribution, extended to [-inf, +inf]
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    # Handle duplicate edges safely by falling back to linear edges
    if np.unique(edges).size < 3:
        edges = np.linspace(float(ref.min()), float(ref.max()) + 1e-6, n_bins + 1)
    edges = np.unique(edges)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(ref.size, 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(cur.size, 1), eps, 1.0)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 6)


class ScoreDriftTracker:
    """Thread-safe tracker holding reference scores and rolling live ranking scores."""

    def __init__(self, window_size: int = 500) -> None:
        self._lock = threading.Lock()
        self._reference_scores: list[float] = []
        self._recent_scores: deque[float] = deque(maxlen=window_size)

    def load_reference(self, path: Path | None = None) -> None:
        ref_path = path or (settings.models_dir / "reference_scores.json")
        if ref_path.exists():
            payload = json.loads(ref_path.read_text(encoding="utf-8"))
            with self._lock:
                self._reference_scores = [float(x) for x in payload.get("scores", [])]

    def observe_scores(self, scores: Sequence[float], replace_window: bool = False) -> dict[str, float]:
        with self._lock:
            if replace_window:
                self._recent_scores.clear()
            for s in scores:
                val = float(s)
                self._recent_scores.append(val)
                CV_RANKING_SCORE.observe(val)

            mean_val = float(np.mean(self._recent_scores)) if self._recent_scores else 0.0
            CV_RANKING_SCORE_MEAN.set(round(mean_val, 6))

            psi_val = 0.0
            if self._reference_scores and len(self._recent_scores) >= 5:
                psi_val = compute_psi(self._reference_scores, list(self._recent_scores))
                CV_DRIFT_PSI_GAUGE.set(psi_val)

            return {"mean_score": round(mean_val, 6), "psi": psi_val, "window_count": len(self._recent_scores)}

    def get_reference_scores(self) -> list[float]:
        with self._lock:
            return list(self._reference_scores)


drift_tracker = ScoreDriftTracker()


class _ContainerResourceSampler:
    """Samples container CPU (%) and RAM (% & MB) from Linux cgroup v2 or process stats."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_wall = time.monotonic()
        self._last_cpu_sec = self._read_cpu_seconds()

    @staticmethod
    def _read_cpu_quota_cores() -> float:
        try:
            raw = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").strip().split()
            if len(raw) == 2 and raw[0] != "max":
                return max(0.1, int(raw[0]) / int(raw[1]))
        except Exception:
            pass
        return float(os.cpu_count() or 2)

    @staticmethod
    def _read_cpu_seconds() -> float:
        try:
            for line in Path("/sys/fs/cgroup/cpu.stat").read_text(encoding="utf-8").splitlines():
                if line.startswith("usage_usec"):
                    return int(line.split()[1]) / 1_000_000.0
        except Exception:
            pass
        return time.process_time()

    @staticmethod
    def _read_memory_mb() -> tuple[float, float]:
        # Prefer Linux cgroup v2 stats inside Docker container
        try:
            cur_bytes = int(Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip())
            max_raw = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
            if max_raw != "max":
                limit_bytes = int(max_raw)
            else:
                limit_bytes = 4 * 1024 * 1024 * 1024
            return cur_bytes / (1024 * 1024), max(1.0, limit_bytes / (1024 * 1024))
        except Exception:
            pass
        # Fallback: /proc/self/status VmRSS or 4GB default
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    return rss_kb / 1024.0, 4096.0
        except Exception:
            pass
        return 0.0, 4096.0

    def sample(self) -> None:
        with self._lock:
            now_wall = time.monotonic()
            now_cpu = self._read_cpu_seconds()
            dt = max(now_wall - self._last_wall, 1e-3)
            dcpu = max(0.0, now_cpu - self._last_cpu_sec)
            quota = self._read_cpu_quota_cores()
            cpu_pct = min(100.0, (dcpu / (dt * quota)) * 100.0)

            self._last_wall = now_wall
            self._last_cpu_sec = now_cpu

            used_mb, limit_mb = self._read_memory_mb()
            mem_pct = min(100.0, (used_mb / limit_mb) * 100.0) if limit_mb > 0 else 0.0

            CV_CONTAINER_CPU_PERCENT.set(round(cpu_pct, 2))
            CV_CONTAINER_MEMORY_PERCENT.set(round(mem_pct, 2))
            CV_CONTAINER_MEMORY_USED_MB.set(round(used_mb, 2))
            CV_CONTAINER_MEMORY_LIMIT_MB.set(round(limit_mb, 2))


resource_sampler = _ContainerResourceSampler()


def render_prometheus_metrics() -> tuple[bytes, str]:
    resource_sampler.sample()
    return generate_latest(), CONTENT_TYPE_LATEST
