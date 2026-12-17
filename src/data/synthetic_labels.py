"""Layer 1: Synthetic jobs loader & relevance labeling (0/1/2) for ranking evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from src.config import settings


def load_synthetic_jobs(path: Path | None = None) -> list[dict[str, Any]]:
    """Load the 5 synthetic job specifications (6 mandatory skills each)."""
    target = path or settings.jobs_synthetic_path
    with open(target, "r", encoding="utf-8") as fh:
        return json.load(fh)


def match_skills(text: str, mandatory_skills: list[str]) -> tuple[float, list[str], list[str]]:
    """Case-insensitive word-boundary matching for mandatory skills.

    Returns:
        (coverage_ratio, matched_skills, missing_skills)
    """
    if not mandatory_skills:
        return 0.0, [], []
    lower_text = text.lower()
    matched: list[str] = []
    missing: list[str] = []
    for skill in mandatory_skills:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, lower_text):
            matched.append(skill)
        else:
            missing.append(skill)
    coverage = len(matched) / len(mandatory_skills)
    return coverage, matched, missing


def build_relevance_labels(
    texts: list[str],
    categories: list[str],
    target_category: str,
    mandatory_skills: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic relevance labels per SDD 4.2 #6 & PoC script.

    Relevance:
      - 2 if category == target_category and skill coverage >= 0.50
      - 1 if category == target_category and skill coverage < 0.50
      - 0 otherwise

    Note: Because mandatory_skills are also used in the combined ranking score
    (S4b), NDCG@10 for S4b measures alignment with this labeling rule and must
    be reported with that caveat (SDD Section 4.2 #6 & Section 9 #2).
    """
    coverages = np.array([match_skills(t, mandatory_skills)[0] for t in texts], dtype=np.float64)
    labels = np.array(
        [
            (2 if coverages[i] >= 0.5 else 1) if categories[i] == target_category else 0
            for i in range(len(texts))
        ],
        dtype=np.int32,
    )
    return labels, coverages
