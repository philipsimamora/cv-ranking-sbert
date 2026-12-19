"""Prepare a clean, self-contained directory ready to push to Hugging Face Spaces (Docker SDK).

Usage:
    python deploy/huggingface/prepare_hf_bundle.py

Output:
    .hf_space_build/   (gitignored in GitHub repo; push this folder to your Hugging Face Space)
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / ".hf_space_build"

MODEL_FILES = [
    "sbert_improved.joblib",
    "tfidf_baseline.joblib",
    "evaluation_results.json",
    "pdf_full_evaluation.json",
    "reference_scores.json",
]


def build_bundle() -> Path:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(ROOT / "deploy" / "huggingface" / "Dockerfile", OUT_DIR / "Dockerfile")
    shutil.copy2(ROOT / "deploy" / "huggingface" / "README.md", OUT_DIR / "README.md")
    shutil.copy2(ROOT / "requirements-api.txt", OUT_DIR / "requirements-api.txt")

    shutil.copytree(
        ROOT / "src",
        OUT_DIR / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "ui"),
    )

    (OUT_DIR / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "data" / "jobs_synthetic.json", OUT_DIR / "data" / "jobs_synthetic.json")

    (OUT_DIR / "models").mkdir(parents=True, exist_ok=True)
    missing_models: list[str] = []
    for fname in MODEL_FILES:
        src_file = ROOT / "models" / fname
        if src_file.exists():
            shutil.copy2(src_file, OUT_DIR / "models" / fname)
        else:
            missing_models.append(fname)

    print(f"Hugging Face Spaces bundle created at: {OUT_DIR}")
    if missing_models:
        print(f"WARNING — missing model files (run `python -m src.modeling.train` first): {missing_models}")
    else:
        print("All required model artifacts (sbert_improved.joblib, tfidf_baseline.joblib, JSONs) included.")
    return OUT_DIR


if __name__ == "__main__":
    build_bundle()
