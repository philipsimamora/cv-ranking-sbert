"""Layer 2: Semantic embedding with SBERT all-MiniLM-L6-v2 (384-d, chunked, L2-normalized)."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Sequence

import numpy as np

from src.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_sbert_model(model_name: str | None = None):
    """Load Sentence-BERT model once on CPU and cache in memory."""
    from sentence_transformers import SentenceTransformer

    target = model_name or settings.sbert_model_name
    logger.info("Loading SentenceTransformer model '%s' on CPU...", target)
    return SentenceTransformer(target, device="cpu")


def embed_chunked(
    texts: Sequence[str],
    words: int | None = None,
    max_chunks: int | None = None,
    batch_size: int = 64,
    show_progress_bar: bool = False,
    model=None,
) -> np.ndarray:
    """Split each text into up to 8 chunks of 200 words, encode, mean-pool, and L2-normalize.

    Exact match to SDD Section 4.2 #1 and script_python_poc_sebelumnya.py lines 29-39.
    """
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    chunk_size = words or settings.chunk_words
    chunk_limit = max_chunks or settings.max_chunks
    encoder = model if model is not None else get_sbert_model()

    chunks: list[str] = []
    owner: list[int] = []
    for i, text in enumerate(texts):
        tokens = (text or "").split()
        if not tokens:
            chunks.append("")
            owner.append(i)
            continue
        upper = max(1, min(len(tokens), chunk_size * chunk_limit))
        for j in range(0, upper, chunk_size):
            chunks.append(" ".join(tokens[j : j + chunk_size]))
            owner.append(i)

    chunk_embs = encoder.encode(
        chunks,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
    )
    chunk_embs = np.asarray(chunk_embs, dtype=np.float32)
    owner_arr = np.asarray(owner, dtype=np.int32)

    vectors = np.zeros((len(texts), chunk_embs.shape[1]), dtype=np.float32)
    for i in range(len(texts)):
        vectors[i] = chunk_embs[owner_arr == i].mean(axis=0)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def embed_single(text: str, model=None) -> np.ndarray:
    """Embed a single text into a 1D 384-d L2-normalized numpy vector."""
    return embed_chunked([text], show_progress_bar=False, model=model)[0]
