"""Layer 1: Text extraction and validation for PDF/DOCX CVs and job descriptions.

Uploaded file bytes are processed strictly in memory and discarded after
extraction & anonymization so no raw CV storage zone exists.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pdfplumber
from docx import Document

from src.config import settings

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class ExtractionValidationError(ValueError):
    """Raised when an uploaded CV or job description fails validation."""


def normalize_text(text: str) -> str:
    """Normalize whitespace and strip non-printable control characters."""
    if not text:
        return ""
    # Replace control chars (except common whitespace) with space
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", text)
    # Normalize unicode bullets/dashes lightly and collapse whitespace
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    # Collapse all whitespace to single space for downstream NLP consistency
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def validate_word_count(text: str, min_words: int | None = None) -> int:
    """Ensure text meets the minimum word count threshold (>= 50 words for CVs)."""
    threshold = settings.min_word_count if min_words is None else min_words
    words = text.split()
    if len(words) < threshold:
        raise ExtractionValidationError(
            f"Dokumen ditolak: jumlah kata ({len(words)}) kurang dari batas minimal {threshold} kata."
        )
    return len(words)


def _extract_pdf_bytes(file_bytes: bytes) -> str:
    """Extract text only from PDF bytes (images/photos are ignored).

    Uses PyMuPDF (fitz) for fast C-backed text extraction (~20x faster than
    pdfplumber), with automatic fallback to pdfplumber if unavailable.
    """
    try:
        import fitz

        parts: list[str] = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                page_text = page.get_text("text") or ""
                if page_text.strip():
                    parts.append(page_text)
        return "\n".join(parts)
    except Exception:
        parts = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    parts.append(page_text)
        return "\n".join(parts)


def _extract_docx_bytes(file_bytes: bytes) -> str:
    """Extract text only from DOCX bytes (embedded images/photos are ignored)."""
    doc = Document(io.BytesIO(file_bytes))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_vals = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if row_vals:
                parts.append(" ".join(row_vals))
    return "\n".join(parts)


def extract_cv_text(
    file_bytes: bytes,
    filename: str,
    min_words: int | None = None,
    max_bytes: int | None = None,
) -> tuple[str, int]:
    """Extract, normalize, and validate text from an uploaded CV in memory.

    Returns:
        Tuple of (normalized_text, word_count).
    """
    limit = settings.max_upload_bytes if max_bytes is None else max_bytes
    if not file_bytes:
        raise ExtractionValidationError("Berkas CV kosong.")
    if len(file_bytes) > limit:
        raise ExtractionValidationError(
            f"Ukuran berkas ({len(file_bytes)} byte) melebihi batas {limit // (1024 * 1024)} MB."
        )

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ExtractionValidationError(
            f"Format berkas '{ext}' tidak didukung. Gunakan .pdf, .docx, atau .txt."
        )

    try:
        if ext == ".pdf":
            raw_text = _extract_pdf_bytes(file_bytes)
        elif ext == ".docx":
            raw_text = _extract_docx_bytes(file_bytes)
        else:
            raw_text = file_bytes.decode("utf-8", errors="ignore")
    except ExtractionValidationError:
        raise
    except Exception as exc:
        raise ExtractionValidationError(f"Gagal mengekstrak teks dari {filename}: {exc}") from exc

    # Preserve first-line info lightly before full normalization by passing raw_text
    # Wait: anonymizer can use newline or header patterns; normalize after keeping structure optional
    normalized = normalize_text(raw_text)
    word_count = validate_word_count(normalized, min_words=min_words)
    return normalized, word_count


def extract_cv_raw_lines(file_bytes: bytes, filename: str, max_bytes: int | None = None) -> str:
    """Extract text preserving newlines for first-line name heuristics, still validated."""
    limit = settings.max_upload_bytes if max_bytes is None else max_bytes
    if not file_bytes:
        raise ExtractionValidationError("Berkas CV kosong.")
    if len(file_bytes) > limit:
        raise ExtractionValidationError(
            f"Ukuran berkas ({len(file_bytes)} byte) melebihi batas {limit // (1024 * 1024)} MB."
        )

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ExtractionValidationError(
            f"Format berkas '{ext}' tidak didukung. Gunakan .pdf, .docx, atau .txt."
        )

    try:
        if ext == ".pdf":
            raw_text = _extract_pdf_bytes(file_bytes)
        elif ext == ".docx":
            raw_text = _extract_docx_bytes(file_bytes)
        else:
            raw_text = file_bytes.decode("utf-8", errors="ignore")
    except Exception as exc:
        raise ExtractionValidationError(f"Gagal mengekstrak teks dari {filename}: {exc}") from exc

    # Validate word count on normalized copy
    normalized = normalize_text(raw_text)
    validate_word_count(normalized)
    return raw_text


def validate_job_description(title: str, description: str, mandatory_skills: list[str]) -> tuple[str, str, list[str]]:
    """Apply the same text normalization and validation rules to job descriptions."""
    clean_title = normalize_text(title)
    clean_desc = normalize_text(description)
    if not clean_title or len(clean_title) < 2:
        raise ExtractionValidationError("Judul lowongan tidak boleh kosong.")
    if not clean_desc or len(clean_desc.split()) < 5:
        raise ExtractionValidationError("Deskripsi lowongan minimal terdiri dari 5 kata.")
    clean_skills = [normalize_text(s).lower() for s in mandatory_skills if normalize_text(s)]
    # Deduplicate preserving order
    seen: set[str] = set()
    unique_skills: list[str] = []
    for sk in clean_skills:
        if sk not in seen:
            seen.add(sk)
            unique_skills.append(sk)
    if not unique_skills:
        raise ExtractionValidationError("Minimal satu keterampilan wajib harus ditentukan.")
    return clean_title, clean_desc, unique_skills
