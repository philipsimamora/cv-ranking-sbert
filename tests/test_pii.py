"""AC-2: Automated PII leakage and CV validation tests (runs in CI)."""

from __future__ import annotations

import pytest

from src.data.anonymizer import anonymize_text, detect_pii_leakage
from src.data.extractor import ExtractionValidationError, extract_cv_text


SAMPLE_CV_WITH_PII = """Michael Johnson
1234 Oak Avenue, Apt 5B, Austin, TX 78701
Phone: +1 (512) 555-0194 | Email: michael.johnson92@gmail.com
LinkedIn: https://www.linkedin.com/in/michael-johnson-dev | GitHub: github.com/mjohnson
Date of Birth: 14/05/1992 | Age: 33 years old | Gender: Male | Religion: Christian | Marital Status: Married

PROFESSIONAL SUMMARY
Mr. Michael Johnson is a dedicated software engineer. He has over 8 years of experience
building backend APIs, Python services, SQL databases, and JavaScript web applications.
In his previous role he mentored junior engineers and improved API latency across distributed
cloud systems. Contact him at m.johnson@workmail.org or +62 812-3456-7890 for references.
"""


def test_anonymizer_removes_all_required_pii():
    cleaned = anonymize_text(SAMPLE_CV_WITH_PII, use_ner=True)
    leaks = detect_pii_leakage(cleaned)

    assert leaks["emails"] == [], f"Email leaked: {leaks['emails']}"
    assert leaks["phones"] == [], f"Phone leaked: {leaks['phones']}"
    assert leaks["urls"] == [], f"URL leaked: {leaks['urls']}"
    assert leaks["pronouns"] == [], f"Pronoun leaked: {leaks['pronouns']}"
    assert leaks["honorifics"] == [], f"Honorific leaked: {leaks['honorifics']}"
    assert leaks["religions"] == [], f"Religion leaked: {leaks['religions']}"
    assert leaks["marital_status"] == [], f"Marital status leaked: {leaks['marital_status']}"
    assert leaks["dob"] == [], f"DOB leaked: {leaks['dob']}"

    lower = cleaned.lower()
    assert "michael" not in lower
    assert "johnson" not in lower
    assert "oak avenue" not in lower
    assert "78701" not in lower
    assert "33 years old" not in lower
    # Technical skills must be preserved for accurate semantic ranking
    assert "python" in lower
    assert "sql" in lower
    assert "javascript" in lower


def test_anonymizer_handles_explicit_candidate_header_pairs():
    a = "Candidate name: Michael Johnson. He is a dedicated professional. Experienced in Python, SQL, and API design."
    b = "Candidate name: Emily Johnson. She is a dedicated professional. Experienced in Python, SQL, and API design."
    anon_a = anonymize_text(a, use_ner=True)
    anon_b = anonymize_text(b, use_ner=True)
    assert anon_a == anon_b
    assert "michael" not in anon_a.lower()
    assert "emily" not in anon_b.lower()


def test_extractor_rejects_short_cv_and_bad_extension():
    short_bytes = b"Short resume with fewer than fifty words about python and sql."
    with pytest.raises(ExtractionValidationError):
        extract_cv_text(short_bytes, "short.txt")

    valid_words = " ".join(["python", "sql", "api", "experience", "project"] * 12).encode("utf-8")
    text, count = extract_cv_text(valid_words, "valid.txt")
    assert count >= 50
    assert "python" in text

    with pytest.raises(ExtractionValidationError):
        extract_cv_text(valid_words, "malware.exe")
