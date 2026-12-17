"""Layer 1: Mandatory PII Anonymization (Regex + spaCy NER).

Executed strictly before database persistence and before SBERT embedding.
Removes entities specified in SDD Section 4.1 & Paper Bab 2.2:
- Full names (spaCy PERSON NER + explicit label/first-line heuristics)
- Street addresses and postal/ZIP codes
- Phone numbers
- Email addresses
- Personal profile URLs (LinkedIn, GitHub, Facebook, Instagram, Twitter/X, websites)
- Date of birth & explicit age
- Religion
- Marital status
- Gender pronouns & honorifics (he/him/his/himself/she/her/hers/herself/mr./ms./mrs./miss)
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache

from src.data.extractor import normalize_text

logger = logging.getLogger(__name__)

# ---- Compiled Regex Patterns ----

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

URL_RE = re.compile(
    r"(?:https?://[^\s,;]+|"
    r"\bwww\.[^\s,;]+|"
    r"\b(?:linkedin\.com|github\.com|gitlab\.com|facebook\.com|instagram\.com|"
    r"twitter\.com|x\.com|behance\.net|dribbble\.com|medium\.com)/[^\s,;]+)",
    re.IGNORECASE,
)

# Matches international/US/ID phone numbers without eating 4-digit years like 2018-2022
PHONE_RE = re.compile(
    r"(?:\b(?:phone|tel|mobile|cell|hp|wa|whatsapp|fax)\s*[:\-]?\s*)?"
    r"(?<!\d)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.\-]\d{3,4}[\s.\-]\d{3,4}(?!\d)",
    re.IGNORECASE,
)

# Candidate/Applicant explicit name headers (also handles PoC format "Candidate name: Michael Johnson.")
EXPLICIT_NAME_RE = re.compile(
    r"\b(candidate\s+name|full\s+name|applicant\s+name|name)\s*[:\-]\s*"
    r"([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){0,3})",
    re.IGNORECASE,
)

# Date of birth & age
DOB_RE = re.compile(
    r"\b(?:date\s+of\s+birth|d\.?o\.?b\.?|birth\s*date|born\s+on|born|tanggal\s+lahir)\s*[:\-]?\s*"
    r"(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|"
    r"\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{2,4})",
    re.IGNORECASE,
)

AGE_RE = re.compile(
    r"(?:\b(?:age|usia|umur)\s*[:\-]?\s*\d{1,2}\b(?:\s*(?:years?\s+old|yrs?|y/o|tahun))?|"
    r"\b\d{2}\s*(?:years?\s+old|y/o)\b)",
    re.IGNORECASE,
)

# Religion (field-based + explicit religious affiliation terms)
RELIGION_FIELD_RE = re.compile(
    r"\b(?:religion|agama|faith)\s*[:\-]\s*[A-Za-z\s]{2,25}(?=[.,;\n]|$)",
    re.IGNORECASE,
)
RELIGION_TERMS_RE = re.compile(
    r"\b(?:islam|muslim|christian|christianity|catholic|protestant|hindu|hinduism|"
    r"buddhist|buddhism|jewish|judaism|sikh|sikhism|atheist|agnostic|kristen|katolik|konghucu)\b",
    re.IGNORECASE,
)

# Marital status (field-based + explicit standalone status labels)
MARITAL_FIELD_RE = re.compile(
    r"\b(?:marital\s+status|status\s+perkawinan|civil\s+status)\s*[:\-]\s*[A-Za-z\s]{3,20}(?=[.,;\n]|$)",
    re.IGNORECASE,
)
MARITAL_TERMS_RE = re.compile(
    r"\b(?:married|unmarried|divorced|widowed|single\s+parent|bachelor\s+status|menikah|belum\s+menikah)\b",
    re.IGNORECASE,
)

# Gender field & explicit pronouns / honorifics
GENDER_FIELD_RE = re.compile(
    r"\b(?:gender|sex|jenis\s+kelamin)\s*[:\-]\s*(?:male|female|man|woman|non[\-\s]?binary|laki[\-\s]?laki|perempuan)\b",
    re.IGNORECASE,
)

HONORIFIC_NAME_RE = re.compile(
    r"\b(?:[Mm][Rr][Ss]?|[Mm][Ss]|[Mm][Ii][Ss][Ss])\.?\s+[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){0,2}",
)

HONORIFIC_RE = re.compile(
    r"\b(?:mr|mrs|ms|miss|sir|madam|gentleman|lady)\.?(?=\s|$|[.,;:])",
    re.IGNORECASE,
)

GENDER_PRONOUN_RE = re.compile(
    r"\b(?:he|him|his|himself|she|her|hers|herself)\b",
    re.IGNORECASE,
)

# Street address & postal/ZIP codes
ADDRESS_FIELD_RE = re.compile(
    r"\b(?:address|home\s+address|residential\s+address|alamat)\s*[:\-]\s*[^\n;|]{5,100}",
    re.IGNORECASE,
)
STREET_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z0-9][A-Za-z0-9.\-'\s]{2,40}\s+"
    r"(?:street|st\.?|avenue|ave\.?|road|rd\.?|boulevard|blvd\.?|lane|ln\.?|drive|dr\.?|"
    r"court|ct\.?|way|parkway|pkwy\.?|jalan|jl\.?)\b(?:,?\s*[A-Za-z\s]{2,30})?",
    re.IGNORECASE,
)
ZIP_CODE_RE = re.compile(
    r"\b(?:zip|postal\s*code|kode\s*pos)\s*[:\-]?\s*\d{5}(?:-\d{4})?\b|"
    r"\b(?:[A-Z]{2})\s+\d{5}(?:-\d{4})?\b"
)

# Common section headers that should NOT be mistaken for a person's name on line 1
NON_NAME_HEADERS = {
    "summary", "professional summary", "objective", "career objective", "experience",
    "work experience", "education", "skills", "curriculum vitae", "resume",
    "profile", "highlights", "qualifications", "accomplishments", "certifications",
    "information technology", "accountant", "sales", "chef", "hr", "human resources",
    "engineering", "healthcare", "finance", "banking", "consultant", "designer",
    "teacher", "advocate", "aviation", "construction", "business development",
}


@lru_cache(maxsize=1)
def _load_spacy_ner():
    """Load spaCy English small model with only NER enabled for speed."""
    try:
        import spacy

        nlp = spacy.load(
            "en_core_web_sm",
            disable=["tagger", "parser", "lemmatizer", "attribute_ruler"],
        )
        return nlp
    except Exception as exc:
        logger.warning("spaCy en_core_web_sm unavailable (%s); using regex/heuristic NER fallback.", exc)
        return None


def _redact_first_line_name(text: str) -> str:
    """Heuristic: if the first line looks like a standalone person's name (2-4 capitalized words), redact it."""
    lines = text.splitlines()
    if not lines:
        return text
    first = lines[0].strip()
    if not first or len(first) > 60:
        return text
    if first.lower() in NON_NAME_HEADERS:
        return text
    # 2 to 4 title-cased/uppercase alphabetic words without digits or common job keywords
    tokens = first.split()
    if 2 <= len(tokens) <= 4 and all(re.fullmatch(r"[A-Za-z][A-Za-z'\-.]*", tok) for tok in tokens):
        lower_first = first.lower()
        job_words = {
            "manager", "engineer", "developer", "analyst", "specialist", "officer",
            "director", "coordinator", "consultant", "accountant", "executive",
            "assistant", "representative", "technician", "supervisor", "architect",
            "administrator", "designer", "intern", "chef", "teacher", "nurse",
            "resume", "curriculum", "vitae", "summary", "profile", "senior", "junior",
        }
        if not any(w in job_words for w in lower_first.split()):
            lines[0] = "[NAME]"
            return "\n".join(lines)
    return text


def _redact_spacy_persons(text: str) -> str:
    """Use spaCy NER to redact PERSON entities."""
    nlp = _load_spacy_ner()
    if nlp is None:
        return text
    # Process in chunks <= 50k chars safely
    doc = nlp(text[:50000])
    spans = [(ent.start_char, ent.end_char) for ent in doc.ents if ent.label_ == "PERSON"]
    if not spans:
        return text
    out: list[str] = []
    last = 0
    for start, end in spans:
        if start < last:
            continue
        snippet = text[start:end].strip()
        # Avoid redacting placeholder tokens already inserted
        if snippet.startswith("[") and snippet.endswith("]"):
            continue
        out.append(text[last:start])
        out.append("[NAME]")
        last = end
    out.append(text[last:])
    return "".join(out)


def anonymize_text(text: str, use_ner: bool = True) -> str:
    """Anonymize PII and protected demographic attributes from CV text.

    Args:
        text: Extracted CV text (raw or normalized).
        use_ner: Whether to run spaCy PERSON NER in addition to regex rules.

    Returns:
        Normalized, anonymized text safe for persistence and embedding.
    """
    if not text:
        return ""

    t = _redact_first_line_name(text)

    # 1. Explicit name headers (e.g., "Candidate name: Michael Johnson.")
    t = EXPLICIT_NAME_RE.sub(r"\1: [NAME]", t)

    # 2. Contact info & personal URLs
    t = EMAIL_RE.sub("[EMAIL]", t)
    t = URL_RE.sub("[URL]", t)
    t = PHONE_RE.sub("[PHONE]", t)

    # 3. Addresses & ZIP codes
    t = ADDRESS_FIELD_RE.sub("[ADDRESS]", t)
    t = STREET_ADDRESS_RE.sub("[ADDRESS]", t)
    t = ZIP_CODE_RE.sub("[POSTAL_CODE]", t)

    # 4. Date of birth, age, religion, marital status, gender fields
    t = DOB_RE.sub("[DOB]", t)
    t = AGE_RE.sub("[AGE]", t)
    t = RELIGION_FIELD_RE.sub("[RELIGION]", t)
    t = RELIGION_TERMS_RE.sub("[RELIGION]", t)
    t = MARITAL_FIELD_RE.sub("[MARITAL_STATUS]", t)
    t = MARITAL_TERMS_RE.sub("[MARITAL_STATUS]", t)
    t = GENDER_FIELD_RE.sub("[GENDER]", t)

    # 5. NER PERSON redaction (run before pronoun/honorific cleanup so "Mr. John Doe" is caught)
    if use_ner:
        t = _redact_spacy_persons(t)

    # 6. Honorific + Name fallback, standalone honorifics & gender pronouns
    t = HONORIFIC_NAME_RE.sub("[TITLE] [NAME]", t)
    t = HONORIFIC_RE.sub("[TITLE]", t)
    t = GENDER_PRONOUN_RE.sub("[PRONOUN]", t)

    return normalize_text(t)


def anonymize_batch(texts: list[str], use_ner: bool = True) -> list[str]:
    """Batch anonymization leveraging spaCy nlp.pipe() for better throughput."""
    if not texts:
        return []
    if not use_ner:
        return [anonymize_text(t, use_ner=False) for t in texts]

    # Step 1: fast regex pre-pass (without NER)
    pre_texts: list[str] = []
    for text in texts:
        t = _redact_first_line_name(text)
        t = EXPLICIT_NAME_RE.sub(r"\1: [NAME]", t)
        t = EMAIL_RE.sub("[EMAIL]", t)
        t = URL_RE.sub("[URL]", t)
        t = PHONE_RE.sub("[PHONE]", t)
        t = ADDRESS_FIELD_RE.sub("[ADDRESS]", t)
        t = STREET_ADDRESS_RE.sub("[ADDRESS]", t)
        t = ZIP_CODE_RE.sub("[POSTAL_CODE]", t)
        t = DOB_RE.sub("[DOB]", t)
        t = AGE_RE.sub("[AGE]", t)
        t = RELIGION_FIELD_RE.sub("[RELIGION]", t)
        t = RELIGION_TERMS_RE.sub("[RELIGION]", t)
        t = MARITAL_FIELD_RE.sub("[MARITAL_STATUS]", t)
        t = MARITAL_TERMS_RE.sub("[MARITAL_STATUS]", t)
        t = GENDER_FIELD_RE.sub("[GENDER]", t)
        pre_texts.append(t)

    # Step 2: batched spaCy NER
    nlp = _load_spacy_ner()
    ner_texts: list[str] = []
    if nlp is not None:
        for text, doc in zip(pre_texts, nlp.pipe([p[:50000] for p in pre_texts], batch_size=32)):
            spans = [(ent.start_char, ent.end_char) for ent in doc.ents if ent.label_ == "PERSON"]
            if not spans:
                ner_texts.append(text)
                continue
            out: list[str] = []
            last = 0
            for start, end in spans:
                if start < last:
                    continue
                snippet = text[start:end].strip()
                if snippet.startswith("[") and snippet.endswith("]"):
                    continue
                out.append(text[last:start])
                out.append("[NAME]")
                last = end
            out.append(text[last:])
            ner_texts.append("".join(out))
    else:
        ner_texts = pre_texts

    # Step 3: honorifics, pronouns, whitespace normalization
    results: list[str] = []
    for t in ner_texts:
        t = HONORIFIC_NAME_RE.sub("[TITLE] [NAME]", t)
        t = HONORIFIC_RE.sub("[TITLE]", t)
        t = GENDER_PRONOUN_RE.sub("[PRONOUN]", t)
        results.append(normalize_text(t))
    return results


def detect_pii_leakage(text: str) -> dict[str, list[str]]:
    """Audit helper (used in CI test_pii.py) to detect residual PII patterns."""
    return {
        "emails": EMAIL_RE.findall(text),
        "phones": PHONE_RE.findall(text),
        "urls": URL_RE.findall(text),
        "pronouns": GENDER_PRONOUN_RE.findall(text),
        "honorifics": HONORIFIC_RE.findall(text),
        "religions": RELIGION_TERMS_RE.findall(text),
        "marital_status": MARITAL_TERMS_RE.findall(text),
        "dob": DOB_RE.findall(text),
    }
