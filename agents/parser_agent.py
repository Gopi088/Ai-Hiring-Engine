"""
agents/parser_agent.py — Agent 0: Intake & Parse Agent

Responsibilities:
  - Extract text from PDF/DOCX/TXT (deterministic — no LLM)
  - Parse resume into structured CandidateProfile (LLM)
  - Parse JD into raw structured fields (LLM)
  - Validate date consistency (deterministic)
  - Flag resume quality issues (deterministic)

LangGraph node name: "parser"
"""

import io
import logging
import pathlib
from datetime import datetime

from agents.deepseek_client import call_deepseek_json, DeepSeekError
from agents.resume_chunker import smart_chunk
from schemas.pipeline_state import PipelineState

logger = logging.getLogger(__name__)

# ── System prompts ────────────────────────────────────────────────

RESUME_PARSE_PROMPT = """
You are a precise resume parsing engine.
Extract structured information from the resume text provided.
Return ONLY valid JSON. No markdown. No preamble. No explanation.

JSON schema:
{
  "name": "string",
  "current_title": "string",
  "current_company": "string",
  "total_experience_years": <float>,
  "employment_history": [
    {
      "employer": "string",
      "title": "string",
      "start_year": <int or null>,
      "end_year": <int or null — null if current role>,
      "duration_years": <float>,
      "department": "string or null",
      "responsibilities": ["short phrase max 80 chars", ...],
      "technologies": ["string", ...],
      "projects": ["short phrase max 80 chars", ...]
    }
  ],
  "skills_technical": ["string", ...],
  "skills_domain": ["string", ...],
  "certifications": ["string", ...],
  "education": [
    { "degree": "string", "institution": "string", "year": <int or null> }
  ]
}

STRICT RULES:
- Each responsibility/project: MAX 80 characters. Summarise, do not quote verbatim.
- Max 5 responsibilities per role.
- Max 5 projects per role.
- Max 10 technologies per role.
- If a date is missing, use null.
- total_experience_years = sum of all role durations.
- Return ONLY the JSON object. Nothing else.
""".strip()

JD_PARSE_PROMPT = """
You are a precise job description parsing engine.
Extract structured information from the JD text provided.
Return ONLY valid JSON. No markdown. No preamble.

JSON schema:
{
  "title": "string",
  "company": "string",
  "location": "string or null",
  "raw_requirements": ["string", ...],
  "raw_responsibilities": ["string", ...],
  "years_experience_mentioned": "string or null",
  "technologies_listed": ["string", ...],
  "domain_keywords": ["string", ...]
}

Rules:
- Extract verbatim where possible.
- Do not interpret — just extract.
- Return ONLY the JSON object.
""".strip()


# ── File extraction (deterministic — no LLM) ─────────────────────

def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """
    Extract plain text from any supported file format.
    Supports: PDF (text), PDF (scanned), DOCX, TXT,
              JPG, JPEG, PNG, BMP, TIFF, WEBP

    Routing logic:
      .txt              → direct decode
      .docx/.doc        → python-docx
      .jpg/.png/etc.    → OCR (pytesseract)
      .pdf (text)       → pdfplumber
      .pdf (scanned)    → OCR via pdf2image + pytesseract
    """
    from agents.ocr_agent import (
        IMAGE_EXTENSIONS, is_image_file, is_scanned_pdf,
        ocr_image_bytes, ocr_scanned_pdf
    )

    suffix = pathlib.Path(filename).suffix.lower()

    # ── Plain text ──────────────────────────────────────────────
    if suffix == ".txt":
        return file_bytes.decode("utf-8", errors="ignore").strip()

    # ── Image file → OCR ────────────────────────────────────────
    if suffix in IMAGE_EXTENSIONS:
        logger.info(f"Parser: image file detected ({suffix}) — routing to OCR")
        return ocr_image_bytes(file_bytes, filename)

    # ── DOCX ────────────────────────────────────────────────────
    if suffix in (".docx", ".doc"):
        return _docx_to_text(file_bytes)

    # ── PDF: detect if text-based or scanned ────────────────────
    if suffix == ".pdf":
        # Try text extraction first (fast)
        text = _pdf_to_text(file_bytes)
        if text and len(text.strip()) > 100:
            logger.debug("Parser: text-based PDF detected")
            return text
        else:
            # Very little text → likely scanned PDF
            logger.info("Parser: scanned PDF detected — routing to OCR")
            return ocr_scanned_pdf(file_bytes)

    raise ValueError(
        f"Unsupported file type '{suffix}'. "
        f"Supported: PDF, DOCX, TXT, JPG, JPEG, PNG, BMP, TIFF, WEBP"
    )


def _pdf_to_text(data: bytes) -> str:
    try:
        import pdfplumber
    except ImportError:
        raise RuntimeError("pdfplumber required: pip install pdfplumber")
    parts = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
    return "\n".join(parts).strip()


def _docx_to_text(data: bytes) -> str:
    try:
        import docx
    except ImportError:
        raise RuntimeError("python-docx required: pip install python-docx")
    doc = docx.Document(io.BytesIO(data))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()


# ── Deterministic quality checks ─────────────────────────────────

def _quality_flags(resume_text: str) -> list[str]:
    from config import RESUME_MIN_WORDS, RESUME_MAX_WORDS
    flags = []
    word_count = len(resume_text.split())
    if word_count < RESUME_MIN_WORDS:
        flags.append(f"resume_too_short ({word_count} words)")
    if word_count > RESUME_MAX_WORDS:
        flags.append(f"resume_very_long ({word_count} words)")
    return flags


def _check_date_consistency(employment_history: list) -> list[str]:
    """Deterministic date validation — no LLM."""
    flags = []
    current_year = datetime.now().year
    for job in employment_history:
        start = job.get("start_year")
        end   = job.get("end_year")
        if start and start > current_year:
            flags.append(f"Future start date at {job.get('employer')}: {start}")
        if start and end and end < start:
            flags.append(f"End before start at {job.get('employer')}: {start}-{end}")
    return flags


# ── LangGraph node ────────────────────────────────────────────────

def parser_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: Intake & Parse Agent.
    Reads resume_raw and jd_raw from state.
    Writes candidate_profile and jd_profile_raw to state.
    """
    logger.info("Parser Agent: starting")
    errors = list(state.get("errors", []))

    # ── Parse resume ──────────────────────────────────────────────
    resume_text = state.get("resume_raw", "")
    candidate_profile = {}
    quality_flags     = _quality_flags(resume_text)

    # Smart chunk: compress long resumes while preserving all critical fields
    resume_chunked = smart_chunk(resume_text)

    try:
        parsed = call_deepseek_json(
            RESUME_PARSE_PROMPT,
            f"Parse this resume:\n\n{resume_chunked}"
        )
        date_flags = _check_date_consistency(
            parsed.get("employment_history", [])
        )
        quality_flags.extend(date_flags)
        parsed["quality_flags"] = quality_flags
        candidate_profile = parsed
        logger.info(
            f"Parser Agent: resume parsed — "
            f"{parsed.get('name')}, "
            f"{parsed.get('total_experience_years')} yrs, "
            f"{len(parsed.get('employment_history', []))} roles"
        )
    except DeepSeekError as e:
        logger.error(f"Parser Agent: resume parse failed — {e}")
        errors.append({"agent": "parser", "error": str(e), "field": "resume"})
        candidate_profile = {"quality_flags": quality_flags + ["parse_failed"]}

    # ── Parse JD ──────────────────────────────────────────────────
    jd_text      = state.get("jd_raw", "")
    jd_profile   = {}

    try:
        jd_profile = call_deepseek_json(
            JD_PARSE_PROMPT,
            f"Parse this job description:\n\n{jd_text}"
        )
        logger.info(
            f"Parser Agent: JD parsed — title: {jd_profile.get('title')}"
        )
    except DeepSeekError as e:
        logger.error(f"Parser Agent: JD parse failed — {e}")
        errors.append({"agent": "parser", "error": str(e), "field": "jd"})
        jd_profile = {"title": state.get("role", "Unknown")}

    return {
        **state,
        "candidate_profile": candidate_profile,
        "jd_profile_raw":    jd_profile,
        "errors":            errors,
    }
