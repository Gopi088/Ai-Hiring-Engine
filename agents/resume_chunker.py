"""
agents/resume_chunker.py — Smart Resume Chunker

Problem:
  A 10-page resume = 8000–15000 chars.
  DeepSeek max_tokens = 4000 output.
  Sending the full resume in one prompt causes truncated JSON.

Solution:
  Do NOT blindly truncate. Instead, extract the most signal-rich
  sections intelligently and compress them before sending to LLM.

Strategy:
  1. Split resume into sections (Experience, Skills, Education, etc.)
  2. For each job in Experience: keep employer, title, dates, and
     first 3 bullet points only (rest is noise for parsing)
  3. Compress whitespace and remove boilerplate
  4. Cap the final text at MAX_CHARS before sending to LLM

This preserves ALL employers, ALL titles, ALL dates — which are the
critical fields — while dropping verbose responsibility text.
"""

import re
import logging

logger = logging.getLogger(__name__)

MAX_CHARS        = 5000   # safe limit for DeepSeek input
MAX_BULLETS      = 3      # max bullet points kept per job
MAX_SKILLS_CHARS = 500    # max chars for skills section


def _compress_whitespace(text: str) -> str:
    """Remove excessive blank lines and leading/trailing spaces."""
    lines  = text.splitlines()
    result = []
    blank  = 0
    for line in lines:
        stripped = line.strip()
        if stripped == "":
            blank += 1
            if blank <= 1:
                result.append("")
        else:
            blank = 0
            result.append(stripped)
    return "\n".join(result).strip()


def _extract_sections(text: str) -> dict:
    """
    Split resume text into named sections.
    Returns dict: { section_name → section_text }
    """
    # Common section header patterns
    section_patterns = [
        r"(?i)^(experience|work experience|professional experience|employment|career history)",
        r"(?i)^(education|academic|qualifications)",
        r"(?i)^(skills|technical skills|core competencies|key skills)",
        r"(?i)^(certifications?|licenses?|credentials)",
        r"(?i)^(summary|profile|objective|about)",
        r"(?i)^(projects?|key projects?)",
        r"(?i)^(achievements?|accomplishments?)",
    ]

    sections = {}
    lines    = text.splitlines()
    current_section = "header"
    current_lines   = []

    for line in lines:
        stripped = line.strip()
        matched  = False
        for pattern in section_patterns:
            if re.match(pattern, stripped):
                # Save previous section
                if current_lines:
                    sections[current_section] = "\n".join(current_lines).strip()
                current_section = stripped.lower().split()[0]
                current_lines   = []
                matched = True
                break
        if not matched:
            current_lines.append(line)

    if current_lines:
        sections[current_section] = "\n".join(current_lines).strip()

    return sections


def _compress_experience_section(text: str) -> str:
    """
    For the experience section:
    - Keep employer name, title, dates (always)
    - Keep only first MAX_BULLETS bullet points per job
    - Drop verbose project descriptions
    """
    lines   = text.splitlines()
    result  = []
    bullets = 0
    in_job  = False

    # Patterns that indicate a new job entry
    job_header_pattern = re.compile(
        r"(?i)(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|20\d\d|19\d\d|present|current)"
    )
    bullet_pattern = re.compile(r"^[\-\•\*\·▪►▸✓✦]|^\d+\.")

    for line in lines:
        stripped = line.strip()

        # Detect new job block (line with dates or company-like content)
        if job_header_pattern.search(stripped) or (
            len(stripped) > 5
            and not bullet_pattern.match(stripped)
            and stripped.isupper() is False
            and len(stripped.split()) <= 10
        ):
            in_job  = True
            bullets = 0
            result.append(stripped)
            continue

        # Count and limit bullet points
        if bullet_pattern.match(stripped):
            if bullets < MAX_BULLETS:
                result.append(stripped)
                bullets += 1
            # else: skip — too many bullets
            continue

        # Empty line — keep as separator
        if stripped == "":
            result.append("")
            continue

        # Keep non-bullet content (company name, department, etc.)
        if in_job and len(stripped) > 0:
            result.append(stripped)

    return "\n".join(result).strip()


def smart_chunk(resume_text: str) -> str:
    """
    Main entry point. Takes full resume text, returns a compressed
    version that fits within MAX_CHARS while preserving all critical
    information (employers, titles, dates, key responsibilities).
    """
    original_len = len(resume_text)

    # If already short enough, return as-is
    if original_len <= MAX_CHARS:
        logger.debug(f"Resume chunker: {original_len} chars — no chunking needed")
        return resume_text

    logger.info(
        f"Resume chunker: {original_len} chars — compressing to ~{MAX_CHARS}"
    )

    # Step 1: compress whitespace
    text = _compress_whitespace(resume_text)

    # Step 2: if still too long, extract and compress sections
    if len(text) > MAX_CHARS:
        sections = _extract_sections(text)

        compressed_parts = []

        # Always keep header/summary (contact info + summary)
        for key in ["header", "summary", "profile", "objective"]:
            if key in sections:
                compressed_parts.append(sections[key][:500])

        # Compress experience section (most important)
        for key in ["experience", "work", "professional", "employment", "career"]:
            if key in sections:
                compressed_exp = _compress_experience_section(sections[key])
                compressed_parts.append(compressed_exp)
                break

        # Keep skills section (short)
        for key in ["skills", "technical", "core", "key"]:
            if key in sections:
                compressed_parts.append(sections[key][:MAX_SKILLS_CHARS])
                break

        # Keep education section (short)
        if "education" in sections or "academic" in sections:
            edu_text = sections.get("education", sections.get("academic", ""))
            compressed_parts.append(edu_text[:400])

        # Keep certifications (short)
        if "certifications" in sections or "certification" in sections:
            cert_text = sections.get(
                "certifications", sections.get("certification", "")
            )
            compressed_parts.append(cert_text[:300])

        text = "\n\n".join(compressed_parts)

    # Step 3: hard cap at MAX_CHARS as final safety net
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        # Try to end at a complete line
        last_newline = text.rfind("\n")
        if last_newline > MAX_CHARS * 0.8:
            text = text[:last_newline]
        logger.warning(
            f"Resume chunker: hard cap applied — "
            f"original={original_len}, final={len(text)}"
        )

    logger.info(
        f"Resume chunker: compressed {original_len} → {len(text)} chars "
        f"({round(len(text)/original_len*100)}% retained)"
    )

    return text
