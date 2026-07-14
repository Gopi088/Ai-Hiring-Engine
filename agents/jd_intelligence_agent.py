"""
agents/jd_intelligence_agent.py — Agent 1: JD Intelligence Agent

Responsibilities:
  - Interpret the real function of the role (not just the title)
  - Extract the real seniority level from responsibilities
  - Identify the primary domain required
  - Separate must-have from nice-to-have
  - Flag vague or poorly written JDs
  - Set interpretation_confidence

Runs SECOND in the pipeline (after parser), before any resume evaluation.
Output is used by every downstream rule.

LangGraph node name: "jd_intelligence"
"""

import logging
from agents.deepseek_client import call_deepseek_json, DeepSeekError
from schemas.pipeline_state import PipelineState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a senior talent acquisition specialist with 20 years of experience
interpreting job descriptions for financial services roles.

Your job is to read a JD and extract what it ACTUALLY requires — not just
what it literally says. Many JDs are poorly written, copy-pasted, or use
inflated titles. You see through that.

Return ONLY valid JSON. No markdown. No preamble.

JSON schema:
{
  "true_function": "<Data Engineering | Backend Engineering | Business Analysis | QA | DevOps | Architecture | Wealth Management | Risk & Regulatory | ...>",
  "true_seniority": "<Junior | Mid | Senior | Lead | Principal | Architect | Manager | Director>",
  "true_domain": "<Capital Markets | Investment Banking | Wealth Management | Risk & Regulatory | Retail Banking | Transaction Banking | General FS | Unknown>",
  "required_institution_type": "<International Bank | Fintech | Consulting | Any Financial Services | Not Specified>",
  "minimum_relevant_years": <int — infer from description if not stated>,
  "must_have": ["<concrete requirement 1>", ...],
  "nice_to_have": ["<preferred requirement 1>", ...],
  "technologies_required": ["string", ...],
  "regulations_mentioned": ["string", ...],
  "products_mentioned": ["string", ...],
  "jd_quality_flags": ["vague" | "copy_pasted" | "title_mismatch" | "clear"],
  "interpretation_confidence": <float 0.0-1.0>
}

Rules:
- true_function must reflect WHAT the person will DO, not the job title.
  A JD titled 'Software Engineer' describing BA work → true_function = Business Analysis.
- true_seniority: infer from responsibilities and reporting lines, not just title.
  If the JD says "lead a team of 3" → true_seniority = Lead minimum.
- must_have: requirements the candidate MUST have to be considered.
  Nice_to_have: everything else.
- If the JD does not specify years, infer from the seniority level:
  Junior = 0-2, Mid = 2-5, Senior = 5-8, Lead = 7+, Architect = 10+
- interpretation_confidence: how confident you are in the interpretation.
  Low if the JD is vague, missing key info, or internally inconsistent.
- Return ONLY the JSON object.
""".strip()


def jd_intelligence_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: JD Intelligence Agent.
    Reads jd_raw and jd_profile_raw from state.
    Writes jd_requirements to state.
    """
    logger.info("JD Intelligence Agent: starting")
    errors = list(state.get("errors", []))

    jd_raw      = state.get("jd_raw", "")
    company     = state.get("company", "Unknown")
    role        = state.get("role", "Unknown")
    jd_raw_profile = state.get("jd_profile_raw", {})

    user_prompt = f"""
Company : {company}
Role    : {role}

Raw JD text:
{jd_raw[:2500]}

Raw parsed fields (for reference):
Title mentioned: {jd_raw_profile.get('title', 'Unknown')}
Requirements listed: {jd_raw_profile.get('raw_requirements', [])}
Technologies listed: {jd_raw_profile.get('technologies_listed', [])}

Interpret what this JD actually requires.
Return only the JSON.
""".strip()

    jd_requirements = {}

    try:
        result = call_deepseek_json(SYSTEM_PROMPT, user_prompt)
        jd_requirements = result
        logger.info(
            f"JD Intelligence Agent: interpreted — "
            f"function={result.get('true_function')}, "
            f"seniority={result.get('true_seniority')}, "
            f"domain={result.get('true_domain')}, "
            f"confidence={result.get('interpretation_confidence')}"
        )
    except DeepSeekError as e:
        logger.error(f"JD Intelligence Agent failed: {e}")
        errors.append({"agent": "jd_intelligence", "error": str(e)})
        # Fallback: use raw parsed fields
        jd_requirements = {
            "true_function":            role,
            "true_seniority":           "Unknown",
            "true_domain":              "Unknown",
            "required_institution_type":"Not Specified",
            "minimum_relevant_years":   0,
            "must_have":                jd_raw_profile.get("raw_requirements", []),
            "nice_to_have":             [],
            "technologies_required":    jd_raw_profile.get("technologies_listed", []),
            "regulations_mentioned":    [],
            "products_mentioned":       [],
            "jd_quality_flags":         ["parse_failed"],
            "interpretation_confidence": 0.0,
        }

    return {
        **state,
        "jd_requirements": jd_requirements,
        "errors":          errors,
    }
