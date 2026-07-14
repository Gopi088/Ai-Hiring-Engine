"""
agents/synthesis_agent.py — Synthesis Agent

Responsibilities:
  - Aggregate all rule scores using configurable weights
  - Apply decision thresholds (from config — not hardcoded)
  - Identify borderline cases for human review
  - Write the final recruiter-facing report (LLM)
  - Set overall_conviction

Decision logic is deterministic (thresholds from config).
Report generation uses LLM.

LangGraph node name: "synthesis"
"""

import logging
from agents.deepseek_client import call_deepseek_json, DeepSeekError
from schemas.pipeline_state import PipelineState
from config import RULE_WEIGHTS, THRESHOLDS

logger = logging.getLogger(__name__)

REPORT_PROMPT = """
You are a senior recruiter writing a hiring recommendation report.
You are given the results of a multi-rule resume screening pipeline.

Write a concise recruiter report in plain English.
No bullet points. No emoji. No scores repeated verbatim.
Write as if you are briefing a hiring manager before an interview.

Structure:
1. Overall recommendation (1 sentence)
2. Why the candidate qualifies or does not (2-3 sentences)
3. Key strengths (1-2 sentences)
4. Key concerns or gaps (1-2 sentences)
5. Suggested next step (1 sentence)

Return ONLY valid JSON:
{
  "overall_conviction": "<1 sentence — direct verdict>",
  "recruiter_report": "<full report as plain text paragraphs>"
}
""".strip()


def _weighted_score(rule_results: dict) -> int:
    """
    Deterministic weighted average of rule scores.
    Only includes rules that ran successfully.
    """
    total_weight = 0.0
    total_score  = 0.0

    for rule_name, weight in RULE_WEIGHTS.items():
        result = rule_results.get(rule_name, {})
        if result.get("status") in ("Selected", "Rejected"):
            score = result.get("overall_score", 0)
            total_score  += score * weight
            total_weight += weight

    if total_weight == 0:
        return 0
    return round(total_score / total_weight)


def _decision_status(overall_score: int, pipeline_status: str) -> str:
    """
    Deterministic threshold logic from config.
    Pipeline rejection overrides score.
    """
    if pipeline_status == "rejected":
        return "Rejected"
    if overall_score >= THRESHOLDS["selected"]:
        return "Selected"
    if overall_score >= THRESHOLDS["needs_review"]:
        return "Needs Review"
    return "Rejected"


def synthesis_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: Synthesis Agent.
    Aggregates rule scores → final decision → recruiter report.
    """
    logger.info("Synthesis Agent: starting")
    errors = list(state.get("errors", []))

    rule_results    = state.get("rule_results", {})
    pipeline_status = state.get("pipeline_status", "running")

    # ── Deterministic: score and status ──────────────────────────
    overall_score   = _weighted_score(rule_results)
    status          = _decision_status(overall_score, pipeline_status)
    borderline      = THRESHOLDS["needs_review"] <= overall_score < THRESHOLDS["selected"]

    rule_summary = {
        name: {
            "status": r.get("status"),
            "score":  r.get("overall_score", 0),
        }
        for name, r in rule_results.items()
    }

    logger.info(
        f"Synthesis Agent: overall_score={overall_score}, "
        f"status={status}, borderline={borderline}"
    )

    # ── LLM: write the recruiter report ──────────────────────────
    overall_conviction = ""
    recruiter_report   = ""

    try:
        user_prompt = f"""
Company : {state.get('company')}
Role    : {state.get('role')}

Pipeline Status : {pipeline_status}
Overall Score   : {overall_score}/100
Decision        : {status}
Borderline      : {borderline}

Rule Results:
{rule_summary}

Rule 1 Detail:
  Status           : {rule_results.get('rule1', {}).get('status')}
  Conviction       : {rule_results.get('rule1', {}).get('overall_conviction')}
  Domain Found     : {rule_results.get('rule1', {}).get('domain_identified')}
  Banks Identified : {rule_results.get('rule1', {}).get('international_banks_identified')}
  JD Relevance     : {rule_results.get('rule1', {}).get('jd_relevance_percent')}%
  Role Match       : {rule_results.get('rule1', {}).get('role_match_percent')}%
  Strengths        : {rule_results.get('rule1', {}).get('strengths')}
  Weaknesses       : {rule_results.get('rule1', {}).get('weaknesses')}
  Reason           : {rule_results.get('rule1', {}).get('reason')}

Write the recruiter report. Return only JSON.
""".strip()

        report = call_deepseek_json(REPORT_PROMPT, user_prompt)
        overall_conviction = report.get("overall_conviction", "")
        recruiter_report   = report.get("recruiter_report", "")
        logger.info("Synthesis Agent: recruiter report generated")

    except DeepSeekError as e:
        logger.error(f"Synthesis Agent report generation failed: {e}")
        errors.append({"agent": "synthesis", "error": str(e)})
        overall_conviction = f"{status}. Overall score: {overall_score}/100."
        recruiter_report   = "Report generation failed. Review rule results directly."

    final_decision = {
        "status":              status,
        "overall_score":       overall_score,
        "overall_conviction":  overall_conviction,
        "rule_summary":        rule_summary,
        "borderline":          borderline,
        "decision_confidence": 0.9 if not errors else 0.6,
        "recommendation":      _recommendation(status),
        "recruiter_report":    recruiter_report,
    }

    return {
        **state,
        "final_decision": final_decision,
        "errors":         errors,
    }


def _recommendation(status: str) -> str:
    mapping = {
        "Selected":     "Proceed to interview",
        "Needs Review": "Escalate to senior recruiter for manual review",
        "Rejected":     "Do not proceed. Send rejection.",
    }
    return mapping.get(status, "Manual review required")
