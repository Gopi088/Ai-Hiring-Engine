"""
agents/audit_agent.py — Audit & Consistency Agent

Responsibilities:
  - Cross-reference every evidence claim against raw resume text
  - Check score vs conviction consistency
  - Check domain_identified label is accurate
  - Flag hallucinated or vague evidence
  - Adjust confidence if issues found

LangGraph node name: "audit"
"""

import logging
from agents.deepseek_client import call_deepseek_json, DeepSeekError
from schemas.pipeline_state import PipelineState

logger = logging.getLogger(__name__)

AUDIT_PROMPT = """
You are an AI audit specialist reviewing a hiring decision for accuracy.

Your job is to check:
1. Does every evidence claim actually appear in the resume text?
2. Is the domain_identified label accurate given the evidence?
3. Is the conviction consistent with the score? (high score + negative
   conviction = inconsistency)
4. Are rejection reasons specific, not vague?
5. Are there any claims that cannot be verified from the resume?

Return ONLY valid JSON:
{
  "passed": <true|false>,
  "flags": ["<specific issue found>", ...],
  "corrections": ["<suggested correction>", ...],
  "hallucinated_claims": ["<claim not found in resume>", ...],
  "confidence_adjustment": <int, negative if issues found, e.g. -10>
}

If everything checks out, return passed=true with empty lists.
Be strict. A claim like "worked at Deutsche Bank" must appear in the resume.
""".strip()


def _check_evidence_in_resume(evidence: list[str], resume_text: str) -> list[str]:
    """
    Deterministic check: does the evidence text appear in the resume?
    Looks for key terms from each evidence claim.
    """
    hallucinated = []
    resume_lower = resume_text.lower()

    for claim in evidence:
        # Extract key terms (employer names, system names, domain terms)
        # Simple heuristic: check if at least 2 significant words appear
        words = [w for w in claim.split() if len(w) > 4]
        matches = sum(1 for w in words if w.lower() in resume_lower)
        if words and matches == 0:
            hallucinated.append(claim)

    return hallucinated


def audit_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: Audit & Consistency Agent.
    """
    logger.info("Audit Agent: starting")
    errors      = list(state.get("errors", []))
    resume_raw  = state.get("resume_raw", "")
    rule_results= state.get("rule_results", {})
    final       = state.get("final_decision", {})

    all_flags       = []
    all_corrections = []
    confidence_adj  = 0

    # ── Deterministic: evidence cross-reference ───────────────────
    for rule_name, result in rule_results.items():
        evidence = result.get("evidence", [])
        if evidence and resume_raw:
            hallucinated = _check_evidence_in_resume(evidence, resume_raw)
            if hallucinated:
                for claim in hallucinated:
                    flag = f"[{rule_name}] Evidence not verified in resume: '{claim}'"
                    all_flags.append(flag)
                    logger.warning(flag)
                confidence_adj -= 5 * len(hallucinated)

    # ── Deterministic: score vs status consistency ─────────────────
    overall_score  = final.get("overall_score", 0)
    final_status   = final.get("status", "")
    if final_status == "Selected" and overall_score < 50:
        flag = f"Score-status mismatch: status=Selected but score={overall_score}"
        all_flags.append(flag)
        all_corrections.append("Review decision — score is low for Selected status")
        confidence_adj -= 15
    if final_status == "Rejected" and overall_score > 80:
        flag = f"Score-status mismatch: status=Rejected but score={overall_score}"
        all_flags.append(flag)
        all_corrections.append("Review decision — score is high for Rejected status")
        confidence_adj -= 15

    # ── LLM: deep consistency check ──────────────────────────────
    try:
        rule1 = rule_results.get("rule1", {})
        user_prompt = f"""
Resume text (first 1500 chars):
{resume_raw[:1500]}

Rule 1 result:
  status           : {rule1.get('status')}
  overall_score    : {rule1.get('overall_score')}
  domain_identified: {rule1.get('domain_identified')}
  conviction       : {rule1.get('overall_conviction')}
  evidence         : {rule1.get('evidence')}
  rejection_reasons: {rule1.get('rejection_reasons')}

Final decision:
  status       : {final.get('status')}
  overall_score: {final.get('overall_score')}
  conviction   : {final.get('overall_conviction')}

Audit this for accuracy and consistency. Return only JSON.
""".strip()

        audit = call_deepseek_json(AUDIT_PROMPT, user_prompt)
        all_flags       += audit.get("flags", [])
        all_corrections += audit.get("corrections", [])
        confidence_adj  += audit.get("confidence_adjustment", 0)
        passed           = audit.get("passed", True) and len(all_flags) == 0

        logger.info(
            f"Audit Agent: passed={passed}, "
            f"flags={len(all_flags)}, "
            f"confidence_adj={confidence_adj}"
        )

    except DeepSeekError as e:
        logger.error(f"Audit Agent LLM check failed: {e}")
        errors.append({"agent": "audit", "error": str(e)})
        passed = len(all_flags) == 0

    audit_result = {
        "passed":               passed,
        "flags":                all_flags,
        "corrections":          all_corrections,
        "confidence_adjustment": confidence_adj,
    }

    # Apply confidence adjustment to final decision
    updated_final = {
        **final,
        "decision_confidence": max(
            0.0,
            min(1.0, final.get("decision_confidence", 1.0) + confidence_adj / 100)
        ),
        "audit_flags": all_flags,
    }

    return {
        **state,
        "audit_result":  audit_result,
        "final_decision": updated_final,
        "errors":         errors,
    }
