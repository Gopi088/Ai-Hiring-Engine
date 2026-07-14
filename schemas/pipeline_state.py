"""
schemas/pipeline_state.py

The single Pydantic state object that flows through every node
in the LangGraph pipeline. Every agent reads from and writes to
this object. No agent invents its own schema.

TypedDict is used (not BaseModel) because LangGraph requires
TypedDict for its StateGraph state.
"""

from typing import TypedDict, Optional, Any


class PipelineState(TypedDict, total=False):
    """
    Shared state across the entire LangGraph pipeline.
    Every agent reads what it needs and writes its output back here.
    """

    # ── Meta ──────────────────────────────────────────────────────
    pipeline_id:     str
    company:         str
    role:            str
    timestamp:       str

    # ── Raw inputs ────────────────────────────────────────────────
    resume_raw:      str        # extracted text from uploaded resume
    jd_raw:          str        # extracted text from uploaded JD

    # ── Agent 0: Parser output ────────────────────────────────────
    candidate_profile: dict     # structured CandidateProfile (see below)
    jd_profile_raw:    dict     # raw JD fields before interpretation

    # ── Company Intelligence Agent output ─────────────────────────
    company_profile:   dict     # what the hiring company does + required domains

    # ── Agent 1: JD Intelligence output ──────────────────────────
    jd_requirements: dict       # interpreted JD requirements

    # ── Business Domain Agent output ─────────────────────────────
    # Enriches each employment entry with domain, bank_type, products etc.
    enriched_employment: list   # list of enriched job objects

    # ── Experience Weight Agent output (deterministic) ────────────
    weighted_experience: dict   # domain → weighted_years mapping

    # ── Rule outputs ──────────────────────────────────────────────
    rule_results: dict          # keyed by rule name, each is a RuleResult

    # ── Pipeline control ──────────────────────────────────────────
    pipeline_status: str        # "running" | "passed" | "rejected" | "error"
    stopped_at:      Optional[str]   # rule name that caused rejection

    # ── Synthesis Agent output ────────────────────────────────────
    final_decision: dict

    # ── Audit Agent output ────────────────────────────────────────
    audit_result: dict

    # ── Error tracking ────────────────────────────────────────────
    errors: list                # list of {agent, error, timestamp}
