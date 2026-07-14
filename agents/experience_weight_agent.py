"""
agents/experience_weight_agent.py — Experience Weight Agent

FULLY DETERMINISTIC — NO LLM CALLS.

Responsibilities:
  - Calculate recency weight for each employment entry
  - Produce weighted_experience: domain → weighted_years mapping
  - This is pure arithmetic. Using LLM here would be wrong.

Recency decay table (from config.RECENCY_WEIGHTS):
  Current → 1.00
  1 year  → 0.95
  2 years → 0.90
  3 years → 0.85
  5 years → 0.70
  8 years → 0.40
  10 years→ 0.20

LangGraph node name: "experience_weight"
"""

import logging
from datetime import datetime

from schemas.pipeline_state import PipelineState
from config import RECENCY_WEIGHTS, RECENCY_FLOOR

logger = logging.getLogger(__name__)

CURRENT_YEAR = datetime.now().year


def _get_recency_weight(end_year: int | None) -> float:
    """
    Deterministic recency weight lookup.
    end_year = None means the role is current → weight = 1.00
    """
    if end_year is None:
        return 1.00

    years_ago = max(0, CURRENT_YEAR - end_year)

    # Exact match in lookup table
    if years_ago in RECENCY_WEIGHTS:
        return RECENCY_WEIGHTS[years_ago]

    # Interpolate between nearest entries
    keys = sorted(RECENCY_WEIGHTS.keys())
    for i in range(len(keys) - 1):
        lo, hi = keys[i], keys[i + 1]
        if lo <= years_ago <= hi:
            ratio  = (years_ago - lo) / (hi - lo)
            weight = RECENCY_WEIGHTS[lo] + ratio * (RECENCY_WEIGHTS[hi] - RECENCY_WEIGHTS[lo])
            return round(max(weight, RECENCY_FLOOR), 3)

    # Beyond the table maximum
    return RECENCY_FLOOR


def _apply_weights(enriched_employment: list) -> tuple[list, dict]:
    """
    Apply recency weights to enriched employment entries.
    Returns:
      - updated list with recency_weight field set
      - domain_weighted_years: { domain → total weighted years }
    """
    updated           = []
    domain_totals: dict[str, float] = {}
    domain_raw:    dict[str, float] = {}

    for job in enriched_employment:
        end_year        = job.get("end_year")          # None = current
        duration        = job.get("duration_years", 0) or 0
        domain          = job.get("domain_identified", "Unknown")
        weight          = _get_recency_weight(end_year)
        weighted_years  = round(duration * weight, 2)

        job_with_weight = {**job, "recency_weight": weight, "weighted_years": weighted_years}
        updated.append(job_with_weight)

        # Accumulate per domain
        domain_totals[domain] = round(domain_totals.get(domain, 0) + weighted_years, 2)
        domain_raw[domain]    = round(domain_raw.get(domain, 0) + duration, 2)

        logger.debug(
            f"  {job.get('employer'):30s} | "
            f"end={str(end_year):4s} | "
            f"duration={duration:.1f}y | "
            f"weight={weight:.2f} | "
            f"weighted={weighted_years:.2f}y | "
            f"domain={domain}"
        )

    return updated, {
        "by_domain_weighted": domain_totals,
        "by_domain_raw":      domain_raw,
    }


def experience_weight_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: Experience Weight Agent.
    Pure Python arithmetic — no LLM.
    Reads enriched_employment from state.
    Writes updated enriched_employment and weighted_experience to state.
    """
    logger.info("Experience Weight Agent: starting (deterministic)")

    enriched = state.get("enriched_employment", [])

    if not enriched:
        logger.warning("Experience Weight Agent: no enriched employment found")
        return {
            **state,
            "weighted_experience": {
                "by_domain_weighted": {},
                "by_domain_raw":      {},
            },
        }

    updated, weighted_experience = _apply_weights(enriched)

    logger.info(
        f"Experience Weight Agent: complete — "
        f"weighted domains: {weighted_experience['by_domain_weighted']}"
    )

    return {
        **state,
        "enriched_employment": updated,
        "weighted_experience": weighted_experience,
    }
