"""
orchestrator.py — LangGraph Pipeline Orchestrator

Builds and compiles the full hiring engine pipeline as a LangGraph StateGraph.

Node order:
  parser → jd_intelligence → business_domain → experience_weight
         → rule1 (→ rule2 → ... when added)
         → synthesis → audit

Conditional edge after each rule:
  If pipeline_status == "rejected" → skip remaining rules → synthesis
  Else → next rule

Adding Rule 2:
  1. Create rules/rule2.py with rule2_node()
  2. Add "rule2" to RULE_PIPELINE in config.py
  3. Add node and edge below in _add_rule_nodes()
  Nothing else changes.
"""

import logging
import uuid
from datetime import datetime, timezone

from langgraph.graph import StateGraph, END

from schemas.pipeline_state import PipelineState
from agents.parser_agent          import parser_node
from agents.jd_intelligence_agent import jd_intelligence_node
from agents.company_intelligence_agent import company_intelligence_node
from agents.business_domain_agent import business_domain_node
from agents.experience_weight_agent import experience_weight_node
from agents.synthesis_agent       import synthesis_node
from agents.audit_agent           import audit_node
from rules.rule1                  import rule1_node
from config                       import RULE_PIPELINE

logger = logging.getLogger(__name__)

# ── Rule node registry ────────────────────────────────────────────
# Add new rules here as they are implemented.
RULE_NODE_REGISTRY: dict[str, callable] = {
    "rule1": rule1_node,
    # "rule2": rule2_node,   ← import and add when rule2.py is ready
}


def _should_continue(state: PipelineState) -> str:
    """
    Conditional edge: check if pipeline should continue or jump to synthesis.
    Returns the name of the next node.
    """
    if state.get("pipeline_status") == "rejected":
        logger.info("Orchestrator: pipeline rejected — jumping to synthesis")
        return "synthesis"
    return "continue"


def build_pipeline() -> StateGraph:
    """
    Build and compile the LangGraph StateGraph.
    Returns a compiled graph ready to invoke.
    """
    graph = StateGraph(PipelineState)

    # ── Fixed nodes ───────────────────────────────────────────────
    graph.add_node("parser",              parser_node)
    graph.add_node("jd_intelligence",     jd_intelligence_node)
    graph.add_node("company_intelligence",company_intelligence_node)
    graph.add_node("business_domain",     business_domain_node)
    graph.add_node("experience_weight",   experience_weight_node)
    graph.add_node("synthesis",           synthesis_node)
    graph.add_node("audit",              audit_node)

    # ── Rule nodes (driven by RULE_PIPELINE config) ───────────────
    active_rules = []
    for rule_name in RULE_PIPELINE:
        node_fn = RULE_NODE_REGISTRY.get(rule_name)
        if node_fn is None:
            raise ValueError(
                f"Rule '{rule_name}' is in RULE_PIPELINE but has no "
                f"registered node function in RULE_NODE_REGISTRY. "
                f"Add it to orchestrator.py."
            )
        graph.add_node(rule_name, node_fn)
        active_rules.append(rule_name)
        logger.debug(f"Orchestrator: registered node '{rule_name}'")

    # ── Fixed edges (pre-rule) ────────────────────────────────────
    graph.set_entry_point("parser")
    graph.add_edge("parser",              "jd_intelligence")
    graph.add_edge("jd_intelligence",     "company_intelligence")
    graph.add_edge("company_intelligence","business_domain")
    graph.add_edge("business_domain",     "experience_weight")

    # ── Rule edges (conditional: continue or skip to synthesis) ───
    if active_rules:
        # experience_weight → first rule
        graph.add_edge("experience_weight", active_rules[0])

        for i, rule_name in enumerate(active_rules):
            if i < len(active_rules) - 1:
                next_rule = active_rules[i + 1]
                # Conditional: rejected → synthesis, else → next rule
                graph.add_conditional_edges(
                    rule_name,
                    _should_continue,
                    {
                        "synthesis": "synthesis",
                        "continue":  next_rule,
                    }
                )
            else:
                # Last rule → conditional to synthesis
                graph.add_conditional_edges(
                    rule_name,
                    _should_continue,
                    {
                        "synthesis": "synthesis",
                        "continue":  "synthesis",
                    }
                )
    else:
        # No rules configured — go straight to synthesis
        graph.add_edge("experience_weight", "synthesis")

    # ── Post-synthesis ─────────────────────────────────────────────
    graph.add_edge("synthesis", "audit")
    graph.add_edge("audit",     END)

    return graph.compile()


# Compiled pipeline (singleton — built once at import time)
pipeline = build_pipeline()


def run_pipeline(
    resume_raw: str,
    jd_raw:     str,
    company:    str,
    role:       str,
) -> dict:
    """
    Run the full hiring pipeline.

    Args:
        resume_raw: extracted text from resume
        jd_raw:     extracted text from JD
        company:    hiring company name
        role:       job role/title

    Returns:
        Final PipelineState dict with all agent outputs.
    """
    pipeline_id = str(uuid.uuid4())
    logger.info(
        f"Pipeline starting — id={pipeline_id}, "
        f"company={company}, role={role}"
    )

    initial_state: PipelineState = {
        "pipeline_id":      pipeline_id,
        "company":          company,
        "role":             role,
        "timestamp":        datetime.now(timezone.utc).isoformat(),
        "resume_raw":       resume_raw,
        "jd_raw":           jd_raw,
        "pipeline_status":  "running",
        "rule_results":     {},
        "errors":           [],
    }

    final_state = pipeline.invoke(initial_state)

    logger.info(
        f"Pipeline complete — id={pipeline_id}, "
        f"status={final_state.get('final_decision', {}).get('status')}, "
        f"score={final_state.get('final_decision', {}).get('overall_score')}"
    )

    return _format_output(final_state)


def _format_output(state: PipelineState) -> dict:
    """
    Format the final state into a clean API response.
    Removes raw text and internal fields from the response.
    """
    final    = state.get("final_decision", {})
    rule1    = state.get("rule_results", {}).get("rule1", {})
    audit    = state.get("audit_result", {})
    errors   = state.get("errors", [])

    return {
        # ── Header ──────────────────────────────────────────────
        "pipeline_id":      state.get("pipeline_id"),
        "company":          state.get("company"),
        "role":             state.get("role"),
        "timestamp":        state.get("timestamp"),
        "pipeline_status":  state.get("pipeline_status"),

        # ── Company Intelligence (shown first so recruiter knows context)
        "hiring_company": {
            "name":             state.get("company"),
            "industry":         state.get("company_profile", {}).get("industry"),
            "company_type":     state.get("company_profile", {}).get("company_type"),
            "required_background": state.get("company_profile", {}).get("required_candidate_background"),
            "relevant_domains": state.get("company_profile", {}).get("relevant_candidate_domains"),
        },

        # ── Final decision (top level — recruiter reads this first)
        "status":           final.get("status"),
        "overall_score":    final.get("overall_score"),
        "overall_conviction": final.get("overall_conviction"),
        "borderline":       final.get("borderline"),
        "decision_confidence": final.get("decision_confidence"),
        "recommendation":   final.get("recommendation"),
        "recruiter_report": final.get("recruiter_report"),

        # ── Rule 1 detail ────────────────────────────────────────
        "rule1": {
            "status":           rule1.get("status"),
            "overall_score":    rule1.get("overall_score"),

            # Conviction
            "overall_conviction": rule1.get("overall_conviction"),
            "domain_conviction":  rule1.get("domain_conviction"),
            "jd_conviction":      rule1.get("jd_conviction"),

            # Q1 result
            "international_bank_found":        rule1.get("international_bank_found"),
            "international_banks_identified":  rule1.get("international_banks_identified"),
            "domain_identified":               rule1.get("domain_identified"),

            # Q2 result
            "jd_relevance_percent":   rule1.get("jd_relevance_percent"),
            "jd_relevance_breakdown": rule1.get("jd_relevance_breakdown"),
            "role_match_percent":     rule1.get("role_match_percent"),
            "role_match_breakdown":   rule1.get("role_match_breakdown"),

            # Detail
            "evidence":          rule1.get("evidence"),
            "strengths":         rule1.get("strengths"),
            "weaknesses":        rule1.get("weaknesses"),
            "rejection_reasons": rule1.get("rejection_reasons"),
            "reason":            rule1.get("reason"),
            "recommendation":    rule1.get("recommendation"),
        },

        # ── Audit ────────────────────────────────────────────────
        "audit": {
            "passed":   audit.get("passed"),
            "flags":    audit.get("flags"),
        },

        # ── System health ────────────────────────────────────────
        "errors": errors,
    }
