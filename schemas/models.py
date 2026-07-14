"""
schemas/models.py

Pydantic models for all structured data in the pipeline.
Used for validation at agent boundaries.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ── Employment ────────────────────────────────────────────────────

class EmploymentEntry(BaseModel):
    employer:           str
    title:              str
    start_year:         Optional[int]   = None
    end_year:           Optional[int]   = None   # None = current
    duration_years:     Optional[float] = None
    department:         Optional[str]   = None
    responsibilities:   list[str]       = Field(default_factory=list)
    technologies:       list[str]       = Field(default_factory=list)
    projects:           list[str]       = Field(default_factory=list)

class EnrichedEmployment(EmploymentEntry):
    """Employment entry after Business Domain Agent enrichment."""
    employer_type:      str             = "Unknown"
    is_international_bank: bool         = False
    is_domestic_bank:   bool            = False
    business_domains:   list[str]       = Field(default_factory=list)
    domain_identified:  str             = "None"
    bank_type:          str             = "Unknown"
    products:           list[str]       = Field(default_factory=list)
    regulations:        list[str]       = Field(default_factory=list)
    client_type:        str             = "Unknown"
    recency_weight:     float           = 1.0


# ── Candidate Profile ─────────────────────────────────────────────

class CandidateProfile(BaseModel):
    name:                   str                     = "Unknown"
    total_experience_years: float                   = 0.0
    current_title:          str                     = "Unknown"
    current_company:        str                     = "Unknown"
    employment_history:     list[EmploymentEntry]   = Field(default_factory=list)
    skills_technical:       list[str]               = Field(default_factory=list)
    skills_domain:          list[str]               = Field(default_factory=list)
    certifications:         list[str]               = Field(default_factory=list)
    education:              list[dict]              = Field(default_factory=list)
    career_gaps:            list[dict]              = Field(default_factory=list)
    quality_flags:          list[str]               = Field(default_factory=list)


# ── JD Models ─────────────────────────────────────────────────────

class JDRequirements(BaseModel):
    true_function:              str             = "Unknown"
    true_seniority:             str             = "Unknown"
    true_domain:                str             = "Unknown"
    required_institution_type:  str             = "International Bank"
    minimum_relevant_years:     int             = 0
    must_have:                  list[str]       = Field(default_factory=list)
    nice_to_have:               list[str]       = Field(default_factory=list)
    technologies_required:      list[str]       = Field(default_factory=list)
    regulations_mentioned:      list[str]       = Field(default_factory=list)
    products_mentioned:         list[str]       = Field(default_factory=list)
    jd_quality_flags:           list[str]       = Field(default_factory=list)
    interpretation_confidence:  float           = 1.0


# ── Rule Result ───────────────────────────────────────────────────

class RuleResult(BaseModel):
    rule_name:              str
    status:                 str             # "Selected" | "Rejected" | "Error"
    overall_score:          int             = 0

    # Conviction block (plain English — shown to recruiter first)
    overall_conviction:     str             = ""
    domain_conviction:      str             = ""
    jd_conviction:          str             = ""

    # Rule-specific fields
    international_bank_found:       bool            = False
    international_banks_identified: list[str]       = Field(default_factory=list)
    domain_identified:              str             = "None"
    jd_relevance_percent:           int             = 0
    jd_relevance_breakdown:         dict            = Field(default_factory=dict)
    role_match_percent:             int             = 0
    role_match_breakdown:           dict            = Field(default_factory=dict)

    # Evidence and reasoning
    evidence:               list[str]       = Field(default_factory=list)
    strengths:              list[str]       = Field(default_factory=list)
    weaknesses:             list[str]       = Field(default_factory=list)
    rejection_reasons:      list[str]       = Field(default_factory=list)
    reason:                 str             = ""
    recommendation:         str             = ""
    next_step:              str             = ""


# ── Final Decision ────────────────────────────────────────────────

class FinalDecision(BaseModel):
    status:             str     # "Selected" | "Rejected" | "Needs Review"
    overall_score:      int     = 0
    overall_conviction: str     = ""
    rule_summary:       dict    = Field(default_factory=dict)
    borderline:         bool    = False
    decision_confidence: float  = 1.0
    recommendation:     str     = ""
    recruiter_report:   str     = ""


# ── Audit ─────────────────────────────────────────────────────────

class AuditResult(BaseModel):
    passed:                 bool            = True
    flags:                  list[str]       = Field(default_factory=list)
    corrections:            list[str]       = Field(default_factory=list)
    confidence_adjustment:  int             = 0
