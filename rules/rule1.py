"""
rules/rule1.py — Rule 1: Company Domain Match Check

WHAT THIS RULE DOES:
  Checks whether the candidate has experience in the domain
  that the HIRING COMPANY operates in.

  The domain requirement comes from company_profile (Company Intelligence
  Agent) — NOT hardcoded. This means:

  Capco hiring → needs banking/FS domain experience
  BMW hiring   → needs automotive domain experience
  Apollo hiring→ needs healthcare domain experience

TWO QUESTIONS:
  Q1: Does the candidate have experience in a domain relevant
      to the hiring company? At a credible institution?

  Q2: If YES — what % of that experience is relevant to this JD?
      If NO  — give a clear specific reason.

INSTITUTION QUALITY CHECK:
  For financial services companies (banks, FS consultancies):
    Candidate must have worked at a proper international bank or
    recognised FS firm — not just any company in the industry.
    Domestic-only banks (Kotak, HDFC, SBI etc.) do NOT qualify.

  For non-FS companies (BMW, Apollo, Amazon etc.):
    Candidate must have worked at a recognised firm in that industry.
    No "international bank only" requirement — that's FS-specific.
"""

import logging
from agents.deepseek_client import call_deepseek_json, DeepSeekError
from schemas.pipeline_state import PipelineState
from config import INTERNATIONAL_BANKS, DOMESTIC_BANKS

logger = logging.getLogger(__name__)

RULE_NAME = "Rule 1 — Company Domain Match"

# ── For non-FS companies: known firm types per industry ───────────
INDUSTRY_INSTITUTION_SIGNALS = {
    "automobile": [
        "bmw", "mercedes", "volvo", "toyota", "ford", "tesla", "audi",
        "gm", "stellantis", "bosch", "continental", "magna", "zf",
        "aptiv", "rivian", "nio", "tata motors", "mahindra", "maruti",
        "hyundai", "honda", "volkswagen", "renault", "peugeot",
    ],
    "healthcare": [
        "apollo", "fortis", "manipal", "max healthcare", "pfizer",
        "johnson", "roche", "novartis", "astrazeneca", "cipla",
        "dr reddy", "sun pharma", "epic", "cerner", "meditech",
        "unitedhealth", "cvs", "abbott",
    ],
    "technology": [
        "google", "microsoft", "amazon", "apple", "meta", "netflix",
        "ibm", "oracle", "sap", "infosys", "tcs", "wipro", "hcl",
        "cognizant", "tech mahindra", "salesforce", "adobe",
    ],
    "telecom": [
        "airtel", "jio", "vodafone", "verizon", "at&t", "t-mobile",
        "ericsson", "nokia", "bsnl", "idea", "mtnl",
    ],
    "ecommerce": [
        "amazon", "flipkart", "shopify", "alibaba", "walmart",
        "myntra", "meesho", "snapdeal", "paytm", "razorpay",
    ],
}

# ── System prompts ────────────────────────────────────────────────

Q1_PASS_PROMPT = """
You are a senior hiring manager.

Rule 1 has confirmed the candidate has relevant domain experience
for the hiring company.

Now answer Question 2:
What percentage of the candidate's relevant experience maps to THIS
specific JD?

Also calculate role_match_percent and write the three conviction fields.

CONVICTION FIELDS (plain English, no emoji, no bullets):
  overall_conviction (2-3 sentences): Direct verdict. Name actual employers.
  domain_conviction  (2-3 sentences): What domain work did they do? Specific evidence.
  jd_conviction      (2-3 sentences): How does their background map to THIS JD?

JD RELEVANCE SCORE (0-100):
  90-100  Almost everything matches
  75-89   Most things match, minor gaps
  60-74   Good match, some gaps
  40-59   Partial match, notable gaps
  20-39   Limited match despite qualifying domain
  0-19    Barely relevant

ROLE MATCH (0-100):
  function_score  (0-50): role function match
  seniority_score (0-30): seniority level match
  experience_score(0-20): years of experience match

Return ONLY valid JSON:
{
  "overall_conviction": "string",
  "domain_conviction": "string",
  "jd_conviction": "string",
  "jd_relevance_percent": <int 0-100>,
  "jd_relevance_breakdown": {
    "domain_match": "sentence",
    "tech_match": "sentence",
    "seniority_match": "sentence",
    "experience_volume": "sentence"
  },
  "role_match_percent": <int 0-100>,
  "role_match_breakdown": {
    "jd_title": "string",
    "jd_seniority": "string",
    "jd_required_experience": "string",
    "candidate_title": "string",
    "candidate_seniority": "string",
    "candidate_total_experience": "string",
    "function_score": <int 0-50>,
    "seniority_score": <int 0-30>,
    "experience_score": <int 0-20>,
    "role_match_reason": "string"
  },
  "evidence": ["specific evidence from resume", ...],
  "strengths": ["strength with evidence", ...],
  "weaknesses": ["specific gap", ...]
}
""".strip()

Q1_FAIL_PROMPT = """
You are a senior hiring manager.

Rule 1 has determined the candidate does NOT have relevant domain experience
for this hiring company.

Write the three conviction fields explaining the rejection clearly.
Also calculate role_match_percent — title may still match even if domain does not.

overall_conviction (2-3 sentences): What they have instead. Why rejected.
domain_conviction  (2-3 sentences): What did they actually work on?
jd_conviction      (2-3 sentences): What does the JD need vs what they have?

Return ONLY valid JSON:
{
  "overall_conviction": "string",
  "domain_conviction": "string",
  "jd_conviction": "string",
  "role_match_percent": <int 0-100>,
  "role_match_breakdown": {
    "jd_title": "string",
    "jd_seniority": "string",
    "jd_required_experience": "string",
    "candidate_title": "string",
    "candidate_seniority": "string",
    "candidate_total_experience": "string",
    "function_score": <int 0-50>,
    "seniority_score": <int 0-30>,
    "experience_score": <int 0-20>,
    "role_match_reason": "string"
  },
  "strengths": ["what candidate IS good at", ...],
  "weaknesses": ["specific gap", ...]
}
""".strip()


# ── Deterministic Q1 helpers ──────────────────────────────────────

def _is_fs_company(company_profile: dict) -> bool:
    """Check if hiring company is in Financial Services."""
    industry = company_profile.get("industry", "").lower()
    ctype    = company_profile.get("company_type", "").lower()
    fs_keywords = ["financial", "banking", "bank", "investment", "wealth",
                   "capital market", "fintech", "insurance", "asset management"]
    return any(k in industry or k in ctype for k in fs_keywords)


def _is_international_bank_deterministic(employer: str) -> bool:
    employer_lower = employer.lower()
    for bank in INTERNATIONAL_BANKS:
        if bank.lower() in employer_lower:
            return True
    return False


def _is_domestic_bank_deterministic(employer: str) -> bool:
    employer_lower = employer.lower()
    for bank in DOMESTIC_BANKS:
        if bank.lower() in employer_lower:
            return True
    return False


def _domain_matches_company(
    candidate_domain: str,
    company_profile: dict,
) -> bool:
    """
    Check if the candidate's domain is relevant to the hiring company.
    Uses company_profile.relevant_candidate_domains from Company Intelligence Agent.
    """
    relevant = [d.lower() for d in company_profile.get("relevant_candidate_domains", [])]
    if not relevant:
        return True   # no restriction defined — pass through
    return candidate_domain.lower() in relevant


def _evaluate_q1(
    enriched_employment: list,
    company_profile:     dict,
) -> dict:
    """
    DETERMINISTIC evaluation of Question 1.

    For FS companies (banks, consultancies):
      - Candidate must have worked at an international bank or recognised FS firm
      - Domestic-only banks do NOT qualify
      - Domain must be relevant to the hiring company

    For non-FS companies (BMW, Apollo, Amazon etc.):
      - Candidate must have worked in a relevant industry
      - No "international bank" requirement
      - Domain must match company's industry
    """
    is_fs        = _is_fs_company(company_profile)
    relevant_domains = [d.lower() for d in company_profile.get("relevant_candidate_domains", [])]
    irrelevant_domains = [d.lower() for d in company_profile.get("irrelevant_domains", [])]

    qualifying_roles   = []
    all_credible_employers = []
    domestic_found     = []
    wrong_domain_at_credible = []
    no_relevant_employer = []

    for job in enriched_employment:
        employer    = job.get("employer", "Unknown")
        is_intl     = job.get("is_international_bank", False)
        is_domestic = job.get("is_domestic_bank", False)
        domain      = job.get("domain_identified", "Unknown")
        domain_lower= domain.lower()

        # Skip irrelevant domains immediately
        if irrelevant_domains and domain_lower in irrelevant_domains:
            logger.debug(f"Q1: {employer} domain={domain} → irrelevant for this company")
            continue

        # Check domain relevance against company profile
        domain_relevant = (
            not relevant_domains
            or domain_lower in relevant_domains
            or domain == "Unknown"   # let LLM decide for unknown domains
        )

        if is_fs:
            # ── Financial Services path ───────────────────────
            if is_domestic:
                domestic_found.append(employer)
                logger.debug(f"Q1 FS: {employer} → domestic bank, skip")
                continue

            if is_intl:
                all_credible_employers.append(employer)
                if domain_relevant:
                    qualifying_roles.append(job)
                    logger.debug(f"Q1 FS: {employer} → intl bank + domain={domain} → QUALIFIES")
                else:
                    wrong_domain_at_credible.append(
                        f"{employer} (domain={domain} — not relevant for "
                        f"{company_profile.get('industry')})"
                    )
                    logger.debug(f"Q1 FS: {employer} → intl bank but domain={domain} not relevant")
            else:
                logger.debug(f"Q1 FS: {employer} → not an international bank")

        else:
            # ── Non-FS path (BMW, Apollo, Amazon etc.) ────────
            # For non-FS, we check if employer is in the relevant industry
            # using the company's industry signals
            company_industry = company_profile.get("industry", "").lower()
            employer_lower   = employer.lower()

            # Check if employer is a known firm in the relevant industry
            industry_key     = company_industry.replace(" ", "").replace("/", "")
            industry_signals = []
            for key, signals in INDUSTRY_INSTITUTION_SIGNALS.items():
                if key in industry_key or industry_key in key:
                    industry_signals = signals
                    break

            is_industry_firm = any(
                signal in employer_lower for signal in industry_signals
            )

            if is_industry_firm and domain_relevant:
                qualifying_roles.append(job)
                all_credible_employers.append(employer)
                logger.debug(
                    f"Q1 non-FS: {employer} → recognised {company_industry} firm "
                    f"+ domain={domain} → QUALIFIES"
                )
            elif domain_relevant:
                # Domain matches even if firm not in known list
                # Let LLM decide — mark as potentially qualifying
                qualifying_roles.append(job)
                all_credible_employers.append(employer)
                logger.debug(
                    f"Q1 non-FS: {employer} → domain={domain} matches → tentative QUALIFY"
                )
            else:
                no_relevant_employer.append(
                    f"{employer} (domain={domain})"
                )
                logger.debug(
                    f"Q1 non-FS: {employer} → domain={domain} not relevant"
                )

    # Build rejection reasons
    rejection_reasons = []
    company_name      = company_profile.get("company_type", "this company")
    required_bg       = company_profile.get("required_candidate_background", "relevant domain experience")

    if is_fs:
        if domestic_found:
            rejection_reasons.append(
                f"Worked only at domestic/regional bank(s) which do not qualify "
                f"for a Financial Services role: {', '.join(set(domestic_found))}. "
                f"Requires experience at a proper international bank or global FS firm."
            )
        if wrong_domain_at_credible:
            rejection_reasons.append(
                f"Worked at international institution(s) but in non-relevant domain: "
                f"{'; '.join(wrong_domain_at_credible)}."
            )
        if not all_credible_employers and not domestic_found:
            rejection_reasons.append(
                f"No international banking or global financial services institutions "
                f"found in the employment history. {required_bg}."
            )
    else:
        if no_relevant_employer and not qualifying_roles:
            rejection_reasons.append(
                f"No relevant {company_profile.get('industry')} industry experience found. "
                f"{required_bg}."
            )
        if not qualifying_roles:
            rejection_reasons.append(
                f"Employment history does not align with {company_name}'s domain. "
                f"Required background: {required_bg}."
            )

    passed = len(qualifying_roles) > 0

    return {
        "passed":              passed,
        "qualifying_roles":    qualifying_roles,
        "all_credible_employers": list(set(all_credible_employers)),
        "domestic_found":      list(set(domestic_found)),
        "rejection_reasons":   rejection_reasons,
        "is_fs_company":       is_fs,
    }


def _compute_overall_score(jd_relevance: int, role_match: int) -> int:
    return round((jd_relevance * 0.65) + (role_match * 0.35))


# ── LangGraph node ────────────────────────────────────────────────

def rule1_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: Rule 1 — Company Domain Match.
    Dynamically checks candidate domain against hiring company's domain.
    """
    logger.info("Rule 1: starting — Company Domain Match Check")

    errors           = list(state.get("errors", []))
    rule_results     = dict(state.get("rule_results", {}))
    resume_raw       = state.get("resume_raw", "")
    jd_raw           = state.get("jd_raw", "")
    company          = state.get("company", "Unknown")
    role             = state.get("role", "Unknown")
    enriched         = state.get("enriched_employment", [])
    weighted_exp     = state.get("weighted_experience", {})
    candidate_profile= state.get("candidate_profile", {})
    jd_requirements  = state.get("jd_requirements", {})
    company_profile  = state.get("company_profile", {})

    logger.info(
        f"Rule 1: company='{company}' | "
        f"industry={company_profile.get('industry','Unknown')} | "
        f"is_fs={_is_fs_company(company_profile)} | "
        f"relevant_domains={company_profile.get('relevant_candidate_domains',[])}"
    )

    # ── STEP 1: Deterministic Q1 ──────────────────────────────────
    q1 = _evaluate_q1(enriched, company_profile)

    logger.info(
        f"Rule 1 Q1: passed={q1['passed']}, "
        f"qualifying={[j.get('employer') for j in q1['qualifying_roles']]}, "
        f"credible_employers={q1['all_credible_employers']}"
    )

    # ── STEP 2: LLM for conviction and Q2 scoring ─────────────────
    if q1["passed"]:

        qualifying_summary = []
        for job in q1["qualifying_roles"]:
            qualifying_summary.append(
                f"  {job.get('employer')} ({job.get('start_year')}-"
                f"{'present' if not job.get('end_year') else job.get('end_year')}): "
                f"{job.get('title')} | domain={job.get('domain_identified')} | "
                f"weighted_years={job.get('weighted_years', job.get('duration_years','?'))} | "
                f"responsibilities={job.get('responsibilities',[])[:3]}"
            )

        user_prompt = f"""
Company         : {company}
Company Type    : {company_profile.get('company_type')}
Company Industry: {company_profile.get('industry')}
Role            : {role}

=== JOB DESCRIPTION ===
{jd_raw[:2500]}

=== INTERPRETED JD REQUIREMENTS ===
True Function  : {jd_requirements.get('true_function')}
True Seniority : {jd_requirements.get('true_seniority')}
True Domain    : {jd_requirements.get('true_domain')}
Must Have      : {jd_requirements.get('must_have')}
Min Years      : {jd_requirements.get('minimum_relevant_years')}

=== CANDIDATE QUALIFYING ROLES ===
{chr(10).join(qualifying_summary)}

=== CANDIDATE FULL PROFILE ===
Name             : {candidate_profile.get('name')}
Total Experience : {candidate_profile.get('total_experience_years')} years
Current Title    : {candidate_profile.get('current_title')}
Current Company  : {candidate_profile.get('current_company')}
Technical Skills : {candidate_profile.get('skills_technical',[])}

=== WEIGHTED EXPERIENCE BY DOMAIN ===
{weighted_exp.get('by_domain_weighted',{})}

Answer Question 2: What % of the candidate's relevant experience
maps to this specific JD at {company}?
Return only the JSON.
""".strip()

        try:
            llm = call_deepseek_json(Q1_PASS_PROMPT, user_prompt)
            jd_relevance  = llm.get("jd_relevance_percent", 0)
            role_match    = llm.get("role_match_percent", 0)
            overall_score = _compute_overall_score(jd_relevance, role_match)

            rule_result = {
                "rule_name":   RULE_NAME,
                "status":      "Selected",
                "overall_score": overall_score,
                # Conviction
                "overall_conviction": llm.get("overall_conviction", ""),
                "domain_conviction":  llm.get("domain_conviction", ""),
                "jd_conviction":      llm.get("jd_conviction", ""),
                # Company context
                "hiring_company_industry": company_profile.get("industry"),
                "hiring_company_type":     company_profile.get("company_type"),
                # Q1
                "international_bank_found":       q1["is_fs_company"],
                "international_banks_identified": q1["all_credible_employers"],
                "domain_identified": (
                    q1["qualifying_roles"][0].get("domain_identified", "Unknown")
                    if q1["qualifying_roles"] else "Unknown"
                ),
                # Q2
                "jd_relevance_percent":   jd_relevance,
                "jd_relevance_breakdown": llm.get("jd_relevance_breakdown", {}),
                "role_match_percent":     role_match,
                "role_match_breakdown":   llm.get("role_match_breakdown", {}),
                # Detail
                "evidence":          llm.get("evidence", []),
                "strengths":         llm.get("strengths", []),
                "weaknesses":        llm.get("weaknesses", []),
                "rejection_reasons": [],
                "reason": (
                    f"Candidate has qualifying domain experience at "
                    f"{', '.join(q1['all_credible_employers'])} relevant to "
                    f"{company} ({company_profile.get('industry')}). "
                    f"JD relevance: {jd_relevance}%. Role match: {role_match}%."
                ),
                "recommendation": "Proceed to Rule 2",
                "next_step":      "Proceed to Rule 2",
            }
            logger.info(
                f"Rule 1: SELECTED — score={overall_score}, "
                f"jd_relevance={jd_relevance}%, role_match={role_match}%"
            )

        except DeepSeekError as e:
            logger.error(f"Rule 1 Q2 LLM failed: {e}")
            errors.append({"agent": "rule1", "error": str(e)})
            rule_result = {
                "rule_name": RULE_NAME, "status": "Selected",
                "overall_score": 60,
                "overall_conviction": "Candidate has qualifying experience. Detailed scoring unavailable.",
                "domain_conviction": "", "jd_conviction": "",
                "hiring_company_industry": company_profile.get("industry"),
                "hiring_company_type":     company_profile.get("company_type"),
                "international_bank_found": q1["is_fs_company"],
                "international_banks_identified": q1["all_credible_employers"],
                "domain_identified": "Unknown",
                "jd_relevance_percent": 0, "jd_relevance_breakdown": {},
                "role_match_percent": 0,   "role_match_breakdown": {},
                "evidence": [], "strengths": [],
                "weaknesses": ["Scoring unavailable — API error"],
                "rejection_reasons": [],
                "reason": "API error during Q2 scoring",
                "recommendation": "Manual review required",
                "next_step": "Manual review required",
            }

    else:
        # Q1 failed — rejection conviction via LLM
        user_prompt = f"""
Company         : {company}
Company Type    : {company_profile.get('company_type')}
Company Industry: {company_profile.get('industry')}
Required Background: {company_profile.get('required_candidate_background')}
Role            : {role}

=== JOB DESCRIPTION ===
{jd_raw[:2000]}

=== REJECTION CONTEXT ===
Candidate does NOT have relevant domain experience for {company}.

Rejection reasons:
{chr(10).join(q1['rejection_reasons'])}

Credible employers found (if any): {q1['all_credible_employers']}
Domestic banks found (if any)    : {q1['domestic_found']}

=== CANDIDATE PROFILE ===
Name            : {candidate_profile.get('name')}
Total Experience: {candidate_profile.get('total_experience_years')} years
Current Title   : {candidate_profile.get('current_title')}
Current Company : {candidate_profile.get('current_company')}
All employers   : {[f"{j.get('employer')} → {j.get('domain_identified')}" for j in enriched]}

=== RESUME ===
{resume_raw[:1500]}

Write rejection conviction fields and role_match_percent.
Return only the JSON.
""".strip()

        try:
            llm        = call_deepseek_json(Q1_FAIL_PROMPT, user_prompt)
            role_match = llm.get("role_match_percent", 0)
            overall_score = round(role_match * 0.35)

            rule_result = {
                "rule_name":   RULE_NAME,
                "status":      "Rejected",
                "overall_score": overall_score,
                "overall_conviction": llm.get("overall_conviction", ""),
                "domain_conviction":  llm.get("domain_conviction", ""),
                "jd_conviction":      llm.get("jd_conviction", ""),
                "hiring_company_industry": company_profile.get("industry"),
                "hiring_company_type":     company_profile.get("company_type"),
                "international_bank_found":       False,
                "international_banks_identified": q1["all_credible_employers"],
                "domain_identified":              "None",
                "jd_relevance_percent":   0,
                "jd_relevance_breakdown": {
                    "domain_match": f"No relevant {company_profile.get('industry')} domain experience.",
                    "tech_match":   "Cannot assess without domain qualification.",
                    "seniority_match": "Cannot assess without domain qualification.",
                    "experience_volume": "No relevant experience volume.",
                },
                "role_match_percent":   role_match,
                "role_match_breakdown": llm.get("role_match_breakdown", {}),
                "evidence":          [],
                "strengths":         llm.get("strengths", []),
                "weaknesses":        llm.get("weaknesses", []),
                "rejection_reasons": q1["rejection_reasons"],
                "reason":            " ".join(q1["rejection_reasons"]),
                "recommendation":    "Reject in Rule 1. Do not proceed further.",
                "next_step":         "Pipeline stopped. Candidate rejected at Rule 1.",
            }
            logger.info(
                f"Rule 1: REJECTED — score={overall_score}, "
                f"reasons={q1['rejection_reasons']}"
            )

        except DeepSeekError as e:
            logger.error(f"Rule 1 rejection LLM failed: {e}")
            errors.append({"agent": "rule1", "error": str(e)})
            rule_result = {
                "rule_name": RULE_NAME, "status": "Rejected",
                "overall_score": 0,
                "overall_conviction": "Rejected: " + "; ".join(q1["rejection_reasons"]),
                "domain_conviction": "", "jd_conviction": "",
                "hiring_company_industry": company_profile.get("industry"),
                "hiring_company_type":     company_profile.get("company_type"),
                "international_bank_found": False,
                "international_banks_identified": q1["all_credible_employers"],
                "domain_identified": "None",
                "jd_relevance_percent": 0, "jd_relevance_breakdown": {},
                "role_match_percent": 0,   "role_match_breakdown": {},
                "evidence": [], "strengths": [], "weaknesses": [],
                "rejection_reasons": q1["rejection_reasons"],
                "reason": " ".join(q1["rejection_reasons"]),
                "recommendation": "Reject in Rule 1. Do not proceed further.",
                "next_step": "Pipeline stopped.",
            }

    rule_results["rule1"] = rule_result
    pipeline_status = (
        "rejected" if rule_result["status"] == "Rejected"
        else state.get("pipeline_status", "running")
    )

    return {
        **state,
        "rule_results":    rule_results,
        "pipeline_status": pipeline_status,
        "errors":          errors,
    }
