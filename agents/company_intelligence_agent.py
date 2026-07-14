"""
agents/company_intelligence_agent.py — Company Intelligence Agent

THE PROBLEM THIS SOLVES:
  The system was hardcoded to always check for "banking domain experience".
  But the hiring company drives what domain experience is required.

  Capco     → Financial Services Consultancy → needs banking/FS domain
  BMW       → Automobile Manufacturer        → needs automotive domain
  Apollo    → Healthcare                     → needs healthcare domain
  Amazon    → E-commerce / Cloud             → needs tech/retail domain
  Infosys   → IT Services                    → depends on the JD context
  McKinsey  → Management Consulting          → depends on the practice

This agent runs FIRST and answers:
  1. What industry/domain does the hiring company operate in?
  2. What kind of candidate background do they typically need?
  3. What are the required institution types for this role?
  4. What domains in a candidate's background are relevant?

Output is used by Rule 1 to dynamically check the RIGHT domain
instead of always checking for "banking".

LangGraph node name: "company_intelligence"
"""

import logging
from agents.deepseek_client import call_deepseek_json, DeepSeekError
from schemas.pipeline_state import PipelineState

logger = logging.getLogger(__name__)

# ── Known company profiles (deterministic lookup — no LLM) ────────
# For well-known companies, we know their domain without asking LLM.
KNOWN_COMPANY_PROFILES: dict[str, dict] = {

    # ── Financial Services Consultancies ─────────────────────────
    "capco": {
        "company_type":          "Financial Services Consultancy",
        "industry":              "Financial Services",
        "sub_domains":           ["Capital Markets", "Investment Banking", "Wealth Management", "Transaction Banking", "Risk & Regulatory", "Retail Banking"],
        "required_candidate_background": "Financial services domain experience at international banks or FS firms",
        "required_institution_types":    ["International Bank", "Financial Services Firm", "FinTech", "Financial Consultancy"],
        "relevant_candidate_domains":    ["Capital Markets", "Investment Banking", "Wealth Management", "Transaction Banking", "Global Banking", "Risk & Regulatory", "Retail Banking", "Commercial Banking", "Cash Management"],
        "irrelevant_domains":            ["E-commerce", "Healthcare", "Automobile", "Manufacturing", "Telecom"],
    },
    "accenture": {
        "company_type":          "Global Consultancy",
        "industry":              "Professional Services",
        "sub_domains":           ["Financial Services", "Healthcare", "Technology", "Manufacturing", "Retail"],
        "required_candidate_background": "Domain expertise matching the specific practice area in the JD",
        "required_institution_types":    ["Any relevant industry firm"],
        "relevant_candidate_domains":    ["Capital Markets", "Investment Banking", "Healthcare", "Retail", "Manufacturing"],
        "irrelevant_domains":            [],
    },
    "deloitte": {
        "company_type":          "Global Consultancy",
        "industry":              "Professional Services",
        "sub_domains":           ["Financial Services", "Healthcare", "Technology", "Risk Advisory"],
        "required_candidate_background": "Domain expertise matching the specific practice in the JD",
        "required_institution_types":    ["Any relevant industry firm"],
        "relevant_candidate_domains":    ["Capital Markets", "Risk & Regulatory", "Investment Banking", "Healthcare"],
        "irrelevant_domains":            [],
    },
    "mckinsey": {
        "company_type":          "Management Consultancy",
        "industry":              "Professional Services",
        "sub_domains":           ["Financial Services", "Healthcare", "Technology", "Retail"],
        "required_candidate_background": "Domain expertise matching the practice and JD",
        "required_institution_types":    ["Any relevant industry firm"],
        "relevant_candidate_domains":    ["Capital Markets", "Investment Banking", "Healthcare", "Retail"],
        "irrelevant_domains":            [],
    },
    "oliver wyman": {
        "company_type":          "Financial Services Consultancy",
        "industry":              "Financial Services",
        "sub_domains":           ["Capital Markets", "Risk", "Insurance", "Retail Banking"],
        "required_candidate_background": "Financial services background",
        "required_institution_types":    ["International Bank", "Insurance Firm", "Financial Services Firm"],
        "relevant_candidate_domains":    ["Capital Markets", "Investment Banking", "Risk & Regulatory", "Retail Banking"],
        "irrelevant_domains":            ["E-commerce", "Healthcare", "Automobile"],
    },

    # ── Banks ─────────────────────────────────────────────────────
    "goldman sachs": {
        "company_type":          "International Investment Bank",
        "industry":              "Financial Services",
        "sub_domains":           ["Investment Banking", "Capital Markets", "Wealth Management", "Asset Management"],
        "required_candidate_background": "Investment banking or capital markets experience",
        "required_institution_types":    ["International Bank", "Financial Services Firm"],
        "relevant_candidate_domains":    ["Capital Markets", "Investment Banking", "Wealth Management", "Risk & Regulatory"],
        "irrelevant_domains":            ["E-commerce", "Healthcare", "Automobile"],
    },
    "jp morgan": {
        "company_type":          "International Investment Bank",
        "industry":              "Financial Services",
        "sub_domains":           ["Investment Banking", "Capital Markets", "Retail Banking", "Transaction Banking"],
        "required_candidate_background": "Banking or financial services experience",
        "required_institution_types":    ["International Bank", "Financial Services Firm"],
        "relevant_candidate_domains":    ["Capital Markets", "Investment Banking", "Transaction Banking", "Retail Banking"],
        "irrelevant_domains":            ["E-commerce", "Healthcare", "Automobile"],
    },
    "hsbc": {
        "company_type":          "Global Universal Bank",
        "industry":              "Financial Services",
        "sub_domains":           ["Retail Banking", "Transaction Banking", "Global Banking", "Capital Markets"],
        "required_candidate_background": "Banking experience at international or commercial banks",
        "required_institution_types":    ["International Bank", "Commercial Bank"],
        "relevant_candidate_domains":    ["Retail Banking", "Transaction Banking", "Global Banking", "Capital Markets", "Risk & Regulatory"],
        "irrelevant_domains":            ["E-commerce", "Healthcare", "Automobile"],
    },
    "standard chartered": {
        "company_type":          "Global Universal Bank",
        "industry":              "Financial Services",
        "sub_domains":           ["Transaction Banking", "Retail Banking", "Global Banking", "Cash Management"],
        "required_candidate_background": "Banking or transaction banking experience",
        "required_institution_types":    ["International Bank"],
        "relevant_candidate_domains":    ["Transaction Banking", "Global Banking", "Cash Management", "Retail Banking", "Capital Markets"],
        "irrelevant_domains":            ["E-commerce", "Healthcare", "Automobile"],
    },

    # ── Automobile ────────────────────────────────────────────────
    "bmw": {
        "company_type":          "Automobile Manufacturer",
        "industry":              "Automobile",
        "sub_domains":           ["Vehicle Engineering", "Connected Cars", "Manufacturing", "Mobility Services"],
        "required_candidate_background": "Automotive industry experience or embedded systems",
        "required_institution_types":    ["Automobile OEM", "Automotive Supplier", "Mobility Tech Firm"],
        "relevant_candidate_domains":    ["Automobile", "Manufacturing", "Embedded Systems", "IoT", "Mobility"],
        "irrelevant_domains":            ["Investment Banking", "Capital Markets", "Healthcare"],
    },
    "mercedes": {
        "company_type":          "Automobile Manufacturer",
        "industry":              "Automobile",
        "sub_domains":           ["Vehicle Engineering", "Luxury Automotive", "Connected Cars"],
        "required_candidate_background": "Automotive industry experience",
        "required_institution_types":    ["Automobile OEM", "Automotive Supplier"],
        "relevant_candidate_domains":    ["Automobile", "Manufacturing", "Embedded Systems"],
        "irrelevant_domains":            ["Investment Banking", "Capital Markets", "Healthcare"],
    },
    "toyota": {
        "company_type":          "Automobile Manufacturer",
        "industry":              "Automobile",
        "sub_domains":           ["Vehicle Engineering", "Manufacturing", "Supply Chain"],
        "required_candidate_background": "Automotive or manufacturing experience",
        "required_institution_types":    ["Automobile OEM", "Manufacturing Firm"],
        "relevant_candidate_domains":    ["Automobile", "Manufacturing", "Supply Chain"],
        "irrelevant_domains":            ["Investment Banking", "Capital Markets"],
    },
    "tesla": {
        "company_type":          "Electric Vehicle / Technology Company",
        "industry":              "Automobile / Technology",
        "sub_domains":           ["EV Technology", "Energy", "Autonomous Driving", "Manufacturing"],
        "required_candidate_background": "EV, software, or automotive engineering experience",
        "required_institution_types":    ["EV Firm", "Automobile OEM", "Tech Company"],
        "relevant_candidate_domains":    ["Automobile", "EV Technology", "Software Engineering", "IoT"],
        "irrelevant_domains":            ["Investment Banking", "Healthcare"],
    },

    # ── Healthcare ────────────────────────────────────────────────
    "apollo hospitals": {
        "company_type":          "Healthcare Provider",
        "industry":              "Healthcare",
        "sub_domains":           ["Hospital Operations", "Healthcare IT", "Patient Management"],
        "required_candidate_background": "Healthcare or hospital IT experience",
        "required_institution_types":    ["Hospital", "Healthcare IT Firm", "Pharma"],
        "relevant_candidate_domains":    ["Healthcare", "Hospital IT", "EHR", "Pharma"],
        "irrelevant_domains":            ["Investment Banking", "Capital Markets", "Automobile"],
    },
    "pfizer": {
        "company_type":          "Pharmaceutical Company",
        "industry":              "Pharma / Healthcare",
        "sub_domains":           ["Drug Development", "Clinical Trials", "Manufacturing", "Regulatory"],
        "required_candidate_background": "Pharma or life sciences experience",
        "required_institution_types":    ["Pharma Firm", "Biotech", "Healthcare"],
        "relevant_candidate_domains":    ["Pharma", "Healthcare", "Clinical", "Regulatory"],
        "irrelevant_domains":            ["Investment Banking", "Capital Markets"],
    },

    # ── Technology ────────────────────────────────────────────────
    "amazon": {
        "company_type":          "E-commerce / Cloud Technology",
        "industry":              "Technology / E-commerce",
        "sub_domains":           ["E-commerce", "Cloud (AWS)", "Logistics", "Retail Tech"],
        "required_candidate_background": "Tech engineering or e-commerce experience",
        "required_institution_types":    ["Tech Company", "E-commerce Firm", "Cloud Provider"],
        "relevant_candidate_domains":    ["E-commerce", "Cloud", "Logistics", "Retail Tech", "Software Engineering"],
        "irrelevant_domains":            ["Investment Banking", "Capital Markets", "Healthcare"],
    },
    "google": {
        "company_type":          "Technology Company",
        "industry":              "Technology",
        "sub_domains":           ["Search", "Cloud", "Advertising", "AI/ML", "Mobile"],
        "required_candidate_background": "Software engineering or technology experience",
        "required_institution_types":    ["Tech Company", "Cloud Provider"],
        "relevant_candidate_domains":    ["Software Engineering", "Cloud", "AI/ML", "Data Engineering"],
        "irrelevant_domains":            ["Investment Banking", "Healthcare", "Automobile"],
    },
    "microsoft": {
        "company_type":          "Technology Company",
        "industry":              "Technology",
        "sub_domains":           ["Cloud (Azure)", "Enterprise Software", "AI/ML", "Gaming"],
        "required_candidate_background": "Software engineering or cloud technology experience",
        "required_institution_types":    ["Tech Company", "Cloud Provider"],
        "relevant_candidate_domains":    ["Software Engineering", "Cloud", "AI/ML", "Data Engineering"],
        "irrelevant_domains":            ["Investment Banking", "Healthcare"],
    },

    # ── Telecom ───────────────────────────────────────────────────
    "airtel": {
        "company_type":          "Telecommunications Company",
        "industry":              "Telecom",
        "sub_domains":           ["Mobile Networks", "Broadband", "Enterprise Connectivity"],
        "required_candidate_background": "Telecom or networking experience",
        "required_institution_types":    ["Telecom Firm", "Networking Company"],
        "relevant_candidate_domains":    ["Telecom", "Networking", "Mobile", "Enterprise IT"],
        "irrelevant_domains":            ["Investment Banking", "Capital Markets"],
    },

    # ── E-commerce ────────────────────────────────────────────────
    "flipkart": {
        "company_type":          "E-commerce Company",
        "industry":              "E-commerce / Retail",
        "sub_domains":           ["E-commerce", "Logistics", "Marketplace", "Fintech Payments"],
        "required_candidate_background": "E-commerce or tech experience",
        "required_institution_types":    ["E-commerce Firm", "Tech Company"],
        "relevant_candidate_domains":    ["E-commerce", "Retail Tech", "Logistics", "Software Engineering"],
        "irrelevant_domains":            ["Investment Banking", "Capital Markets"],
    },
}

# ── LLM prompt for unknown companies ─────────────────────────────
COMPANY_INTEL_PROMPT = """
You are a business intelligence specialist.

Given a company name, job role, and job description, determine:
1. What industry does this company operate in?
2. What kind of candidate background do they need for this role?
3. What domains in a candidate's experience are RELEVANT?
4. What domains are IRRELEVANT?

Return ONLY valid JSON:
{
  "company_type": "string (e.g. Financial Services Consultancy, Automobile Manufacturer, Healthcare Provider)",
  "industry": "string (e.g. Financial Services, Automobile, Healthcare, Technology)",
  "sub_domains": ["string", ...],
  "required_candidate_background": "1 sentence describing what background the ideal candidate should have",
  "required_institution_types": ["string", ...],
  "relevant_candidate_domains": ["string", ...],
  "irrelevant_domains": ["string", ...]
}

Be specific. Base your answer on what the company actually does.
Return ONLY the JSON.
""".strip()


def _lookup_company(company_name: str) -> dict | None:
    """
    Deterministic lookup for known companies.
    Case-insensitive, partial match supported.
    """
    name_lower = company_name.lower().strip()

    # Exact match
    if name_lower in KNOWN_COMPANY_PROFILES:
        return KNOWN_COMPANY_PROFILES[name_lower]

    # Partial match
    for known_name, profile in KNOWN_COMPANY_PROFILES.items():
        if known_name in name_lower or name_lower in known_name:
            return profile

    return None


def company_intelligence_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: Company Intelligence Agent.

    Determines what the hiring company does and what candidate
    domain background is required for the role.

    Writes company_profile to state — used by Rule 1 to dynamically
    set the domain requirements instead of hardcoding banking.
    """
    logger.info("Company Intelligence Agent: starting")
    errors  = list(state.get("errors", []))
    company = state.get("company", "Unknown")
    role    = state.get("role", "Unknown")
    jd_raw  = state.get("jd_raw", "")

    company_profile = {}

    # ── Deterministic lookup first ─────────────────────────────
    known = _lookup_company(company)
    if known:
        company_profile = known
        logger.info(
            f"Company Intelligence: known company '{company}' → "
            f"industry={known['industry']}, "
            f"type={known['company_type']}"
        )
    else:
        # ── LLM for unknown companies ──────────────────────────
        logger.info(
            f"Company Intelligence: unknown company '{company}' — using LLM"
        )
        user_prompt = f"""
Company : {company}
Role    : {role}

Job Description (first 1500 chars):
{jd_raw[:1500]}

Determine this company's industry and what candidate background is needed.
Return only the JSON.
""".strip()

        try:
            result = call_deepseek_json(COMPANY_INTEL_PROMPT, user_prompt)
            company_profile = result
            logger.info(
                f"Company Intelligence: LLM identified '{company}' as "
                f"{result.get('industry')} / {result.get('company_type')}"
            )
        except DeepSeekError as e:
            logger.error(f"Company Intelligence LLM failed: {e}")
            errors.append({"agent": "company_intelligence", "error": str(e)})
            # Fallback — generic profile
            company_profile = {
                "company_type":                   "Unknown",
                "industry":                       "Unknown",
                "sub_domains":                    [],
                "required_candidate_background":  "Domain expertise relevant to the role",
                "required_institution_types":     ["Any relevant firm"],
                "relevant_candidate_domains":     [],
                "irrelevant_domains":             [],
            }

    return {
        **state,
        "company_profile": company_profile,
        "errors":          errors,
    }
