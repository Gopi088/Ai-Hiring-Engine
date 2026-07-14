"""
agents/business_domain_agent.py — Business Domain Agent

Responsibilities:
  - For each employer in employment_history, enrich with:
      bank_type, is_international_bank, is_domestic_bank,
      business_domains, domain_identified, products, regulations, client_type
  - Known firms → deterministic lookup (fast, no LLM, reliable)
  - Unknown firms → LLM inference
  - ALWAYS cross-references with candidate's actual responsibilities
    (a DevOps engineer at Goldman ≠ Capital Markets experience)

LangGraph node name: "business_domain"
"""

import logging
from agents.deepseek_client import call_deepseek_json, DeepSeekError
from schemas.pipeline_state import PipelineState
from config import INTERNATIONAL_BANKS, DOMESTIC_BANKS

logger = logging.getLogger(__name__)

# ── Known firm domain lookup (deterministic) ──────────────────────
# Avoids LLM call for well-known firms. Fast and reliable.
KNOWN_FIRM_DOMAINS: dict[str, dict] = {
    "Goldman Sachs":        {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets", "Asset Management"]},
    "JP Morgan":            {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets", "Retail Banking", "Wealth Management"]},
    "JPMorgan":             {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets"]},
    "Morgan Stanley":       {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets", "Wealth Management"]},
    "Deutsche Bank":        {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets", "Transaction Banking", "Retail Banking"]},
    "Deutsche India":       {"bank_type": "International Investment Bank (India Entity)", "business_domains": ["Transaction Banking", "Global Banking", "Capital Markets"]},
    "Deutsche India Private Limited": {"bank_type": "International Investment Bank (India Entity)", "business_domains": ["Transaction Banking", "Global Banking", "Capital Markets"]},
    "Barclays":             {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets", "Retail Banking"]},
    "Barclays Capital":     {"bank_type": "International Investment Bank", "business_domains": ["Capital Markets", "Investment Banking"]},
    "UBS":                  {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets", "Wealth Management"]},
    "Credit Suisse":        {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets", "Wealth Management"]},
    "Citi":                 {"bank_type": "International Investment Bank", "business_domains": ["Capital Markets", "Investment Banking", "Retail Banking", "Transaction Banking"]},
    "Citibank":             {"bank_type": "International Investment Bank", "business_domains": ["Capital Markets", "Retail Banking", "Transaction Banking"]},
    "HSBC":                 {"bank_type": "Global Universal Bank",         "business_domains": ["Retail Banking", "Global Banking", "Capital Markets", "Transaction Banking"]},
    "Standard Chartered":   {"bank_type": "Global Universal Bank",         "business_domains": ["Retail Banking", "Transaction Banking", "Global Banking", "Cash Management"]},
    "Standard Chartered Bank": {"bank_type": "Global Universal Bank",      "business_domains": ["Transaction Banking", "Global Banking", "Cash Management", "Retail Banking"]},
    "Standard Chartered Bank (ATCPL)": {"bank_type": "Global Universal Bank", "business_domains": ["Transaction Banking", "Global Banking", "Cash Management"]},
    "BNY Mellon":           {"bank_type": "Global Custodian",              "business_domains": ["Asset Servicing", "Capital Markets", "Wealth Management"]},
    "State Street":         {"bank_type": "Global Custodian",              "business_domains": ["Asset Servicing", "Capital Markets"]},
    "Lloyds":               {"bank_type": "International Commercial Bank",  "business_domains": ["Retail Banking", "Commercial Banking", "Risk & Regulatory"]},
    "Lloyds Banking Group": {"bank_type": "International Commercial Bank",  "business_domains": ["Retail Banking", "Commercial Banking", "Risk & Regulatory"]},
    "NatWest":              {"bank_type": "International Commercial Bank",  "business_domains": ["Retail Banking", "Commercial Banking"]},
    "Nomura":               {"bank_type": "International Investment Bank", "business_domains": ["Investment Banking", "Capital Markets"]},
    "Societe Generale":     {"bank_type": "International Investment Bank", "business_domains": ["Capital Markets", "Investment Banking"]},
    "BNP Paribas":          {"bank_type": "International Investment Bank", "business_domains": ["Capital Markets", "Investment Banking", "Retail Banking"]},
    "Murex":                {"bank_type": "Capital Markets FinTech",        "business_domains": ["Capital Markets"]},
    "Calypso":              {"bank_type": "Capital Markets FinTech",        "business_domains": ["Capital Markets"]},
    "Fidessa":              {"bank_type": "Capital Markets FinTech",        "business_domains": ["Capital Markets"]},
    "Bloomberg":            {"bank_type": "Financial Data Platform",        "business_domains": ["Capital Markets", "Wealth Management"]},
    "Capco":                {"bank_type": "Financial Services Consultancy", "business_domains": ["Capital Markets", "Investment Banking", "Wealth Management", "Risk & Regulatory"]},
    "Accenture":            {"bank_type": "Global Consultancy",             "business_domains": ["Capital Markets", "Investment Banking", "Retail Banking", "Risk & Regulatory"]},
    "Deloitte":             {"bank_type": "Global Consultancy",             "business_domains": ["Risk & Regulatory", "Capital Markets", "Investment Banking"]},
    "Julius Baer":          {"bank_type": "Private Bank",                   "business_domains": ["Wealth Management"]},
    "Pictet":               {"bank_type": "Private Bank",                   "business_domains": ["Wealth Management", "Asset Management"]},
}

# ── LLM prompt for unknown firms ──────────────────────────────────
DOMAIN_ENRICH_PROMPT = """
You are a financial services industry expert.

Given a company name, the candidate's role title, and their responsibilities
at that company, determine:

1. What type of firm is this?
2. What financial domains does this firm operate in?
3. Based on the candidate's ACTUAL RESPONSIBILITIES (not just the firm's domain),
   which financial domain did this candidate work in?

CRITICAL: Score domain based on WHAT the candidate worked on, not WHERE.
A DevOps engineer at Goldman Sachs has no Capital Markets domain experience.
A data engineer building trade pipelines at a startup → Capital Markets relevant.

Domain options for domain_identified:
  Capital Markets, Investment Banking, Wealth Management,
  Risk & Regulatory, Retail Banking, Transaction Banking,
  General Technology, Infrastructure, HR/Operations, Unknown

Return ONLY valid JSON:
{
  "bank_type": "string",
  "is_international_bank": <true|false>,
  "is_domestic_bank": <true|false>,
  "business_domains": ["string", ...],
  "domain_identified": "string",
  "products": ["string", ...],
  "regulations": ["string", ...],
  "client_type": "string",
  "reasoning": "1-2 sentences explaining domain_identified"
}
""".strip()


def _lookup_known_firm(employer: str) -> dict | None:
    """
    Deterministic lookup for known firms.
    Returns domain info or None if firm is not in the known list.
    """
    # Exact match first
    if employer in KNOWN_FIRM_DOMAINS:
        return KNOWN_FIRM_DOMAINS[employer]
    # Partial match (handles "Goldman Sachs IBD", "JP Morgan Markets" etc.)
    employer_lower = employer.lower()
    for known, info in KNOWN_FIRM_DOMAINS.items():
        if known.lower() in employer_lower:
            return info
    return None


def _is_international_bank_deterministic(employer: str) -> bool:
    """Check against the INTERNATIONAL_BANKS config list."""
    employer_lower = employer.lower()
    for bank in INTERNATIONAL_BANKS:
        if bank.lower() in employer_lower:
            return True
    return False


def _is_domestic_bank_deterministic(employer: str) -> bool:
    """Check against the DOMESTIC_BANKS config list."""
    employer_lower = employer.lower()
    for bank in DOMESTIC_BANKS:
        if bank.lower() in employer_lower:
            return True
    return False


def _infer_domain_from_responsibilities(
    firm_domains: list[str],
    responsibilities: list[str],
    technologies: list[str],
) -> str:
    """
    Deterministic heuristic: given a firm's domains and the candidate's
    responsibilities, return the most likely domain the candidate worked in.
    Used as a fast path before LLM enrichment.
    """
    resp_text = " ".join(responsibilities + technologies).lower()

    cm_signals = [
        "trade", "trading", "fix protocol", "oms", "ems", "settlement",
        "clearing", "derivatives", "equities", "fixed income", "fx trading",
        "risk engine", "p&l", "mark-to-market", "murex", "calypso",
        "bloomberg", "mifid", "emir", "market data", "reference data",
    ]
    ib_signals = [
        "m&a", "merger", "acquisition", "ipo", "ecm", "dcm", "syndication",
        "pitch book", "deal management", "mandate", "tombstone", "leveraged",
    ]
    wm_signals = [
        "portfolio management", "aum", "hnw", "uhnw", "private banking",
        "wealth", "discretionary", "rebalancing", "advisory mandate",
    ]
    # Transaction Banking / Cash Management signals
    txn_signals = [
        "swift", "h2h", "host-to-host", "cash management", "cms",
        "transaction banking", "payment implementation", "cash pool",
        "cashpool", "paynow", "iso 20022", "sftp", "h2h payment",
        "virtual payment", "corporate banking", "trade solution",
        "collection", "cross-border payment", "payment migration",
        "implementation manager", "client implementation",
        "cash management services", "payment solution",
    ]
    risk_signals = [
        "ifrs9", "ifrs 9", "cecl", "basel", "credit risk", "ecl",
        "regulatory reporting", "rbi", "fatca", "aml", "kyc",
    ]
    global_signals = [
        "global banking", "correspondent banking", "cross-border",
        "multi-currency", "global treasury", "nostro", "vostro",
        "international banking", "apac", "asia-pacific",
    ]

    if any(s in resp_text for s in txn_signals):
        return "Transaction Banking"
    if any(s in resp_text for s in cm_signals):
        return "Capital Markets"
    if any(s in resp_text for s in ib_signals):
        return "Investment Banking"
    if any(s in resp_text for s in wm_signals):
        return "Wealth Management"
    if any(s in resp_text for s in global_signals):
        return "Global Banking"
    if any(s in resp_text for s in risk_signals):
        return "Risk & Regulatory"

    # Fall back to first firm domain if heuristics don't match
    return firm_domains[0] if firm_domains else "Unknown"


def _enrich_single_job(job: dict) -> dict:
    """
    Enrich one employment entry with business domain information.
    Uses deterministic lookup first, LLM only for unknown firms.
    """
    employer        = job.get("employer", "Unknown")
    title           = job.get("title", "")
    responsibilities= job.get("responsibilities", [])
    technologies    = job.get("technologies", [])

    is_intl     = _is_international_bank_deterministic(employer)
    is_domestic = _is_domestic_bank_deterministic(employer)
    firm_info   = _lookup_known_firm(employer)

    if firm_info:
        # Deterministic path — known firm
        logger.debug(f"Business Domain: known firm lookup for '{employer}'")
        firm_domains    = firm_info.get("business_domains", [])
        bank_type       = firm_info.get("bank_type", "Unknown")
        # Still determine candidate's specific domain from responsibilities
        domain_identified = _infer_domain_from_responsibilities(
            firm_domains, responsibilities, technologies
        )
        enriched = {
            **job,
            "employer_type":        bank_type,
            "is_international_bank": is_intl,
            "is_domestic_bank":     is_domestic,
            "business_domains":     firm_domains,
            "domain_identified":    domain_identified,
            "bank_type":            bank_type,
            "products":             [],
            "regulations":          [],
            "client_type":          "Institutional",
            "recency_weight":       1.0,   # set by Experience Weight Agent
        }
    else:
        # LLM path — unknown firm
        logger.debug(f"Business Domain: LLM inference for unknown firm '{employer}'")
        user_prompt = f"""
Company   : {employer}
Title     : {title}
Responsibilities : {responsibilities[:5]}
Technologies     : {technologies[:10]}

Enrich this employment entry with domain information.
Return only the JSON.
""".strip()
        try:
            result = call_deepseek_json(DOMAIN_ENRICH_PROMPT, user_prompt)
            enriched = {
                **job,
                "employer_type":         result.get("bank_type", "Unknown"),
                "is_international_bank": result.get("is_international_bank", is_intl),
                "is_domestic_bank":      result.get("is_domestic_bank", is_domestic),
                "business_domains":      result.get("business_domains", []),
                "domain_identified":     result.get("domain_identified", "Unknown"),
                "bank_type":             result.get("bank_type", "Unknown"),
                "products":              result.get("products", []),
                "regulations":           result.get("regulations", []),
                "client_type":           result.get("client_type", "Unknown"),
                "recency_weight":        1.0,
            }
        except DeepSeekError as e:
            logger.warning(f"Business Domain LLM failed for '{employer}': {e}")
            enriched = {
                **job,
                "employer_type":        "Unknown",
                "is_international_bank": is_intl,
                "is_domestic_bank":     is_domestic,
                "business_domains":     [],
                "domain_identified":    "Unknown",
                "bank_type":            "Unknown",
                "products":             [],
                "regulations":          [],
                "client_type":          "Unknown",
                "recency_weight":       1.0,
            }

    return enriched


def business_domain_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: Business Domain Agent.
    Enriches every employment entry with domain context.
    """
    logger.info("Business Domain Agent: starting")
    errors = list(state.get("errors", []))

    employment_history = (
        state.get("candidate_profile", {}).get("employment_history", [])
    )

    if not employment_history:
        logger.warning("Business Domain Agent: no employment history found")
        return {**state, "enriched_employment": [], "errors": errors}

    enriched = []
    for job in employment_history:
        try:
            enriched.append(_enrich_single_job(job))
        except Exception as e:
            logger.error(
                f"Business Domain Agent: error enriching {job.get('employer')}: {e}"
            )
            errors.append({
                "agent":    "business_domain",
                "employer": job.get("employer"),
                "error":    str(e),
            })
            enriched.append({**job, "domain_identified": "Unknown"})

    logger.info(
        f"Business Domain Agent: enriched {len(enriched)} roles — "
        f"domains: {list(set(j.get('domain_identified','?') for j in enriched))}"
    )

    return {
        **state,
        "enriched_employment": enriched,
        "errors":              errors,
    }
