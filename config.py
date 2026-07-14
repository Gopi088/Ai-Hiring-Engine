"""
config.py
Central configuration for the AI Hiring Decision Engine.
All thresholds, model settings, institution lists, and pipeline
configuration live here. No hardcoding in agents.
"""

import os

# ── Company / Role (overridable via API) ──────────────────────────
DEFAULT_COMPANY = "Capco"
DEFAULT_ROLE    = "Software Engineer"

# ── DeepSeek API ──────────────────────────────────────────────────
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL   = "deepseek-chat"
DEEPSEEK_TIMEOUT = 60          # seconds per request
DEEPSEEK_RETRIES = 3           # retry attempts on failure
DEEPSEEK_TEMPERATURE = 0.1     # low = consistent, analytical

# ── LangGraph pipeline ────────────────────────────────────────────
RULE_PIPELINE = [
    "rule1",
    # "rule2",
    # "rule3",
]

# ── Decision thresholds (configurable, not hardcoded in agents) ───
THRESHOLDS = {
    "selected":     75,    # overall_score >= 75  → Selected
    "needs_review": 55,    # overall_score 55-74  → Needs Human Review
    # below 55              → Rejected
}

# ── Rule weights for Synthesis Agent ─────────────────────────────
# Must sum to 1.0. Adjust per role type in future.
RULE_WEIGHTS = {
    "rule1": 1.0,   # only rule active; will redistribute when rules added
    # "rule2": 0.25,
    # "rule3": 0.20,
    # "rule4": 0.10,
}

# ── Experience recency decay weights (deterministic, not LLM) ────
# Key = years since role ended, Value = multiplier
RECENCY_WEIGHTS = {
    0:  1.00,   # current role
    1:  0.95,
    2:  0.90,
    3:  0.85,
    4:  0.77,
    5:  0.70,
    6:  0.58,
    7:  0.48,
    8:  0.40,
    9:  0.30,
    10: 0.20,
}
RECENCY_FLOOR = 0.15    # minimum multiplier for very old experience

# ── Known international banks (deterministic lookup — no LLM) ────
INTERNATIONAL_BANKS = {
    # Tier 1 Global Investment Banks
    "Goldman Sachs", "JP Morgan", "JPMorgan", "Morgan Stanley",
    "Deutsche Bank", "Deutsche", "Deutsche India", "Deutsche India Private Limited",
    "Barclays", "Barclays Capital",
    "Credit Suisse", "UBS", "Citi", "Citibank", "Citigroup",
    "Bank of America", "BofA", "Merrill Lynch",
    "Nomura", "Societe Generale", "BNP Paribas",
    "Macquarie", "Jefferies", "Lazard", "Rothschild",
    "Evercore", "Houlihan Lokey",

    # Global Universal / Commercial Banks
    "HSBC", "Standard Chartered", "Standard Chartered Bank",
    "BNY Mellon", "Bank of New York",
    "State Street", "Wells Fargo", "ABN AMRO",
    "ING", "Rabobank", "Santander",
    "Lloyds", "Lloyds Banking Group", "NatWest", "RBS",
    "Commerzbank", "Mizuho", "MUFG", "SMBC",
    "Sumitomo Mitsui", "DBS", "OCBC", "UOB",
    "Northern Trust", "Caceis", "Brown Brothers Harriman", "BBH",

    # FinTech / Platforms serving international banks
    "Murex", "Calypso", "Fidessa", "ION Group", "Finastra",
    "Bloomberg", "Refinitiv", "SimCorp", "FactSet",
    "DTCC", "Euroclear", "Clearstream", "OpenFin",
    "FlexTrade", "Charles River", "SS&C", "FIS", "Temenos",

    # Global Consulting (accepted if candidate worked on FS projects)
    "Capco", "Accenture", "Deloitte", "PwC", "McKinsey",
    "Oliver Wyman", "BCG", "KPMG", "EY",
}

# ── Known domestic/regional banks (deterministic reject for Rule 1)
DOMESTIC_BANKS = {
    # Indian domestic banks
    "Kotak", "Kotak Mahindra", "Kotak Mahindra Bank",
    "HDFC Bank", "HDFC",
    "ICICI Bank", "ICICI",
    "Axis Bank", "Axis",
    "State Bank of India", "SBI",
    "Punjab National Bank", "PNB",
    "Bank of Baroda",
    "Canara Bank",
    "Yes Bank",
    "IndusInd Bank", "IndusInd",
    "Federal Bank",
    "RBL Bank", "RBL",
    "IDFC First Bank", "IDFC",
    "Bandhan Bank",
    "Union Bank",
    "Indian Bank",
    "UCO Bank",
}

# ── Logging ───────────────────────────────────────────────────────
LOG_DIR   = "logs"
LOG_LEVEL = "INFO"

# ── Resume quality checks ─────────────────────────────────────────
RESUME_MIN_WORDS = 150
RESUME_MAX_WORDS = 6000
