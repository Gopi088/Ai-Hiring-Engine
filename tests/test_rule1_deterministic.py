"""
tests/test_rule1_deterministic.py

Unit tests for Rule 1's deterministic Q1 logic.
Now passes company_profile as second argument.
Run: pytest tests/test_rule1_deterministic.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from rules.rule1 import _evaluate_q1, _compute_overall_score
from agents.company_intelligence_agent import _lookup_company, KNOWN_COMPANY_PROFILES

# ── Fixtures ──────────────────────────────────────────────────────

CAPCO_PROFILE  = _lookup_company("Capco")
BMW_PROFILE    = _lookup_company("BMW")
AMAZON_PROFILE = _lookup_company("Amazon")
APOLLO_PROFILE = _lookup_company("Apollo Hospitals")


def _job(employer, domain, is_intl=True, is_domestic=False, duration=3.0, responsibilities=None):
    return {
        "employer":              employer,
        "title":                 "Engineer",
        "domain_identified":     domain,
        "is_international_bank": is_intl,
        "is_domestic_bank":      is_domestic,
        "duration_years":        duration,
        "responsibilities":      responsibilities or [],
        "technologies":          [],
    }


# ── Company Intelligence Tests ────────────────────────────────────

class TestCompanyIntelligence:

    def test_capco_is_fs(self):
        from rules.rule1 import _is_fs_company
        assert _is_fs_company(CAPCO_PROFILE) is True

    def test_bmw_is_not_fs(self):
        from rules.rule1 import _is_fs_company
        assert _is_fs_company(BMW_PROFILE) is False

    def test_amazon_is_not_fs(self):
        from rules.rule1 import _is_fs_company
        assert _is_fs_company(AMAZON_PROFILE) is False

    def test_capco_relevant_domains_include_banking(self):
        domains = [d.lower() for d in CAPCO_PROFILE["relevant_candidate_domains"]]
        assert "capital markets" in domains
        assert "investment banking" in domains
        assert "transaction banking" in domains

    def test_bmw_relevant_domains_include_automobile(self):
        domains = [d.lower() for d in BMW_PROFILE["relevant_candidate_domains"]]
        assert "automobile" in domains

    def test_bmw_irrelevant_domains_include_banking(self):
        irrelevant = [d.lower() for d in BMW_PROFILE["irrelevant_domains"]]
        assert "investment banking" in irrelevant or "capital markets" in irrelevant

    def test_unknown_company_returns_none(self):
        result = _lookup_company("Some Random XYZ Corp")
        assert result is None


# ── Q1 Pass Tests (Capco — FS company) ───────────────────────────

class TestQ1PassFS:

    def test_capital_markets_at_goldman(self):
        result = _evaluate_q1(
            [_job("Goldman Sachs", "Capital Markets", is_intl=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is True
        assert "Goldman Sachs" in result["all_credible_employers"]

    def test_investment_banking_at_jp_morgan(self):
        result = _evaluate_q1(
            [_job("JP Morgan", "Investment Banking", is_intl=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is True

    def test_transaction_banking_at_standard_chartered(self):
        result = _evaluate_q1(
            [_job("Standard Chartered", "Transaction Banking", is_intl=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is True

    def test_deutsche_india_qualifies(self):
        """Deutsche India Private Limited must be recognised as international."""
        result = _evaluate_q1(
            [_job("Deutsche India Private Limited", "Transaction Banking", is_intl=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is True

    def test_kunal_kumar_scenario(self):
        """Standard Chartered + Deutsche India + ICICI — must pass for Capco."""
        jobs = [
            _job("Standard Chartered Bank (ATCPL)", "Transaction Banking", is_intl=True),
            _job("Deutsche India Private Limited",   "Transaction Banking", is_intl=True),
            _job("ICICI Bank Limited",               "Retail Banking",     is_intl=False, is_domestic=True),
        ]
        result = _evaluate_q1(jobs, CAPCO_PROFILE)
        assert result["passed"] is True
        qualifying_names = [j["employer"] for j in result["qualifying_roles"]]
        assert "Standard Chartered Bank (ATCPL)" in qualifying_names
        assert "Deutsche India Private Limited" in qualifying_names
        assert "ICICI Bank Limited" not in qualifying_names

    def test_retail_banking_at_hsbc(self):
        result = _evaluate_q1(
            [_job("HSBC", "Retail Banking", is_intl=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is True

    def test_one_qualifying_among_many(self):
        jobs = [
            _job("Amazon",   "General Technology", is_intl=False, is_domestic=False),
            _job("Kotak",    "Retail Banking",     is_intl=False, is_domestic=True),
            _job("Barclays", "Capital Markets",    is_intl=True),
        ]
        result = _evaluate_q1(jobs, CAPCO_PROFILE)
        assert result["passed"] is True


# ── Q1 Reject Tests (Capco — FS company) ─────────────────────────

class TestQ1RejectFS:

    def test_kotak_only(self):
        result = _evaluate_q1(
            [_job("Kotak Mahindra Bank", "Retail Banking", is_intl=False, is_domestic=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is False
        assert len(result["rejection_reasons"]) > 0

    def test_hdfc_only(self):
        result = _evaluate_q1(
            [_job("HDFC Bank", "Retail Banking", is_intl=False, is_domestic=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is False

    def test_all_domestic_banks(self):
        jobs = [
            _job("Kotak",    "Retail Banking", is_intl=False, is_domestic=True),
            _job("HDFC Bank","Retail Banking", is_intl=False, is_domestic=True),
        ]
        result = _evaluate_q1(jobs, CAPCO_PROFILE)
        assert result["passed"] is False

    def test_devops_at_goldman_rejects(self):
        """Goldman Sachs DevOps (Infrastructure) must not qualify."""
        result = _evaluate_q1(
            [_job("Goldman Sachs", "Infrastructure", is_intl=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is False

    def test_no_employers(self):
        result = _evaluate_q1([], CAPCO_PROFILE)
        assert result["passed"] is False
        assert len(result["rejection_reasons"]) > 0


# ── Cross-Industry Tests ──────────────────────────────────────────

class TestCrossIndustry:

    def test_bmw_hiring_banking_candidate_fails(self):
        """Banking experience is irrelevant for BMW."""
        banking_jobs = [
            _job("Goldman Sachs", "Capital Markets", is_intl=True),
            _job("Deutsche Bank", "Investment Banking", is_intl=True),
        ]
        result = _evaluate_q1(banking_jobs, BMW_PROFILE)
        assert result["passed"] is False

    def test_bmw_hiring_auto_candidate_passes(self):
        """Automotive experience passes for BMW."""
        auto_jobs = [
            _job("Bosch", "Automobile", is_intl=False, is_domestic=False,
                 responsibilities=["vehicle ECU", "CAN bus", "embedded systems"]),
        ]
        result = _evaluate_q1(auto_jobs, BMW_PROFILE)
        assert result["passed"] is True

    def test_capco_hiring_auto_candidate_fails(self):
        """Automotive experience is irrelevant for Capco (FS firm)."""
        auto_jobs = [
            _job("BMW", "Automobile", is_intl=False, is_domestic=False,
                 responsibilities=["vehicle engineering", "car software"]),
        ]
        result = _evaluate_q1(auto_jobs, CAPCO_PROFILE)
        assert result["passed"] is False

    def test_goldman_hiring_banking_candidate_passes(self):
        goldman_profile = _lookup_company("Goldman Sachs")
        jobs = [_job("JP Morgan", "Capital Markets", is_intl=True)]
        result = _evaluate_q1(jobs, goldman_profile)
        assert result["passed"] is True


# ── Score Formula Tests ───────────────────────────────────────────

class TestScoreFormula:

    def test_perfect_score(self):
        assert _compute_overall_score(100, 100) == 100

    def test_zero_relevance(self):
        score = _compute_overall_score(0, 80)
        assert score == round(0 * 0.65 + 80 * 0.35)

    def test_weighting(self):
        score = _compute_overall_score(80, 60)
        assert score == round(80 * 0.65 + 60 * 0.35)

    def test_rejection_score_low(self):
        assert _compute_overall_score(0, 50) < 30


# ── Rejection Reason Tests ────────────────────────────────────────

class TestRejectionReasons:

    def test_domestic_bank_named_in_reason(self):
        result = _evaluate_q1(
            [_job("Kotak Mahindra Bank", "Retail Banking", is_intl=False, is_domestic=True)],
            CAPCO_PROFILE
        )
        combined = " ".join(result["rejection_reasons"]).lower()
        assert "kotak" in combined

    def test_no_reasons_when_passed(self):
        result = _evaluate_q1(
            [_job("Goldman Sachs", "Capital Markets", is_intl=True)],
            CAPCO_PROFILE
        )
        assert result["passed"] is True
        assert result["rejection_reasons"] == []
