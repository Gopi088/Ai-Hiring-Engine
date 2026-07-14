"""
tests/test_experience_weight.py

Unit tests for the Experience Weight Agent.
Fully deterministic — no API calls, no mocking needed.
Run with: pytest tests/test_experience_weight.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from agents.experience_weight_agent import (
    _get_recency_weight,
    _apply_weights,
    experience_weight_node,
)


class TestRecencyWeight:

    def test_current_role_weight(self):
        """Current role (end_year=None) must be 1.00."""
        assert _get_recency_weight(None) == 1.00

    def test_one_year_ago(self):
        from datetime import datetime
        current_year = datetime.now().year
        assert _get_recency_weight(current_year - 1) == 0.95

    def test_two_years_ago(self):
        from datetime import datetime
        current_year = datetime.now().year
        assert _get_recency_weight(current_year - 2) == 0.90

    def test_five_years_ago(self):
        from datetime import datetime
        current_year = datetime.now().year
        assert _get_recency_weight(current_year - 5) == 0.70

    def test_eight_years_ago(self):
        from datetime import datetime
        current_year = datetime.now().year
        assert _get_recency_weight(current_year - 8) == 0.40

    def test_very_old_experience_hits_floor(self):
        """Experience from 20 years ago should hit RECENCY_FLOOR."""
        from config import RECENCY_FLOOR
        weight = _get_recency_weight(2000)
        assert weight <= RECENCY_FLOOR + 0.01

    def test_weight_never_exceeds_one(self):
        """No weight should ever exceed 1.0."""
        from datetime import datetime
        for years_ago in range(0, 15):
            year = datetime.now().year - years_ago
            assert _get_recency_weight(year) <= 1.00

    def test_weight_always_positive(self):
        """Weights must always be positive."""
        from datetime import datetime
        for years_ago in range(0, 20):
            year = datetime.now().year - years_ago
            assert _get_recency_weight(year) > 0


class TestApplyWeights:

    def _make_job(self, employer, domain, duration, end_year):
        return {
            "employer": employer,
            "title": "Engineer",
            "start_year": (end_year - int(duration)) if end_year else 2020,
            "end_year": end_year,
            "duration_years": duration,
            "domain_identified": domain,
            "responsibilities": [],
            "technologies": [],
            "is_international_bank": True,
            "is_domestic_bank": False,
        }

    def test_current_role_full_weight(self):
        """Current role gets full weight — weighted_years == duration."""
        jobs = [self._make_job("Goldman Sachs", "Capital Markets", 3.0, None)]
        updated, summary = _apply_weights(jobs)
        assert updated[0]["recency_weight"] == 1.00
        assert updated[0]["weighted_years"] == 3.0

    def test_old_role_reduced_weight(self):
        """Old role gets reduced weight — weighted_years < duration."""
        from datetime import datetime
        year_8_ago = datetime.now().year - 8
        jobs = [self._make_job("Deutsche Bank", "Capital Markets", 5.0, year_8_ago)]
        updated, summary = _apply_weights(jobs)
        assert updated[0]["weighted_years"] < 5.0
        assert updated[0]["recency_weight"] == 0.40

    def test_domain_aggregation(self):
        """Multiple roles in same domain should aggregate correctly."""
        from datetime import datetime
        jobs = [
            self._make_job("Goldman Sachs", "Capital Markets", 3.0, None),
            self._make_job("Deutsche Bank", "Capital Markets", 2.0, datetime.now().year - 1),
        ]
        _, summary = _apply_weights(jobs)
        cm_weighted = summary["by_domain_weighted"].get("Capital Markets", 0)
        # Goldman (current, weight=1.0): 3.0 * 1.0 = 3.0
        # Deutsche (1yr ago, weight=0.95): 2.0 * 0.95 = 1.9
        assert cm_weighted == pytest.approx(4.9, abs=0.1)

    def test_different_domains_separated(self):
        """Different domains must be tracked separately."""
        jobs = [
            self._make_job("UBS", "Wealth Management", 3.0, None),
            self._make_job("Goldman", "Capital Markets", 2.0, None),
        ]
        _, summary = _apply_weights(jobs)
        assert "Wealth Management" in summary["by_domain_weighted"]
        assert "Capital Markets" in summary["by_domain_weighted"]


class TestExperienceWeightNode:

    def test_empty_employment(self):
        """Empty employment history should not crash."""
        state = {"enriched_employment": [], "errors": []}
        result = experience_weight_node(state)
        assert result["weighted_experience"]["by_domain_weighted"] == {}

    def test_node_writes_to_state(self):
        """Node must write weighted_experience to state."""
        state = {
            "enriched_employment": [{
                "employer": "Goldman Sachs",
                "title": "Data Engineer",
                "start_year": 2020,
                "end_year": None,
                "duration_years": 4.0,
                "domain_identified": "Capital Markets",
                "responsibilities": [],
                "technologies": [],
                "is_international_bank": True,
                "is_domestic_bank": False,
            }],
            "errors": [],
        }
        result = experience_weight_node(state)
        assert "weighted_experience" in result
        assert "Capital Markets" in result["weighted_experience"]["by_domain_weighted"]
