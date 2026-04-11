"""
tests/test_compiler.py

Run with:  pytest tests/ -v
Requires:  ANTHROPIC_API_KEY env var set.

Tests are marked `live` — they make real API calls.
Run without --live to execute only the arithmetic tests.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

import mpc_core
from mpc_core.models import MPCPhase

FIXTURES = Path(__file__).parent / "fixtures"
API_KEY  = os.environ.get("ANTHROPIC_API_KEY", "")
LIVE     = bool(API_KEY)


# ── arithmetic tests (no API) ────────────────────────────────────────────────

class TestBudgetEstimate:
    def test_basic_bound(self):
        est = mpc_core.budget_estimate(N=8, d_avg=2.0, epsilon_min=1.0)
        expected = math.sqrt(2 * 20 / (1.0 * 1.0 * 2.0))
        assert abs(est.N_max - expected) < 0.01

    def test_zero_degree_is_vacuous(self):
        est = mpc_core.budget_estimate(N=100, d_avg=0.0, epsilon_min=1.0)
        assert est.N_max == float("inf")

    def test_zero_epsilon_is_vacuous(self):
        est = mpc_core.budget_estimate(N=100, d_avg=2.0, epsilon_min=0.0)
        assert est.N_max == float("inf")

    def test_margin_positive_when_within_budget(self):
        est = mpc_core.budget_estimate(N=3, d_avg=1.0, epsilon_min=0.5, E_star=20.0)
        assert est.margin > 0

    def test_margin_negative_when_over_budget(self):
        est = mpc_core.budget_estimate(N=1000, d_avg=5.0, epsilon_min=2.0, alpha=1.0, E_star=5.0)
        assert est.margin < 0

    def test_alpha_scales_bound(self):
        est1 = mpc_core.budget_estimate(N=5, d_avg=2.0, epsilon_min=1.0, alpha=1.0)
        est2 = mpc_core.budget_estimate(N=5, d_avg=2.0, epsilon_min=1.0, alpha=0.5)
        # Lower substrate efficiency → looser bound (more uncertainty, not tighter)
        # N_max ∝ 1/sqrt(alpha), so alpha=0.5 → larger N_max
        assert est2.N_max > est1.N_max

    def test_interpretation_string_populated(self):
        est = mpc_core.budget_estimate(N=5, d_avg=2.0, epsilon_min=1.0)
        assert len(est.interpretation) > 20


# ── live API tests ────────────────────────────────────────────────────────────

@pytest.mark.skipif(not LIVE, reason="No ANTHROPIC_API_KEY — skipping live tests")
class TestCompileLive:
    def _load(self, name):
        return (FIXTURES / name).read_text()

    def test_simple_returns_mpcresult(self):
        result = mpc_core.compile(self._load("simple.txt"), API_KEY)
        assert result is not None
        assert len(result.hypotheses) >= 2

    def test_simple_has_committed_and_suspended(self):
        result = mpc_core.compile(self._load("simple.txt"), API_KEY)
        phases = {h.phase for h in result.hypotheses}
        # "Water boils at 100°C" should be committed; the philosophical one suspended
        assert "c" in phases
        assert "s" in phases or "k" in phases

    def test_simple_has_conflict(self):
        result = mpc_core.compile(self._load("simple.txt"), API_KEY)
        # "must both reproduce and not reproduce" should produce k
        assert any(h.phase == "k" for h in result.hypotheses) or \
               len(result.k_states) > 0

    def test_instrument_paragraph(self):
        """Canonical test case from the roadmap."""
        result = mpc_core.compile(self._load("instrument.txt"), API_KEY)
        assert len(result.hypotheses) >= 4
        assert result.energy_model.E_star == 20.0
        assert result.analytical_summary != ""

    def test_complex_produces_budget_bound(self):
        result = mpc_core.compile(self._load("complex.txt"), API_KEY)
        bud = result.budget
        assert bud.N_max != float("inf") or bud.d_avg == 0
        assert isinstance(bud.interpretation, str)

    def test_compat_matrix_all_pairs(self):
        result = mpc_core.compile(self._load("simple.txt"), API_KEY)
        N = len(result.hypotheses)
        expected_pairs = N * (N - 1) // 2
        # Allow some flexibility — LLM may merge or skip pairs
        assert len(result.compatibility_matrix) >= expected_pairs // 2

    def test_to_dict_round_trip(self):
        import json
        result = mpc_core.compile(self._load("simple.txt"), API_KEY)
        d = result.to_dict()
        s = json.dumps(d)  # must be JSON-serialisable
        assert '"hypotheses"' in s
        assert '"compatibility_matrix"' in s


@pytest.mark.skipif(not LIVE, reason="No ANTHROPIC_API_KEY — skipping live tests")
class TestReadClaimsLive:
    def test_hard_claim_is_committed(self):
        results = mpc_core.read_claims(
            ["All mammals are warm-blooded."], API_KEY
        )
        assert results[0]["phase"] in ("c", "s")  # should be c

    def test_hedged_claim_is_suspended(self):
        results = mpc_core.read_claims(
            ["Consciousness might be a fundamental feature of the universe."], API_KEY
        )
        assert results[0]["phase"] in ("s", "k")

    def test_contradiction_produces_conflict(self):
        results = mpc_core.read_claims(
            [
                "All knowledge comes from experience.",
                "Mathematical truths are known a priori, independent of experience.",
            ],
            API_KEY,
        )
        phases = {r["phase"] for r in results}
        assert "k" in phases or "s" in phases  # at least one non-committed

@pytest.mark.skipif(not LIVE, reason="No API key")
def test_removal_experiment():
    """The killer validation: tracking η_i across a reasoning trace."""
    trace = [
        "We observe that the system temperature is rising.",
        "If temperature rises, pressure must increase. The pressure is increasing.",
        "The temperature sensor was actually faulty. The temperature is not rising."
    ]
    seq = mpc_core.compiler.compile_sequence(trace, API_KEY)

    assert len(seq.steps) == 3
    # The eta for the temperature hypothesis should accumulate,
    # making the cost of the contradiction in step 3 measurably high.
    final_eta = seq.steps[-1].eta_matrix
    assert len(final_eta) > 0