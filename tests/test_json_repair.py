"""
tests/test_json_repair.py

Unit tests for mpc_core.json_repair.  No API calls required.

Run:
    pytest tests/test_json_repair.py -v
"""
from __future__ import annotations

import json
import pytest
from mpc_core.json_repair import loads_or_repair


# ── Valid JSON passthrough ────────────────────────────────────────────────────

def test_valid_json_passes_through():
    payload = {
        "hypotheses": [{"id": "H1", "text": "x", "phase": "c",
                         "barrier_height": 1.0, "holding_cost": 0.0,
                         "linguistic_register": "hard", "rationale": "ok"}],
        "compatibility_matrix": [],
        "energy_model": {"total_load": 0.0, "budget_utilization": 0.0,
                          "dominant_phase": "c"},
        "k_states": [],
        "analytical_summary": "Fine.",
    }
    result = loads_or_repair(json.dumps(payload))
    assert result["hypotheses"][0]["id"] == "H1"
    assert "_json_repaired" not in result


def test_fenced_json_is_stripped():
    payload = {"hypotheses": [], "compatibility_matrix": [],
               "energy_model": {}, "k_states": [], "analytical_summary": ""}
    wrapped = "```json\n" + json.dumps(payload) + "\n```"
    result = loads_or_repair(wrapped)
    assert isinstance(result, dict)


# ── Truncated JSON repair ─────────────────────────────────────────────────────

def test_truncated_after_last_hypothesis():
    """Simulates the token-limit cutoff that caused the bug."""
    truncated = '''{
  "hypotheses": [
    {
      "id": "H1",
      "text": "Minimal and free of unnecessary detail.",
      "phase": "c",
      "barrier_height": 4.5,
      "holding_cost": 0.0,
      "linguistic_register": "hard",
      "rationale": "Strong constraint via 'must'."
    },
    {
      "id": "H2",
      "text": "Reveals intricate richness on close inspection.",
      "phase": "c",
      "barrier_height": 3.8,
      "holding_cost": 0.0,
      "linguistic_register": "soft",
      "rationale": "Quali'''  # cut off mid-string

    result = loads_or_repair(truncated)
    assert result["_json_repaired"] is True
    # At minimum H1 should survive
    ids = [h["id"] for h in result.get("hypotheses", [])]
    assert "H1" in ids
    # Required keys present
    assert "compatibility_matrix" in result
    assert "analytical_summary" in result


def test_truncated_mid_compatibility_matrix():
    truncated = '''{
  "hypotheses": [
    {"id": "H1", "text": "A", "phase": "c", "barrier_height": 2.0,
     "holding_cost": 0.0, "linguistic_register": "hard", "rationale": "r"},
    {"id": "H2", "text": "B", "phase": "s", "barrier_height": 1.5,
     "holding_cost": 0.15, "linguistic_register": "soft", "rationale": "r"}
  ],
  "compatibility_matrix": [
    {"hi": "H1", "hj": "H2", "epsilon": 3.2, "compatible": false, "joi'''

    result = loads_or_repair(truncated)
    assert result["_json_repaired"] is True
    assert len(result["hypotheses"]) == 2


def test_truncated_mid_analytical_summary():
    truncated = '''{
  "hypotheses": [
    {"id": "H1", "text": "X", "phase": "k", "barrier_height": 5.0,
     "holding_cost": 5.0, "linguistic_register": "contradictory", "rationale": "r"}
  ],
  "compatibility_matrix": [],
  "energy_model": {"total_load": 5.0, "budget_utilization": 0.25, "dominant_phase": "k"},
  "k_states": ["H1"],
  "analytical_summary": "This text contains a deep structural conflict'''

    result = loads_or_repair(truncated)
    assert result["_json_repaired"] is True
    assert result["k_states"] == ["H1"]
    assert "analytical_summary" in result


def test_missing_required_keys_filled():
    """Partial object missing compatibility_matrix and k_states."""
    partial = '{"hypotheses": [], "analytical_summary": "ok"}'
    result = loads_or_repair(partial)
    assert "compatibility_matrix" in result
    assert "k_states" in result
    assert "energy_model" in result


def test_completely_broken_input_raises():
    with pytest.raises(ValueError):
        loads_or_repair("this is not json at all !!!")


def test_control_characters_in_rationale():
    """Literal newlines inside strings should be escaped, not crash repair."""
    truncated = '{"hypotheses": [{"id": "H1", "text": "A\nB", "phase": "s"'
    result = loads_or_repair(truncated)
    # Should not raise; may be repaired or partial
    assert isinstance(result, dict)


def test_real_world_instrument_truncation():
    """
    Reproduces the exact failure mode: a long MPC analysis of a complex
    instrument description gets cut off mid-JSON.  The repair should yield
    at least the hypotheses that were already emitted.
    """
    # Simulate output cut off at char ~10674 (as reported)
    # We test a realistic 12-hypothesis prefix
    prefix = json.dumps({
        "hypotheses": [
            {"id": f"H{i}", "text": f"Prop {i}", "phase": "s",
             "barrier_height": float(i), "holding_cost": float(i) * 0.1,
             "linguistic_register": "soft", "rationale": "reason"}
            for i in range(1, 13)
        ],
        "compatibility_matrix": [
            {"hi": f"H{i}", "hj": f"H{j}",
             "epsilon": float(abs(i - j)), "compatible": abs(i - j) < 3,
             "joint_phase": "s"}
            for i in range(1, 13) for j in range(i + 1, 13)
        ],
    })
    # Cut at a plausible mid-string position
    cut = prefix[:int(len(prefix) * 0.78)]

    result = loads_or_repair(cut)
    assert result["_json_repaired"] is True
    # Most of the 12 hypotheses should survive
    assert len(result.get("hypotheses", [])) >= 8
