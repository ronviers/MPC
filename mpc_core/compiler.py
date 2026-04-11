"""
mpc_core/compiler.py

Single entry point:  compile(text, api_key) -> MPCResult

The compiler calls Claude to perform:
  1. Atomic partitioning  — extract propositional units {H_i}
  2. Potential assignment — assign linguistic register and barrier height
  3. Frustration matrix   — evaluate pairwise ε_ij
  4. Phase readout        — assign MPC phase given budget E*
  5. Theorem 6.1 budget   — compute N_max bound

All energies in units of k_B T.  Thresholds: E_c = 1.0, E_s = 3.0.
"""
from __future__ import annotations

import json
import math
import re
from typing import Optional

import anthropic

from .models import (
    BudgetEstimate,
    CompatibilityEntry,
    EnergyModel,
    Hypothesis,
    MPCResult,
)

# ── Default system parameters ────────────────────────────────────────────────
DEFAULT_E_C = 1.0      # committed threshold  (k_B T units)
DEFAULT_E_S = 3.0      # suspended threshold
DEFAULT_E_STAR = 20.0  # budget
DEFAULT_ALPHA = 1.0    # substrate efficiency


_SYSTEM_PROMPT = """\
You are a formal logic and thermodynamics analyst implementing Metastable
Propositional Calculus (MPC).  Your task is to analyse a passage of text and
return a structured JSON object — nothing else, no markdown fences, no
preamble.

MPC truth values (all energies in units of k_B T):
  c (Committed)  — deep potential minimum, E < E_c.  Hard constraints:
                   "must", "always", "cannot", "strictly", axioms, definitions.
  s (Suspended)  — shallow minimum, E_c ≤ E ≤ E_s.  Soft constraints:
                   "might", "tends to", "probably", open questions.
  k (Conflict)   — no satisfying configuration, E > E_s.  Mutually
                   incompatible commitments held simultaneously.
  r (Reset)      — zero potential, identity element.  Tautologies,
                   trivially true or vacuous statements.

Thresholds: E_c={E_c}, E_s={E_s}, E_star={E_star} (budget), alpha={alpha}.

OUTPUT SCHEMA (strict JSON, no extra keys):
{{
  "hypotheses": [
    {{
      "id": "H1",
      "text": "<propositional unit verbatim or closely paraphrased>",
      "phase": "c"|"s"|"k"|"r",
      "barrier_height": <float, ΔE in k_B T units>,
      "holding_cost": <float, P·τ estimate in k_B T units>,
      "linguistic_register": "hard"|"soft"|"contradictory"|"neutral",
      "rationale": "<one sentence>"
    }},
    …
  ],
  "compatibility_matrix": [
    {{
      "hi": "H1",
      "hj": "H2",
      "epsilon": <float, pairwise frustration in k_B T>,
      "compatible": true|false,
      "joint_phase": "c"|"s"|"k"|"r"
    }},
    …
  ],
  "energy_model": {{
    "total_load": <float>,
    "budget_utilization": <float 0-1>,
    "dominant_phase": "c"|"s"|"k"|"r"
  }},
  "k_states": ["H3", …],
  "analytical_summary": "<2–3 sentences on the thermodynamic structure>"
}}

Rules:
- Extract 3–12 distinct propositional units.  Merge near-duplicates.
- compatibility_matrix: include ALL pairs (i < j only, no self-pairs).
- epsilon = 0.0 when propositions are orthogonal (no shared variables).
- epsilon > 0 when joint satisfaction is frustrated; scale 0–10.
- compatible = true iff epsilon < E_s.
- joint_phase uses the Commitment operator C(Hi, Hj):
    c if joint energy < E_c, s if ≤ E_s, k if > E_s.
- holding_cost for phase s: ΔE / τ estimate (use barrier_height / 10 as proxy).
- holding_cost for phase c or r: 0.0.
- holding_cost for phase k: barrier_height (sustained cost).
- total_load = sum of all holding_costs.
- budget_utilization = total_load / E_star (clamp to 1.0 max).
- k_states = list of hypothesis IDs whose phase is "k".
- Return ONLY valid JSON.
"""


def compile(
    text: str,
    api_key: str,
    *,
    E_c: float = DEFAULT_E_C,
    E_s: float = DEFAULT_E_S,
    E_star: float = DEFAULT_E_STAR,
    alpha: float = DEFAULT_ALPHA,
    model: str = "claude-opus-4-5",
) -> MPCResult:
    """
    Analyse *text* through the MPC lens and return a fully populated MPCResult.

    Parameters
    ----------
    text    : The passage to analyse.
    api_key : Anthropic API key.
    E_c     : Committed threshold in k_B T units.
    E_s     : Suspended threshold in k_B T units.
    E_star  : System energy budget in k_B T units.
    alpha   : Substrate efficiency ∈ (0, 1].
    model   : Claude model identifier.
    """
    client = anthropic.Anthropic(api_key=api_key)

    system = _SYSTEM_PROMPT.format(
        E_c=E_c, E_s=E_s, E_star=E_star, alpha=alpha
    )

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=system,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Analyse the following text using MPC:\n\n{text}"
                ),
            }
        ],
    )

    raw = response.content[0].text.strip()
    # Strip accidental markdown fences
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()

    data = json.loads(raw)
    return _build_result(text, data, E_c, E_s, E_star, alpha)


def read_claims(
    claims: list[str],
    api_key: str,
    **kwargs,
) -> list[dict]:
    """
    Assign an MPC phase to each claim in *claims* independently.
    Returns a list of dicts: {claim, phase, phase_name, barrier_height, rationale}.
    """
    client = anthropic.Anthropic(api_key=kwargs.pop("_client_override", None) or None)
    if client.api_key == "":
        client = anthropic.Anthropic(api_key=api_key)

    E_c = kwargs.get("E_c", DEFAULT_E_C)
    E_s = kwargs.get("E_s", DEFAULT_E_S)
    E_star = kwargs.get("E_star", DEFAULT_E_STAR)
    alpha = kwargs.get("alpha", DEFAULT_ALPHA)
    model = kwargs.get("model", "claude-opus-4-5")

    numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))

    system = (
        "You are an MPC phase classifier.  For each numbered claim return "
        "ONLY a JSON array — no fences, no prose — where each element is:\n"
        '{"index": <int>, "phase": "c"|"s"|"k"|"r", "barrier_height": <float>, '
        '"linguistic_register": "hard"|"soft"|"contradictory"|"neutral", '
        '"rationale": "<one sentence>"}\n\n'
        f"Thresholds: E_c={E_c}, E_s={E_s}.  "
        "c = hard committed fact/axiom.  "
        "s = hedged/uncertain/open hypothesis.  "
        "k = claim that directly contradicts another claim in the list.  "
        "r = tautology/vacuous/trivially true."
    )

    response = anthropic.Anthropic(api_key=api_key).messages.create(
        model=model,
        max_tokens=2048,
        system=system,
        messages=[
            {"role": "user", "content": f"Classify these claims:\n{numbered}"}
        ],
    )

    raw = response.content[0].text.strip()
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    phases = json.loads(raw)

    from .models import PHASE_NAMES
    results = []
    for i, claim in enumerate(claims):
        match = next((p for p in phases if p["index"] == i + 1), None)
        if match:
            results.append({
                "claim": claim,
                "phase": match["phase"],
                "phase_name": PHASE_NAMES[match["phase"]],
                "barrier_height": match.get("barrier_height", 0.0),
                "linguistic_register": match.get("linguistic_register", "neutral"),
                "rationale": match.get("rationale", ""),
            })
        else:
            results.append({"claim": claim, "phase": "r", "phase_name": "Reset",
                            "barrier_height": 0.0, "linguistic_register": "neutral",
                            "rationale": "No classification returned."})
    return results


def budget_estimate(
    N: int,
    d_avg: float,
    epsilon_min: float,
    alpha: float = DEFAULT_ALPHA,
    E_star: float = DEFAULT_E_STAR,
) -> BudgetEstimate:
    """
    Compute the Theorem 6.1 bound N_max = O(sqrt(2E* / α ε_min d_avg)).
    No API call required — pure arithmetic.
    """
    if d_avg <= 0 or epsilon_min <= 0:
        N_max = float("inf")
        interpretation = (
            "With zero average degree or zero minimum frustration the bound "
            "is vacuous: all hypotheses are simultaneously sustainable."
        )
    else:
        N_max = math.sqrt(2 * E_star / (alpha * epsilon_min * d_avg))
        margin = N_max - N
        if margin > 5:
            headroom = "well within"
        elif margin > 0:
            headroom = "approaching"
        else:
            headroom = "exceeding"
        interpretation = (
            f"With N={N} hypotheses, average degree d_avg={d_avg:.2f}, "
            f"minimum frustration ε_min={epsilon_min:.2f} k_B T, "
            f"budget E*={E_star:.1f} k_B T, and substrate efficiency α={alpha:.2f}, "
            f"Theorem 6.1 gives N_max ≈ {N_max:.1f}.  "
            f"The system is {headroom} its thermodynamic capacity "
            f"(margin = {margin:.1f} hypotheses)."
        )

    margin = (N_max - N) if N_max != float("inf") else float("inf")

    return BudgetEstimate(
        N=N,
        d_avg=d_avg,
        epsilon_min=epsilon_min,
        alpha=alpha,
        E_star=E_star,
        N_max=N_max,
        interpretation=interpretation,
        margin=margin,
    )


# ── Internal helpers ─────────────────────────────────────────────────────────

def _build_result(
    source_text: str,
    data: dict,
    E_c: float,
    E_s: float,
    E_star: float,
    alpha: float,
) -> MPCResult:
    from .models import PHASE_NAMES

    hypotheses = [
        Hypothesis(
            id=h["id"],
            text=h["text"],
            phase=h["phase"],
            barrier_height=h.get("barrier_height", 0.0),
            holding_cost=h.get("holding_cost", 0.0),
            linguistic_register=h.get("linguistic_register", "neutral"),
            rationale=h.get("rationale", ""),
        )
        for h in data["hypotheses"]
    ]

    compat = [
        CompatibilityEntry(
            hi=e["hi"],
            hj=e["hj"],
            epsilon=e.get("epsilon", 0.0),
            compatible=e.get("compatible", True),
            joint_phase=e.get("joint_phase", "r"),
        )
        for e in data.get("compatibility_matrix", [])
    ]

    em_raw = data.get("energy_model", {})
    total_load = em_raw.get("total_load", sum(h.holding_cost for h in hypotheses))
    budget_util = min(total_load / E_star, 1.0) if E_star > 0 else 1.0

    # Dominant phase = plurality
    from collections import Counter
    phase_counts = Counter(h.phase for h in hypotheses)
    dominant = phase_counts.most_common(1)[0][0] if phase_counts else "r"

    energy_model = EnergyModel(
        E_star=E_star,
        E_c=E_c,
        E_s=E_s,
        total_load=total_load,
        budget_utilization=em_raw.get("budget_utilization", budget_util),
        dominant_phase=em_raw.get("dominant_phase", dominant),
    )

    k_ids = data.get("k_states", [h.id for h in hypotheses if h.phase == "k"])

    # Compute Theorem 6.1 bound from matrix
    N = len(hypotheses)
    edges = [e for e in compat if e.epsilon > 0]
    d_avg = (2 * len(edges) / N) if N > 0 else 0.0
    eps_min = min((e.epsilon for e in edges), default=0.0)

    bud = budget_estimate(N, d_avg, eps_min, alpha, E_star)

    return MPCResult(
        source_text=source_text,
        hypotheses=hypotheses,
        compatibility_matrix=compat,
        energy_model=energy_model,
        budget=bud,
        k_states=k_ids,
        analytical_summary=data.get("analytical_summary", ""),
    )

def compile_sequence(
    texts: list[str],
    api_key: str,
    **kwargs
) -> 'SequenceResult':
    """
    Run compile() across a reasoning trace to track historical depth.
    Accumulates η_i(t) = Σ u_i(τ) across steps.
    """
    from .models import SequenceStep, SequenceResult
    
    steps = []
    accumulated_eta = {}

    for i, text in enumerate(texts):
        # 1. Compile the current step
        result = compile(text, api_key, **kwargs)

        # 2. Accumulate η_i (historical depth / usage cost)
        current_eta = {}
        for h in result.hypotheses:
            # Add holding cost to the historical accumulation
            prev_eta = accumulated_eta.get(h.id, 0.0)
            new_eta = prev_eta + h.holding_cost
            current_eta[h.id] = new_eta
            accumulated_eta[h.id] = new_eta

        steps.append(SequenceStep(
            step_index=i,
            text=text,
            result=result,
            eta_matrix=current_eta.copy()
        ))

    return SequenceResult(steps=steps)