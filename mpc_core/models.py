"""
MPC data models — dataclasses mirroring the JSON schema returned by the compiler.
All energies in units of k_B T.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional

MPCPhase = Literal["c", "s", "k", "r"]

PHASE_NAMES = {
    "c": "Committed",
    "s": "Suspended",
    "k": "Conflict",
    "r": "Reset",
}

PHASE_DESCRIPTIONS = {
    "c": "Deep potential minimum. Low holding cost, high revision cost.",
    "s": "Shallow minimum. Active maintenance required against collapse.",
    "k": "No satisfying configuration. Elevated cost until resolved.",
    "r": "Zero constraint potential. Maximally entropic prior.",
}


@dataclass
class Hypothesis:
    id: str                          # H1, H2, …
    text: str                        # The propositional unit
    phase: MPCPhase                  # c / s / k / r
    barrier_height: float            # ΔE in units of k_B T
    holding_cost: float              # P·τ estimate in units of k_B T
    linguistic_register: str         # hard / soft / contradictory / neutral
    rationale: str                   # Why this phase was assigned


@dataclass
class CompatibilityEntry:
    hi: str                          # Hypothesis id
    hj: str                          # Hypothesis id
    epsilon: float                   # Pairwise frustration ε_ij in k_B T units
    compatible: bool                 # E(Hi, Hj) < E_s ?
    joint_phase: MPCPhase


@dataclass
class EnergyModel:
    E_star: float                    # Budget parameter in k_B T units
    E_c: float                       # Committed threshold
    E_s: float                       # Suspended threshold
    total_load: float                # Sum of P_i·τ + β_i·η_i
    budget_utilization: float        # total_load / E_star  (0–1)
    dominant_phase: MPCPhase         # Phase of majority hypotheses


@dataclass
class BudgetEstimate:
    N: int                           # Hypothesis count
    d_avg: float                     # Average interaction degree
    epsilon_min: float               # Minimum non-zero pairwise frustration
    alpha: float                     # Substrate efficiency (0,1]
    E_star: float                    # Energy budget
    N_max: float                     # Theorem 6.1 bound
    interpretation: str              # Human-readable explanation
    margin: float                    # N_max - N  (positive = room remaining)


@dataclass
class MPCResult:
    source_text: str
    hypotheses: list[Hypothesis]
    compatibility_matrix: list[CompatibilityEntry]
    energy_model: EnergyModel
    budget: BudgetEstimate
    k_states: list[str]             # IDs of conflict hypotheses — the "undone work"
    analytical_summary: str

    def to_dict(self) -> dict:
        return {
            "hypotheses": [
                {
                    "id": h.id,
                    "text": h.text,
                    "phase": h.phase,
                    "phase_name": PHASE_NAMES[h.phase],
                    "barrier_height": h.barrier_height,
                    "holding_cost": h.holding_cost,
                    "linguistic_register": h.linguistic_register,
                    "rationale": h.rationale,
                }
                for h in self.hypotheses
            ],
            "compatibility_matrix": [
                {
                    "hi": e.hi,
                    "hj": e.hj,
                    "epsilon": e.epsilon,
                    "compatible": e.compatible,
                    "joint_phase": e.joint_phase,
                    "joint_phase_name": PHASE_NAMES[e.joint_phase],
                }
                for e in self.compatibility_matrix
            ],
            "energy_model": {
                "E_star": self.energy_model.E_star,
                "E_c": self.energy_model.E_c,
                "E_s": self.energy_model.E_s,
                "total_load": self.energy_model.total_load,
                "budget_utilization": self.energy_model.budget_utilization,
                "dominant_phase": self.energy_model.dominant_phase,
            },
            "budget": {
                "N": self.budget.N,
                "d_avg": self.budget.d_avg,
                "epsilon_min": self.budget.epsilon_min,
                "alpha": self.budget.alpha,
                "E_star": self.budget.E_star,
                "N_max": self.budget.N_max,
                "interpretation": self.budget.interpretation,
                "margin": self.budget.margin,
            },
            "k_states": self.k_states,
            "analytical_summary": self.analytical_summary,
        }
@dataclass
class SequenceStep:
    step_index: int
    text: str
    result: MPCResult
    eta_matrix: dict[str, float]  # Tracks accumulated η_i for this step

@dataclass
class SequenceResult:
    steps: list[SequenceStep]

    def to_dict(self) -> dict:
        return {
            "steps": [
                {
                    "step_index": s.step_index,
                    "text": s.text,
                    "result": s.result.to_dict(),
                    "eta_matrix": s.eta_matrix,
                }
                for s in self.steps
            ]
        }