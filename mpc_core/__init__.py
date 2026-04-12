"""
mpc_core — Metastable Propositional Calculus core library.

Public API
----------
compile(text, api_key, *, model, …)  → MPCResult
read_claims(claims, api_key, …)      → list[dict]
budget_estimate(N, d_avg, …)         → BudgetEstimate
compile_sequence(texts, api_key, …)  → SequenceResult
"""

# Re-export the public surface — explicit so IDE tooling works correctly
from .compiler import compile, read_claims, budget_estimate, compile_sequence   # noqa: F401
from .entity_ledger import EntityLedger                                         # noqa: F401
from .models import MPCResult                                                   # noqa: F401
from .router import list_ollama_models, all_models, DEFAULT_MODEL               # noqa: F401
from .thermodynamics import (                                                   # noqa: F401
    compute_thermodynamic_quantities,
    find_ground_state,
    free_energy_surface,
)