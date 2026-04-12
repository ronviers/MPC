"""
mpc_core/entity_ledger.py

Layer 1 — State Ledger:  Canonical entity registry persisted across compile() calls.
Layer 2 — Local Triage:  CPU-bound string similarity pre-screen before any API call.

No external dependencies beyond stdlib.  Optional: rapidfuzz (faster fuzzy),
sentence-transformers + onnxruntime (semantic cross-encoder).

Usage in compile_sequence():
    ledger = EntityLedger()
    for text in texts:
        matches = ledger.pretriage(text)          # fast, local
        prompt  = ledger.build_context_block()    # XML for system prompt
        result  = call_model(system+prompt, user)
        result  = ledger.reconcile(result)        # enforce ID consistency
        ledger.commit(result)                     # update canonical state
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Optional


# ── Similarity threshold tuning ─────────────────────────────────────────────
# Texts with SequenceMatcher ratio ≥ FUZZY_MATCH_THRESHOLD are treated as the
# same entity and assigned the canonical ID.
FUZZY_MATCH_THRESHOLD = 0.72

# Above this threshold the match is treated as a hard hit; below, it is offered
# to the LLM as a "candidate" for its own judgement.
HARD_MATCH_THRESHOLD = 0.88


@dataclass
class CanonicalEntity:
    """A single confirmed hypothesis in the cross-step ledger."""
    canonical_id: str          # e.g. "H1"  — stable across all steps
    text: str                  # Canonical (first-seen) propositional text
    phase: str                 # Most recent MPC phase
    barrier_height: float
    first_step: int            # Step index when first registered
    last_step: int             # Step index of most recent sighting
    aliases: list[str] = field(default_factory=list)  # alternative phrasings
    # Fingerprint for fast pre-screen (no normalization, just lowercase strip)
    _fingerprint: str = field(init=False, repr=False)

    def __post_init__(self):
        self._fingerprint = _fingerprint(self.text)

    def similarity(self, other_text: str) -> float:
        """SequenceMatcher ratio against canonical text + all aliases."""
        fp = _fingerprint(other_text)
        scores = [_ratio(self._fingerprint, fp)]
        for alias in self.aliases:
            scores.append(_ratio(_fingerprint(alias), fp))
        return max(scores)

    def update(self, text: str, phase: str, barrier_height: float, step: int):
        """Refresh phase / barrier, record alias if text differs meaningfully."""
        self.last_step = step
        self.phase = phase
        self.barrier_height = barrier_height
        fp = _fingerprint(text)
        if fp != self._fingerprint and fp not in [_fingerprint(a) for a in self.aliases]:
            self.aliases.append(text)


class EntityLedger:
    """
    Cross-step canonical entity registry.

    The ledger owns the authoritative ID space.  After each step the caller
    must call .commit(result) so that new entities are registered and existing
    ones are refreshed.
    """

    def __init__(self):
        self._entities: dict[str, CanonicalEntity] = {}   # canonical_id → entity
        self._counter  = 0
        self._step     = -1

    # ── Public API ──────────────────────────────────────────────────────────

    def advance_step(self):
        self._step += 1

    @property
    def step(self) -> int:
        return self._step

    @property
    def size(self) -> int:
        return len(self._entities)

    def canonical_ids(self) -> list[str]:
        return sorted(self._entities.keys(), key=_id_sort_key)

    def get(self, canonical_id: str) -> Optional[CanonicalEntity]:
        return self._entities.get(canonical_id)

    # ── Layer 2: local triage ────────────────────────────────────────────────

    def pretriage(self, text: str) -> list[tuple[str, float]]:
        """
        Fast local pre-screen.  Returns [(canonical_id, score), …] sorted by
        score desc for all entities whose similarity exceeds FUZZY_MATCH_THRESHOLD.
        Zero API calls.
        """
        fp = _fingerprint(text)
        hits = []
        for eid, ent in self._entities.items():
            score = ent.similarity(text)
            if score >= FUZZY_MATCH_THRESHOLD:
                hits.append((eid, score))
        return sorted(hits, key=lambda x: -x[1])

    # ── Layer 1: context block for prompt ───────────────────────────────────

    def build_context_block(self) -> str:
        """
        Render the entity ledger as an XML block for injection into the system
        prompt (Layer 3 of the pipeline).
        """
        if not self._entities:
            return ""
        lines = ["<entity_ledger>"]
        for eid in self.canonical_ids():
            ent = self._entities[eid]
            aliases_str = " | ".join(ent.aliases[:3]) if ent.aliases else ""
            alias_attr  = f' aliases="{_escape(aliases_str)}"' if aliases_str else ""
            lines.append(
                f'  <entity id="{eid}" phase="{ent.phase}"'
                f' barrier_height="{ent.barrier_height:.2f}"'
                f' first_step="{ent.first_step}"'
                f' last_step="{ent.last_step}"{alias_attr}>'
                f'{_escape(ent.text)}</entity>'
            )
        lines.append("</entity_ledger>")
        return "\n".join(lines)

    def build_valid_ids_enum(self) -> list[str]:
        """
        Layer 4: return the exhaustive list of currently valid canonical IDs.
        Used to construct the Pydantic Enum / prompt constraint.
        """
        return self.canonical_ids()

    # ── Layer 4: reconciliation ──────────────────────────────────────────────

    def reconcile(self, raw_data: dict, step: int) -> dict:
        """
        Post-process raw LLM JSON output. Four operations:

        1. Hard-map:   if an LLM hypothesis text matches a canonical entity at
                       ≥ HARD_MATCH_THRESHOLD, rewrite its 'id' field to the
                       canonical ID (regardless of what the LLM returned).

        2. Soft-map:   if similarity ≥ FUZZY_MATCH_THRESHOLD < HARD_MATCH_THRESHOLD,
                       flag the mapping; keep the canonical ID but record the
                       LLM text as an alias candidate.

        3. LLM-map:    if text similarity is low but the LLM explicitly reused
                       a canonical ID from the ledger context, trust the LLM.

        4. Mint new:   if no match is found, assign the next canonical ID
                       (H<n+1>) and add to ledger immediately so the
                       compatibility matrix rewrite below is consistent.

        After rewriting hypotheses, the compatibility_matrix hi/hj references
        are updated to use the reconciled IDs.
        """
        if not raw_data.get("hypotheses"):
            return raw_data

        llm_id_to_canonical: dict[str, str] = {}

        new_hypotheses = []
        for h in raw_data["hypotheses"]:
            llm_id   = h["id"]
            llm_text = h.get("text", "")

            # ── try local triage first ──
            hits = self.pretriage(llm_text)

            if hits and hits[0][1] >= HARD_MATCH_THRESHOLD:
                # Clear hard match → use canonical ID
                canonical_id = hits[0][0]
                llm_id_to_canonical[llm_id] = canonical_id
                h["id"] = canonical_id
                h["_reconciled"] = "hard_match"
                h["_match_score"] = round(hits[0][1], 3)

            elif hits and hits[0][1] >= FUZZY_MATCH_THRESHOLD:
                # Soft match → use canonical ID, record alias
                canonical_id = hits[0][0]
                llm_id_to_canonical[llm_id] = canonical_id
                h["id"] = canonical_id
                h["_reconciled"] = "soft_match"
                h["_match_score"] = round(hits[0][1], 3)

            elif llm_id in self._entities:
                # LLM Semantic match → The LLM successfully followed Layer 3 instructions
                # to reuse a canonical ID, even though the text drifted beyond difflib's reach.
                # We trust the LLM's contextual linkage.
                canonical_id = llm_id
                llm_id_to_canonical[llm_id] = canonical_id
                h["id"] = canonical_id
                h["_reconciled"] = "llm_match"
                h["_match_score"] = 0.0

            else:
                # Novel entity → mint a new canonical ID immediately
                canonical_id = self._next_id()
                llm_id_to_canonical[llm_id] = canonical_id
                h["id"] = canonical_id
                h["_reconciled"] = "new"
                h["_match_score"] = hits[0][1] if hits else 0.0
                # Pre-register so compatibility matrix rewrite is consistent
                self._entities[canonical_id] = CanonicalEntity(
                    canonical_id=canonical_id,
                    text=llm_text,
                    phase=h.get("phase", "s"),
                    barrier_height=h.get("barrier_height", 0.0),
                    first_step=step,
                    last_step=step,
                )

            new_hypotheses.append(h)

        raw_data["hypotheses"] = new_hypotheses

        # ── Rewrite compatibility matrix references ──────────────────────────
        new_compat = []
        for entry in raw_data.get("compatibility_matrix", []):
            hi = llm_id_to_canonical.get(entry["hi"], entry["hi"])
            hj = llm_id_to_canonical.get(entry["hj"], entry["hj"])
            if hi != hj:   # skip self-pairs that reconciliation may produce
                entry["hi"] = hi
                entry["hj"] = hj
                new_compat.append(entry)
        raw_data["compatibility_matrix"] = new_compat

        # ── Rewrite k_states ─────────────────────────────────────────────────
        raw_data["k_states"] = [
            llm_id_to_canonical.get(kid, kid)
            for kid in raw_data.get("k_states", [])
        ]

        raw_data["_id_map"] = llm_id_to_canonical
        return raw_data

    # ── Commit confirmed entities to ledger ──────────────────────────────────

    def commit(self, raw_data: dict, step: int):
        """
        After reconciliation, update the canonical ledger with the current
        step's confirmed entity states.  Safe to call multiple times; idempotent
        on already-registered IDs.
        """
        for h in raw_data.get("hypotheses", []):
            eid  = h["id"]
            text = h.get("text", "")
            if eid in self._entities:
                self._entities[eid].update(
                    text=text,
                    phase=h.get("phase", "s"),
                    barrier_height=h.get("barrier_height", 0.0),
                    step=step,
                )
            else:
                # entity was minted during reconcile() but may not be in dict yet
                # (happens if reconcile pre-registered it above)
                if eid not in self._entities:
                    self._entities[eid] = CanonicalEntity(
                        canonical_id=eid,
                        text=text,
                        phase=h.get("phase", "s"),
                        barrier_height=h.get("barrier_height", 0.0),
                        first_step=step,
                        last_step=step,
                    )

    def to_dict(self) -> dict:
        """Serialise ledger state for inclusion in SequenceResult."""
        return {
            eid: {
                "text":          e.text,
                "phase":         e.phase,
                "barrier_height":e.barrier_height,
                "first_step":    e.first_step,
                "last_step":     e.last_step,
                "aliases":       e.aliases,
            }
            for eid, e in self._entities.items()
        }

    # ── Private helpers ──────────────────────────────────────────────────────

    def _next_id(self) -> str:
        self._counter += 1
        return f"H{self._counter}"


# ── Module-level helpers ─────────────────────────────────────────────────────

def _fingerprint(text: str) -> str:
    """Normalise text for comparison: lowercase, collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower().strip())

def _ratio(a: str, b: str) -> float:
    """SequenceMatcher ratio — O(n) for short strings, fast enough for triage."""
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()

def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

def _id_sort_key(eid: str) -> tuple:
    m = re.match(r"([A-Za-z]+)(\d+)", eid)
    if m:
        return (m.group(1), int(m.group(2)))
    return (eid, 0)
