"""Explicit scope registry for inexact-numerics candidates.

Keep this table aligned with `Qwen4ExpInexactOptIn` and the kill-switch
document. A candidate must be named here, scoped to its model types and chip
family, and expose an invocation counter so the proof can assert the candidate
path actually ran and the parent rollback path did not.
"""
from __future__ import annotations

from .common import ProofError, require, require_nonempty

M5_CHIPS = (
    "Apple M5",
    "Apple M5 Pro",
    "Apple M5 Max",
    "Apple M5 Ultra",
)

QWEN4_MODELS = ("qwen4_moe", "qwen4_moe_text")

# flag -> model types, allowed chips, probe counter key.
INEXACT_CANDIDATES = {
    "DARKBLOOM_QWEN4_QSA_NAX": {
        "models": QWEN4_MODELS,
        "chips": M5_CHIPS,
        "counter": "qsa_nax",
    },
    "DARKBLOOM_QWEN4_QSA_INDEXER_NAX": {
        "models": QWEN4_MODELS,
        "chips": M5_CHIPS,
        "counter": "qsa_indexer_nax",
    },
    "DARKBLOOM_QWEN4_GDN_PIPELINED": {
        "models": QWEN4_MODELS,
        "chips": M5_CHIPS,
        "counter": "gdn_pipelined",
    },
}

COUNTER_KEYS = tuple(entry["counter"] for entry in INEXACT_CANDIDATES.values())
REGISTERED_MODEL_TYPES = tuple(dict.fromkeys(
    model for entry in INEXACT_CANDIDATES.values() for model in entry["models"]))


def validate_registered_model_type(model_type):
    require(
        isinstance(model_type, str) and model_type in REGISTERED_MODEL_TYPES,
        f"model_type must be one of registered inexact models {REGISTERED_MODEL_TYPES}, not {model_type!r}",
    )
    return model_type


def validate_candidate_flags(flags):
    require(isinstance(flags, list) and flags, "candidate.flags must be a nonempty list")
    require(all(isinstance(flag, str) and flag for flag in flags), "candidate.flags entries must be strings")
    require(len(set(flags)) == len(flags), "candidate.flags must not repeat a flag")
    for flag in flags:
        require(flag in INEXACT_CANDIDATES, f"unknown inexact candidate flag: {flag}")
    return flags


def validate_scope(model_type, chip, flags):
    require_nonempty(model_type, "model_type")
    require_nonempty(chip, "machine.chip")
    for flag in flags:
        entry = INEXACT_CANDIDATES[flag]
        if model_type not in entry["models"]:
            raise ProofError(f"{flag} is scoped to models {entry['models']}, not {model_type}")
        if chip not in entry["chips"]:
            raise ProofError(f"{flag} is scoped to chips {entry['chips']}, not {chip}")


def flag_counter(flag):
    require(flag in INEXACT_CANDIDATES, f"unknown inexact candidate flag: {flag}")
    return INEXACT_CANDIDATES[flag]["counter"]
