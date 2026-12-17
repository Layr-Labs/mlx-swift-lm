"""Strict plan schema for an inexact-candidate quality proof."""
from __future__ import annotations

from .common import (
    ProofError,
    canonical_sha256,
    is_finite_number,
    is_int,
    is_nonnegative_number,
    read_json,
    require,
    require_commit,
    require_nonempty,
    require_sha256,
)
from .registry import validate_candidate_flags, validate_scope

SCHEMA = "inexact-quality-proof-plan-v1"

PIN_KEYS = (
    "sdk_commit",
    "sdk_dirty",
    "mlx_swift_commit",
    "model_revision",
    "model_type",
    "weights_sha256",
    "config_sha256",
    "index_sha256",
    "tokenizer_sha256",
    "corpus_sha256",
    "test_binary_sha256",
    "metallib_sha256",
)

THRESHOLD_KEYS = (
    "max_abs_mean_nll_delta",
    "max_abs_bucket_nll_delta",
    "max_abs_logit_error",
    "near_tie_margin",
    "max_argmax_mismatch_rate",
    "max_non_near_tie_argmax_mismatches",
    "nll_recompute_tolerance",
)

CORPUS_KEYS = ("min_scored_tokens", "min_documents", "min_bucket_tokens")
SAMPLE_KEYS = ("min_logit_samples", "min_per_bucket")

MIN_SCORED_TOKENS = 32768
MIN_DOCUMENTS = 3
MIN_BUCKET_TOKENS = 1024
MIN_LOGIT_SAMPLES = 3

PLAN_KEYS = {
    "schema", "plan_id", "evidence_kind", "candidate", "machine",
    "pins", "thresholds", "corpus", "samples", "logit_samples",
}
CANDIDATE_KEYS = {"name", "model_type", "flags"}
MACHINE_KEYS = {"chip", "lane", "gpu_lock_owner"}


def validate_pins(pins, name="pins"):
    require(isinstance(pins, dict), f"{name} must be an object")
    require(set(pins) == set(PIN_KEYS), f"{name} keys must be exactly {list(PIN_KEYS)}")
    require_commit(pins["sdk_commit"], f"{name}.sdk_commit")
    require(isinstance(pins["sdk_dirty"], bool), f"{name}.sdk_dirty must be bool")
    require(pins["sdk_dirty"] is False, f"{name}.sdk_dirty must be false for pinned evidence")
    require_commit(pins["mlx_swift_commit"], f"{name}.mlx_swift_commit")
    require_nonempty(pins["model_revision"], f"{name}.model_revision")
    require_nonempty(pins["model_type"], f"{name}.model_type")
    for key in (
        "weights_sha256",
        "config_sha256",
        "index_sha256",
        "tokenizer_sha256",
        "corpus_sha256",
        "test_binary_sha256",
        "metallib_sha256",
    ):
        require_sha256(pins[key], f"{name}.{key}")
    return pins


def validate_thresholds(thresholds):
    require(isinstance(thresholds, dict), "thresholds must be an object")
    require(set(thresholds) == set(THRESHOLD_KEYS), f"thresholds keys must be exactly {list(THRESHOLD_KEYS)}")
    for key in (
        "max_abs_mean_nll_delta",
        "max_abs_bucket_nll_delta",
        "max_abs_logit_error",
        "near_tie_margin",
    ):
        require(is_nonnegative_number(thresholds[key]), f"thresholds.{key} must be finite and >= 0")
    rate = thresholds["max_argmax_mismatch_rate"]
    require(is_finite_number(rate) and 0 <= rate <= 1, "thresholds.max_argmax_mismatch_rate must be in [0, 1]")
    count = thresholds["max_non_near_tie_argmax_mismatches"]
    require(is_int(count) and count >= 0, "thresholds.max_non_near_tie_argmax_mismatches must be an integer >= 0")
    tolerance = thresholds["nll_recompute_tolerance"]
    require(is_finite_number(tolerance) and tolerance > 0, "thresholds.nll_recompute_tolerance must be > 0")
    return thresholds


def validate_plan(raw):
    require(isinstance(raw, dict), "plan must be a JSON object")
    require(set(raw) == PLAN_KEYS, f"plan keys must be exactly {sorted(PLAN_KEYS)}")
    require(raw.get("schema") == SCHEMA, f"plan.schema must be {SCHEMA}")
    require_nonempty(raw.get("plan_id"), "plan.plan_id")
    evidence_kind = raw.get("evidence_kind")
    require(evidence_kind in ("synthetic", "real_model"), "plan.evidence_kind must be synthetic or real_model")
    synthetic = evidence_kind == "synthetic"

    candidate = raw.get("candidate")
    require(isinstance(candidate, dict), "plan.candidate must be an object")
    require(set(candidate) == CANDIDATE_KEYS, f"plan.candidate keys must be exactly {sorted(CANDIDATE_KEYS)}")
    require_nonempty(candidate.get("name"), "candidate.name")
    flags = validate_candidate_flags(candidate.get("flags"))
    model_type = require_nonempty(candidate.get("model_type"), "candidate.model_type")

    machine = raw.get("machine")
    require(isinstance(machine, dict), "plan.machine must be an object")
    require(set(machine) == MACHINE_KEYS, f"plan.machine keys must be exactly {sorted(MACHINE_KEYS)}")
    chip = require_nonempty(machine.get("chip"), "machine.chip")
    lane = require_nonempty(machine.get("lane"), "machine.lane")
    gpu_lock_owner = require_nonempty(machine.get("gpu_lock_owner"), "machine.gpu_lock_owner")
    if synthetic:
        require(lane == "SYNTHETIC", "synthetic plans must declare machine.lane = SYNTHETIC")
    else:
        require(
            lane.startswith("T3-HW"),
            "real_model plans require an assigned T3-HW lane (machine.lane must start with T3-HW)",
        )
    validate_scope(model_type, chip, flags)

    pins = validate_pins(raw.get("pins"))
    require(pins["model_type"] == model_type, "pins.model_type must equal candidate.model_type")

    thresholds = validate_thresholds(raw.get("thresholds"))

    corpus = raw.get("corpus")
    require(isinstance(corpus, dict), "plan.corpus must be an object")
    require(set(corpus) == set(CORPUS_KEYS), f"plan.corpus keys must be exactly {list(CORPUS_KEYS)}")
    require(is_int(corpus["min_scored_tokens"]) and corpus["min_scored_tokens"] >= MIN_SCORED_TOKENS,
            f"corpus.min_scored_tokens must be an integer >= {MIN_SCORED_TOKENS}")
    require(is_int(corpus["min_documents"]) and corpus["min_documents"] >= MIN_DOCUMENTS,
            f"corpus.min_documents must be an integer >= {MIN_DOCUMENTS}")
    require(is_int(corpus["min_bucket_tokens"]) and corpus["min_bucket_tokens"] >= MIN_BUCKET_TOKENS,
            f"corpus.min_bucket_tokens must be an integer >= {MIN_BUCKET_TOKENS}")

    samples = raw.get("samples")
    require(isinstance(samples, dict), "plan.samples must be an object")
    require(set(samples) == set(SAMPLE_KEYS), f"plan.samples keys must be exactly {list(SAMPLE_KEYS)}")
    require(is_int(samples["min_logit_samples"]) and samples["min_logit_samples"] >= MIN_LOGIT_SAMPLES,
            f"samples.min_logit_samples must be an integer >= {MIN_LOGIT_SAMPLES}")
    require(is_int(samples["min_per_bucket"]) and samples["min_per_bucket"] >= 1,
            "samples.min_per_bucket must be an integer >= 1")

    logit_samples = raw.get("logit_samples")
    require(isinstance(logit_samples, list) and logit_samples, "plan.logit_samples must be a nonempty list")
    require(len(logit_samples) >= samples["min_logit_samples"], "plan.logit_samples has fewer entries than samples.min_logit_samples")
    seen = set()
    for sample in logit_samples:
        require(isinstance(sample, dict) and set(sample) == {"doc", "index"}, "each plan.logit_samples entry must have exactly doc and index")
        require_nonempty(sample["doc"], "logit_samples.doc")
        require(is_int(sample["index"]) and sample["index"] >= 0, "logit_samples.index must be an integer >= 0")
        key = (sample["doc"], sample["index"])
        require(key not in seen, f"duplicate plan.logit_samples entry: {key}")
        seen.add(key)

    normalized = {
        "schema": SCHEMA,
        "plan_id": raw["plan_id"],
        "evidence_kind": evidence_kind,
        "synthetic": synthetic,
        "candidate": {
            "name": candidate["name"],
            "model_type": model_type,
            "flags": list(flags),
        },
        "machine": {
            "chip": chip,
            "lane": lane,
            "gpu_lock_owner": gpu_lock_owner,
        },
        "pins": dict(pins),
        "thresholds": dict(thresholds),
        "corpus": dict(corpus),
        "samples": dict(samples),
        "logit_samples": [dict(sample) for sample in logit_samples],
        "plan_sha256": canonical_sha256(raw),
    }
    return normalized


def load_plan(path):
    return validate_plan(read_json(path))
