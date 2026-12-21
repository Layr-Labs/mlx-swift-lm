"""Deterministic synthetic rounds for harness self-tests and receipts.

Synthetic evidence is marked `synthetic: true` everywhere and can never produce
a real-weight `QUALITY_NEUTRAL` verdict. It exercises the complete schema and
all gates without loading weights or touching a GPU.
"""
from __future__ import annotations

import array
import copy
import math
import shutil
import sys
from pathlib import Path

from .arms import SCHEMA as ARM_SCHEMA
from .common import f32_to_bits, round_f32, sha256_file, sha256_text, write_json
from .corpus import SCHEMA as TOKENS_SCHEMA
from .plan import SCHEMA as PLAN_SCHEMA
from .registry import COUNTER_KEYS, INEXACT_CANDIDATES, validate_candidate_flags

VOCAB = 8
BASE_LOGITS = [0.2, -1.3, 1.7, 0.4, -0.9, 2.2, -0.2, 0.1]
DOCS = (
    ("doc-0", "prose"),
    ("doc-1", "code"),
    ("doc-2", "mixed"),
)
TOKEN_COUNT = 10939
PREFIX_TOKENS = 16
SAMPLES = (
    {"doc": "doc-0", "index": 1000},
    {"doc": "doc-1", "index": 5000},
    {"doc": "doc-2", "index": 10000},
)
DEFAULT_FLAGS = list(INEXACT_CANDIDATES)


def _tokens_for(doc_index):
    return [1 + ((position * 7 + doc_index * 5 + (position // 13) * 3) % (VOCAB - 1))
            for position in range(TOKEN_COUNT)]


def _bits(value):
    return f32_to_bits(round_f32(value))


def _logits_for(doc_index, index, forced_token, arm_name, variant):
    values = []
    for vocab_id in range(VOCAB):
        pattern = 0.01 * (((index * 131 + vocab_id * 17) % 23) - 11)
        value = BASE_LOGITS[vocab_id] + pattern
        if arm_name == "candidate":
            if variant == "reject":
                if vocab_id == forced_token:
                    value -= 1.0
            else:
                value += 0.0004 * ((index % 5) - 2)
        values.append(round_f32(value))
    return values


def _top_two(values):
    ordered = sorted(range(len(values)), key=lambda i: (-values[i], i))
    return ordered[0], ordered[1], values[ordered[0]], values[ordered[1]]


def _lse(values):
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def _write_logits(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = array.array("f", values)
    if sys.byteorder != "little":
        data.byteswap()
    payload = data.tobytes()
    path.write_bytes(payload)
    return len(payload), sha256_file(path)


def _build_arm(out_dir, arm_name, tokens_docs, pins, flags_list, variant):
    sample_keys = {(sample["doc"], sample["index"]) for sample in SAMPLES}
    flags = {flag: ("1" if arm_name == "candidate" and flag in flags_list else "0")
             for flag in INEXACT_CANDIDATES}
    counters = {key: 0 for key in COUNTER_KEYS}
    if arm_name == "candidate":
        for flag in flags_list:
            counters[INEXACT_CANDIDATES[flag]["counter"]] = 1
    arm_dir = out_dir
    documents = []
    for doc_index, (doc, (name, kind)) in enumerate(zip(tokens_docs, DOCS)):
        ids = doc["ids"]
        prefix = doc["prefix_tokens"]
        first_index = prefix - 1
        scored = len(ids) - prefix
        forced_tokens = []
        arg_max_ids = []
        top_two_ids = []
        arg_max_value_bits = []
        top_two_value_bits = []
        forced_token_value_bits = []
        log_sum_exp_bits = []
        forced_log_probability_bits = []
        nll_bits = []
        top_two_margin_bits = []
        nan_counts = [0] * scored
        infinite_counts = [0] * scored
        logit_samples = []
        for offset in range(scored):
            index = first_index + offset
            forced = ids[index + 1]
            values = _logits_for(doc_index, index, forced, arm_name, variant)
            top1_id, top2_id, top1_val, top2_val = _top_two(values)
            lse = round_f32(_lse(values))
            forced_val = values[forced]
            forced_tokens.append(forced)
            arg_max_ids.append(top1_id)
            top_two_ids.append([top1_id, top2_id])
            arg_max_value_bits.append(f32_to_bits(top1_val))
            top_two_value_bits.append([f32_to_bits(top1_val), f32_to_bits(top2_val)])
            forced_token_value_bits.append(f32_to_bits(forced_val))
            log_sum_exp_bits.append(f32_to_bits(lse))
            forced_log_probability_bits.append(_bits(forced_val - lse))
            nll_bits.append(_bits(lse - forced_val))
            top_two_margin_bits.append(_bits(top1_val - top2_val))
            if (name, index) in sample_keys:
                rel = f"logits/{arm_name}/{name}-{index}.f32"
                length, digest = _write_logits(arm_dir / rel, values)
                assert length == 4 * VOCAB
                logit_samples.append({
                    "index": index,
                    "context_length": index,
                    "forced_token": forced,
                    "path": rel,
                    "sha256": digest,
                    "vocab_size": VOCAB,
                    "dtype": "float32-le",
                })
        documents.append({
            "name": name,
            "kind": kind,
            "prefix_tokens": prefix,
            "token_count": len(ids),
            "columns": {
                "first_index": first_index,
                "forced_tokens": forced_tokens,
                "arg_max_ids": arg_max_ids,
                "top_two_ids": top_two_ids,
                "arg_max_value_bits": arg_max_value_bits,
                "top_two_value_bits": top_two_value_bits,
                "forced_token_value_bits": forced_token_value_bits,
                "log_sum_exp_bits": log_sum_exp_bits,
                "forced_log_probability_bits": forced_log_probability_bits,
                "nll_bits": nll_bits,
                "top_two_margin_bits": top_two_margin_bits,
                "nan_counts": nan_counts,
                "infinite_counts": infinite_counts,
            },
            "logit_samples": logit_samples,
        })
    return {
        "schema": ARM_SCHEMA,
        "arm": arm_name,
        "synthetic": True,
        "host": {"chip": "Apple M5 Ultra", "os": "synthetic-fixture"},
        "pins": pins,
        "model_type": "qwen4_moe",
        "vocabulary_size": VOCAB,
        "logit_dtype": "bfloat16",
        "flags": flags,
        "route_counters": counters,
        "documents": documents,
    }


def make_synthetic_round(out_dir, variant="pass", thresholds=None, candidate_flags=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if variant not in ("pass", "reject"):
        raise ValueError("variant must be pass or reject")
    flags_list = validate_candidate_flags(list(candidate_flags or DEFAULT_FLAGS))
    tokens_docs = [
        {"name": name, "kind": kind, "prefix_tokens": PREFIX_TOKENS, "ids": _tokens_for(doc_index)}
        for doc_index, (name, kind) in enumerate(DOCS)
    ]
    tokenizer_sha = sha256_text("synthetic-tokenizer-v1")
    tokens = {
        "schema": TOKENS_SCHEMA,
        "synthetic": True,
        "source": {"fixture": "synthetic-deterministic-v1", "tokenizer_sha256": tokenizer_sha},
        "documents": tokens_docs,
    }
    tokens_path = out_dir / "tokens.json"
    write_json(tokens_path, tokens, indent=None)
    pins = {
        "sdk_commit": sha256_text("synthetic-sdk-commit")[:40],
        "sdk_dirty": False,
        "mlx_swift_commit": sha256_text("synthetic-mlx-swift-commit")[:40],
        "model_revision": "synthetic-revision-v1",
        "model_type": "qwen4_moe",
        "weights_sha256": sha256_text("synthetic-weights-v1"),
        "config_sha256": sha256_text("synthetic-config-v1"),
        "index_sha256": sha256_text("synthetic-index-v1"),
        "tokenizer_sha256": tokenizer_sha,
        "corpus_sha256": sha256_file(tokens_path),
        "test_binary_sha256": sha256_text("synthetic-test-binary-v1"),
        "metallib_sha256": sha256_text("synthetic-metallib-v1"),
    }
    write_json(out_dir / "pins.json", pins)
    default_thresholds = {
        "max_abs_mean_nll_delta": 0.01,
        "max_abs_bucket_nll_delta": 0.02,
        "max_abs_logit_error": 0.05,
        "near_tie_margin": 0.2,
        "max_argmax_mismatch_rate": 0.001,
        "max_non_near_tie_argmax_mismatches": 0,
        "nll_recompute_tolerance": 0.002,
    }
    if thresholds:
        default_thresholds.update(thresholds)
    plan = {
        "schema": PLAN_SCHEMA,
        "plan_id": f"synthetic-harness-{variant}-v1",
        "evidence_kind": "synthetic",
        "candidate": {
            "name": "synthetic-inexact-candidate",
            "model_type": "qwen4_moe",
            "flags": flags_list,
        },
        "machine": {"chip": "Apple M5 Ultra", "lane": "SYNTHETIC", "gpu_lock_owner": "synthetic-fixture"},
        "pins": pins,
        "thresholds": default_thresholds,
        "corpus": {"min_scored_tokens": 32768, "min_documents": 3, "min_bucket_tokens": 1024},
        "samples": {"min_logit_samples": 3, "min_per_bucket": 1},
        "logit_samples": [dict(sample) for sample in SAMPLES],
    }
    write_json(out_dir / "plan.json", plan)
    candidate = _build_arm(out_dir, "candidate", tokens_docs, pins, flags_list, variant)
    legacy = _build_arm(out_dir, "legacy", tokens_docs, pins, flags_list, "pass")
    control = copy.deepcopy(legacy)
    control["arm"] = "control"
    for document in control["documents"]:
        for sample in document["logit_samples"]:
            old_rel = sample["path"]
            new_rel = old_rel.replace("logits/legacy/", "logits/control/")
            target = out_dir / new_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out_dir / old_rel, target)
            sample["path"] = new_rel
    write_json(out_dir / "candidate.json", candidate, indent=None)
    write_json(out_dir / "legacy.json", legacy, indent=None)
    write_json(out_dir / "control.json", control, indent=None)
    return out_dir / "plan.json", out_dir
