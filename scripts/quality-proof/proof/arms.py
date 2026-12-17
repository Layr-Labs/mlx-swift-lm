"""Arm observation validation: pinned flags, parent rollback and record schema."""
from __future__ import annotations

import array
import sys
from pathlib import Path

from .common import (
    ProofError,
    is_int,
    is_off,
    read_json,
    require,
    require_sha256,
    sha256_file,
)
from .corpus import bucket_for_context
from .registry import COUNTER_KEYS, INEXACT_CANDIDATES, flag_counter

SCHEMA = "inexact-quality-proof-arm-v1"
ARM_NAMES = ("candidate", "legacy", "control")
ARM_KEYS = {
    "schema", "arm", "synthetic", "host", "pins", "model_type",
    "vocabulary_size", "logit_dtype", "flags", "route_counters", "documents",
}
HOST_KEYS = {"chip", "os"}
UINT32_MAX = 0xFFFFFFFF

COLUMN_KEYS = (
    "first_index",
    "forced_tokens",
    "arg_max_ids",
    "top_two_ids",
    "arg_max_value_bits",
    "top_two_value_bits",
    "forced_token_value_bits",
    "log_sum_exp_bits",
    "forced_log_probability_bits",
    "nll_bits",
    "top_two_margin_bits",
    "nan_counts",
    "infinite_counts",
)

INT_ARRAY_COLUMNS = (
    "forced_tokens",
    "arg_max_ids",
    "arg_max_value_bits",
    "top_two_value_bits",
    "forced_token_value_bits",
    "log_sum_exp_bits",
    "forced_log_probability_bits",
    "nll_bits",
    "top_two_margin_bits",
    "nan_counts",
    "infinite_counts",
)


def _require_uint32(value, name):
    require(is_int(value) and 0 <= value <= UINT32_MAX, f"{name} must be a uint32 integer")


def _validate_columns(doc_name, columns, doc, vocab, arm_dtype):
    require(isinstance(columns, dict), f"{doc_name}.columns must be an object")
    require(set(columns) == set(COLUMN_KEYS), f"{doc_name}.columns keys must be exactly {list(COLUMN_KEYS)}")
    first_index = columns["first_index"]
    require(is_int(first_index) and first_index == doc["first_index"],
            f"{doc_name}.columns.first_index must equal {doc['first_index']}")
    n = doc["scored_tokens"]
    for key in COLUMN_KEYS:
        if key == "first_index":
            continue
        value = columns[key]
        require(isinstance(value, list) and len(value) == n, f"{doc_name}.columns.{key} must have length {n}")
    for key in INT_ARRAY_COLUMNS:
        if key == "top_two_value_bits":
            continue
        for offset, value in enumerate(columns[key]):
            if key in ("nan_counts", "infinite_counts"):
                require(is_int(value) and value >= 0, f"{doc_name}.columns.{key}[{offset}] must be an integer >= 0")
            elif key.endswith("_bits"):
                _require_uint32(value, f"{doc_name}.columns.{key}[{offset}]")
            else:
                require(is_int(value) and value >= 0, f"{doc_name}.columns.{key}[{offset}] must be an integer >= 0")
            if key == "forced_tokens":
                require(value < vocab, f"{doc_name}.columns.forced_tokens[{offset}] must be < {vocab}")
            if key == "arg_max_ids":
                require(value < vocab, f"{doc_name}.columns.arg_max_ids[{offset}] must be < {vocab}")
    for offset, pair in enumerate(columns["top_two_ids"]):
        require(isinstance(pair, list) and len(pair) == 2, f"{doc_name}.columns.top_two_ids[{offset}] must be [a, b]")
        require(all(is_int(v) and 0 <= v < vocab for v in pair),
                f"{doc_name}.columns.top_two_ids[{offset}] ids must be in [0, {vocab})")
        require(pair[0] != pair[1], f"{doc_name}.columns.top_two_ids[{offset}] must be distinct")
        require(pair[0] == columns["arg_max_ids"][offset],
                f"{doc_name}.columns.arg_max_ids[{offset}] disagrees with top_two_ids")
    for offset, pair in enumerate(columns["top_two_value_bits"]):
        require(isinstance(pair, list) and len(pair) == 2, f"{doc_name}.columns.top_two_value_bits[{offset}] must be [a, b]")
        for value in pair:
            _require_uint32(value, f"{doc_name}.columns.top_two_value_bits[{offset}]")
    for offset in range(n):
        index = first_index + offset
        require(columns["forced_tokens"][offset] == doc["ids"][index + 1],
                f"{doc_name}.columns.forced_tokens[{offset}] does not match corpus token {index + 1}")
    require(isinstance(arm_dtype, str) and arm_dtype in ("float16", "bfloat16", "float32"),
            "arm.logit_dtype must be float16, bfloat16, or float32")


def _validate_samples(arm_path, doc, raw_samples, vocab, plan_samples):
    require(isinstance(raw_samples, list), f"{doc['name']}.logit_samples must be a list")
    samples = {}
    arm_dir = Path(arm_path).resolve().parent
    for raw in raw_samples:
        require(isinstance(raw, dict) and set(raw) == {
            "index", "context_length", "forced_token", "path", "sha256", "vocab_size", "dtype",
        }, "each logit sample must have exactly index, context_length, forced_token, path, sha256, vocab_size, dtype")
        index = raw["index"]
        require(is_int(index) and doc["first_index"] <= index <= doc["token_count"] - 2,
                f"{doc['name']} logit sample index {index} is not a scored position")
        require(raw["context_length"] == index, f"{doc['name']} logit sample {index} context_length must equal index")
        require(raw["forced_token"] == doc["ids"][index + 1], f"{doc['name']} logit sample {index} forced_token mismatch")
        require(raw["vocab_size"] == vocab, f"{doc['name']} logit sample {index} vocab_size must equal arm vocabulary_size")
        require(raw["dtype"] == "float32-le", f"{doc['name']} logit sample {index} dtype must be float32-le")
        require_sha256(raw["sha256"], f"{doc['name']} logit sample {index} sha256")
        key = (doc["name"], index)
        require(key not in samples, f"duplicate logit sample {key}")
        require(key in plan_samples, f"unexpected logit sample {key} not listed in plan.logit_samples")
        rel = raw["path"]
        require(isinstance(rel, str) and rel and not rel.startswith("/") and ".." not in Path(rel).parts,
                f"{doc['name']} logit sample {index} path must be a safe relative path")
        file_path = (arm_dir / rel).resolve()
        require(str(file_path).startswith(str(arm_dir) + "/"), f"{doc['name']} logit sample {index} path escapes arm directory")
        require(file_path.is_file(), f"missing logit sample file: {file_path}")
        actual_sha = sha256_file(file_path)
        require(actual_sha == raw["sha256"], f"logit sample file SHA-256 mismatch: {file_path}")
        data = file_path.read_bytes()
        require(len(data) == 4 * vocab, f"logit sample file must be {4 * vocab} bytes: {file_path}")
        values = array.array("f")
        values.frombytes(data)
        if sys.byteorder != "little":
            values.byteswap()
        samples[key] = {
            "doc": doc["name"],
            "index": index,
            "context_length": index,
            "forced_token": raw["forced_token"],
            "path": rel,
            "sha256": raw["sha256"],
            "vocab_size": vocab,
            "dtype": raw["dtype"],
            "values": values,
            "raw": data,
            "bucket": bucket_for_context(index),
        }
    return samples


def load_arm(path, arm_name, plan, corpus):
    require(arm_name in ARM_NAMES, f"unknown arm {arm_name}")
    path = Path(path)
    raw = read_json(path)
    require(isinstance(raw, dict), f"arm {arm_name} must be a JSON object")
    require(set(raw) == ARM_KEYS, f"arm {arm_name} keys must be exactly {sorted(ARM_KEYS)}")
    require(raw.get("schema") == SCHEMA, f"arm {arm_name} schema must be {SCHEMA}")
    require(raw.get("arm") == arm_name, f"arm file {path} declares arm {raw.get('arm')!r}")
    require(isinstance(raw.get("synthetic"), bool) and raw["synthetic"] == plan["synthetic"],
            f"arm {arm_name}.synthetic must match plan.evidence_kind")
    host = raw.get("host")
    require(isinstance(host, dict), f"arm {arm_name}.host must be an object")
    require(set(host) == HOST_KEYS, f"arm {arm_name}.host keys must be exactly {sorted(HOST_KEYS)}")
    require(isinstance(host.get("os"), str) and host["os"].strip() != "",
            f"arm {arm_name}.host.os must be a nonempty string")
    require(host.get("chip") == plan["machine"]["chip"],
            f"arm {arm_name}.host.chip {host.get('chip')!r} does not match plan chip {plan['machine']['chip']!r}")
    require(raw.get("pins") == plan["pins"], f"arm {arm_name}.pins do not match the plan pins")
    model_type = raw.get("model_type")
    require(model_type == plan["candidate"]["model_type"],
            f"arm {arm_name}.model_type does not match plan candidate.model_type")
    vocab = raw.get("vocabulary_size")
    require(is_int(vocab) and vocab >= (2 if plan["synthetic"] else 256),
            f"arm {arm_name}.vocabulary_size is out of range")
    arm_dtype = raw.get("logit_dtype")
    require(isinstance(arm_dtype, str) and arm_dtype in ("float16", "bfloat16", "float32"),
            f"arm {arm_name}.logit_dtype must be float16, bfloat16, or float32")

    flags = raw.get("flags")
    require(isinstance(flags, dict) and set(flags) == set(INEXACT_CANDIDATES),
            f"arm {arm_name}.flags must name every registered inexact flag exactly")
    require(all(isinstance(v, str) for v in flags.values()), f"arm {arm_name}.flags values must be strings")
    planned = set(plan["candidate"]["flags"])
    for flag in INEXACT_CANDIDATES:
        if arm_name == "candidate":
            if flag in planned:
                require((not is_off(flags[flag])) and flags[flag].strip() != "",
                        f"candidate arm must enable {flag}")
            else:
                require(is_off(flags[flag]), f"candidate arm must keep unrelated inexact flag {flag} off")
        else:
            require(is_off(flags[flag]), f"arm {arm_name} must set {flag} to an off word for exact parent rollback")
    for flag in planned:
        require(flag_counter(flag) in COUNTER_KEYS, f"missing counter for {flag}")

    counters = raw.get("route_counters")
    require(isinstance(counters, dict) and set(counters) == set(COUNTER_KEYS),
            f"arm {arm_name}.route_counters must name every registered counter exactly")
    for key, value in counters.items():
        require(is_int(value) and value >= 0, f"arm {arm_name}.route_counters.{key} must be an integer >= 0")

    documents = raw.get("documents")
    require(isinstance(documents, list) and len(documents) == len(corpus["documents"]),
            f"arm {arm_name}.documents must list every corpus document")
    plan_samples = {(s["doc"], s["index"]) for s in corpus["samples"]}
    docs = {}
    all_samples = {}
    for raw_doc, corpus_doc in zip(documents, corpus["documents"]):
        require(isinstance(raw_doc, dict) and set(raw_doc) == {
            "name", "kind", "prefix_tokens", "token_count", "columns", "logit_samples",
        }, f"arm {arm_name} document must have exactly name, kind, prefix_tokens, token_count, columns, logit_samples")
        require(raw_doc["name"] == corpus_doc["name"], f"arm {arm_name} document order/name mismatch")
        require(raw_doc["kind"] == corpus_doc["kind"], f"arm {arm_name} document kind mismatch for {corpus_doc['name']}")
        require(raw_doc["prefix_tokens"] == corpus_doc["prefix_tokens"],
                f"arm {arm_name} document prefix_tokens mismatch for {corpus_doc['name']}")
        require(raw_doc["token_count"] == corpus_doc["token_count"],
                f"arm {arm_name} document token_count mismatch for {corpus_doc['name']}")
        require(max(corpus_doc["ids"]) < vocab,
                f"corpus token id exceeds arm {arm_name} vocabulary_size {vocab}")
        _validate_columns(corpus_doc["name"], raw_doc["columns"], corpus_doc, vocab, arm_dtype)
        samples = _validate_samples(path, corpus_doc, raw_doc["logit_samples"], vocab, plan_samples)
        for key in samples:
            require(key not in all_samples, f"duplicate logit sample across documents: {key}")
        all_samples.update(samples)
        docs[corpus_doc["name"]] = {
            "raw": raw_doc,
            "columns": raw_doc["columns"],
            "samples": samples,
        }
    require(set(all_samples) == plan_samples,
            f"arm {arm_name} logit samples do not match plan.logit_samples exactly")

    return {
        "name": arm_name,
        "path": str(path),
        "raw": raw,
        "sha256": sha256_file(path),
        "host": host,
        "pins": raw["pins"],
        "flags": flags,
        "route_counters": counters,
        "vocabulary_size": vocab,
        "logit_dtype": arm_dtype,
        "documents": docs,
        "samples": all_samples,
    }
