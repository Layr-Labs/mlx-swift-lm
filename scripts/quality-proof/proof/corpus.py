"""Pinned real-token corpus validation and context-position buckets."""
from __future__ import annotations

from pathlib import Path

from .common import ProofError, is_int, read_json, require, require_nonempty, require_sha256, sha256_file

SCHEMA = "inexact-quality-proof-tokens-v1"
BUCKETS = (
    ("early", 0, 2048),
    ("mid", 2048, 8192),
    ("late", 8192, None),
)
BUCKET_NAMES = tuple(name for name, _, _ in BUCKETS)


def bucket_for_context(context_length):
    require(is_int(context_length) and context_length >= 0, "context_length must be a non-negative integer")
    for name, low, high in BUCKETS:
        if context_length >= low and (high is None or context_length < high):
            return name
    raise ProofError(f"no bucket for context_length {context_length}")


def load_corpus(path, plan):
    raw = read_json(path)
    require(isinstance(raw, dict), "tokens file must be a JSON object")
    require(raw.get("schema") == SCHEMA, f"tokens.schema must be {SCHEMA}")
    require(isinstance(raw.get("synthetic"), bool), "tokens.synthetic must be bool")
    require(raw["synthetic"] == plan["synthetic"], "tokens.synthetic must match plan.evidence_kind")
    source = raw.get("source")
    require(isinstance(source, dict), "tokens.source must be an object")
    tokenizer_sha = source.get("tokenizer_sha256")
    require_sha256(tokenizer_sha, "tokens.source.tokenizer_sha256")
    require(tokenizer_sha == plan["pins"]["tokenizer_sha256"], "tokens.source.tokenizer_sha256 must match pins.tokenizer_sha256")
    if plan["synthetic"]:
        require_nonempty(source.get("fixture"), "tokens.source.fixture for synthetic corpus")
    else:
        for key in ("dataset", "revision", "split", "tokenizer"):
            require_nonempty(source.get(key), f"tokens.source.{key} for real_model corpus")

    documents = raw.get("documents")
    require(isinstance(documents, list), "tokens.documents must be a list")
    require(len(documents) >= plan["corpus"]["min_documents"], "tokens.documents has fewer documents than plan.corpus.min_documents")
    normalized_docs = []
    names = set()
    total_scored = 0
    bucket_tokens = {name: 0 for name in BUCKET_NAMES}
    for doc in documents:
        require(isinstance(doc, dict) and set(doc) == {"name", "kind", "prefix_tokens", "ids"},
                "each tokens.documents entry must have exactly name, kind, prefix_tokens, ids")
        name = require_nonempty(doc["name"], "documents[].name")
        require(name not in names, f"duplicate document name: {name}")
        names.add(name)
        kind = require_nonempty(doc["kind"], f"{name}.kind")
        prefix = doc["prefix_tokens"]
        require(is_int(prefix) and prefix >= 1, f"{name}.prefix_tokens must be an integer >= 1")
        ids = doc["ids"]
        require(isinstance(ids, list) and len(ids) > prefix, f"{name}.ids must have more entries than prefix_tokens")
        require(len(ids) <= 1_048_576, f"{name}.ids is unreasonably long")
        for token in ids:
            require(is_int(token) and 0 <= token <= 1_048_575, f"{name}.ids contains an invalid token id")
        scored = len(ids) - prefix
        total_scored += scored
        first_index = prefix - 1
        for index in range(first_index, len(ids) - 1):
            bucket_tokens[bucket_for_context(index)] += 1
        normalized_docs.append({
            "name": name,
            "kind": kind,
            "prefix_tokens": prefix,
            "ids": ids,
            "token_count": len(ids),
            "scored_tokens": scored,
            "first_index": first_index,
        })
    require(total_scored >= plan["corpus"]["min_scored_tokens"],
            f"corpus has {total_scored} scored tokens, below plan minimum {plan['corpus']['min_scored_tokens']}")
    minimum = plan["corpus"]["min_bucket_tokens"]
    for bucket in BUCKET_NAMES:
        require(bucket_tokens[bucket] >= minimum,
                f"bucket {bucket} has {bucket_tokens[bucket]} scored tokens, below minimum {minimum}")

    doc_by_name = {doc["name"]: doc for doc in normalized_docs}
    samples = []
    sample_buckets = {name: 0 for name in BUCKET_NAMES}
    for sample in plan["logit_samples"]:
        doc = doc_by_name.get(sample["doc"])
        require(doc is not None, f"logit sample names unknown document {sample['doc']}")
        index = sample["index"]
        require(doc["first_index"] <= index <= doc["token_count"] - 2,
                f"logit sample {sample} is not a scored position of {sample['doc']}")
        bucket = bucket_for_context(index)
        sample_buckets[bucket] += 1
        samples.append({
            "doc": doc["name"],
            "index": index,
            "context_length": index,
            "forced_token": doc["ids"][index + 1],
            "bucket": bucket,
        })
    require(len(samples) >= plan["samples"]["min_logit_samples"], "plan.logit_samples is below samples.min_logit_samples")
    for bucket in BUCKET_NAMES:
        require(sample_buckets[bucket] >= plan["samples"]["min_per_bucket"],
                f"logit samples cover {bucket} {sample_buckets[bucket]} times, below minimum {plan['samples']['min_per_bucket']}")

    actual_sha = sha256_file(Path(path))
    require(actual_sha == plan["pins"]["corpus_sha256"], "tokens file SHA-256 does not match pins.corpus_sha256")
    return {
        "raw": raw,
        "path": str(Path(path)),
        "sha256": actual_sha,
        "documents": normalized_docs,
        "by_name": doc_by_name,
        "scored_tokens": total_scored,
        "bucket_tokens": bucket_tokens,
        "samples": samples,
        "sample_buckets": sample_buckets,
    }
