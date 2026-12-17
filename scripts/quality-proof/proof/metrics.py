"""Teacher-forced NLL/perplexity, logit error and greedy-divergence metrics."""
from __future__ import annotations

import math

from .arms import COLUMN_KEYS
from .common import bits_to_f32, sha256_text
from .corpus import BUCKET_NAMES, bucket_for_context


def _bucket_index(context_length):
    if context_length < 2048:
        return 0
    if context_length < 8192:
        return 1
    return 2


def _safe_perplexity(mean_nll):
    if mean_nll is None or not math.isfinite(mean_nll) or mean_nll > 700:
        return None
    return math.exp(mean_nll)


def arm_summary(arm, corpus):
    per_bucket_tokens = {name: 0 for name in BUCKET_NAMES}
    per_bucket_sum = {name: 0.0 for name in BUCKET_NAMES}
    per_doc = []
    total_tokens = 0
    total_sum = 0.0
    nonfinite_records = 0
    nonfinite_bits = 0
    for doc in corpus["documents"]:
        cols = arm["documents"][doc["name"]]["columns"]
        first = cols["first_index"]
        n = doc["scored_tokens"]
        doc_sum = 0.0
        doc_finite = 0
        for offset in range(n):
            total_tokens += 1
            nan_count = cols["nan_counts"][offset]
            inf_count = cols["infinite_counts"][offset]
            if nan_count or inf_count:
                nonfinite_records += 1
            value = bits_to_f32(cols["nll_bits"][offset])
            if not math.isfinite(value):
                nonfinite_bits += 1
                continue
            bucket = BUCKET_NAMES[_bucket_index(first + offset)]
            per_bucket_tokens[bucket] += 1
            per_bucket_sum[bucket] += value
            doc_sum += value
            doc_finite += 1
            total_sum += value
        mean = doc_sum / doc_finite if doc_finite else None
        per_doc.append({
            "name": doc["name"],
            "kind": doc["kind"],
            "scored_tokens": doc["scored_tokens"],
            "mean_nll": mean,
            "perplexity": _safe_perplexity(mean),
        })
    finite_tokens = total_tokens - nonfinite_bits
    mean = total_sum / finite_tokens if finite_tokens else None
    buckets = {}
    for name in BUCKET_NAMES:
        tokens = per_bucket_tokens[name]
        bucket_mean = per_bucket_sum[name] / tokens if tokens else None
        buckets[name] = {
            "scored_tokens": tokens,
            "mean_nll": bucket_mean,
            "perplexity": _safe_perplexity(bucket_mean),
        }
    return {
        "scored_tokens": total_tokens,
        "finite_tokens": finite_tokens,
        "nonfinite_records": nonfinite_records,
        "nonfinite_nll_bits": nonfinite_bits,
        "mean_nll": mean,
        "perplexity": _safe_perplexity(mean),
        "buckets": buckets,
        "documents": per_doc,
    }


def _logit_nll(values, forced_token):
    max_value = values[0]
    for value in values:
        if not math.isfinite(value):
            return None, None
        if value > max_value:
            max_value = value
    total = 0.0
    for value in values:
        total += math.exp(value - max_value)
    lse = max_value + math.log(total)
    return lse - values[forced_token], lse


def _argmax(values):
    best_id = 0
    best_value = values[0]
    for index in range(1, len(values)):
        value = values[index]
        if value > best_value:
            best_value = value
            best_id = index
    return best_id, best_value


def recompute_logit_checks(arm, corpus, tolerance):
    docs = {}
    max_error = 0.0
    argmax_mismatches = []
    nonfinite_samples = 0
    inconsistent = 0
    for doc in corpus["documents"]:
        cols = arm["documents"][doc["name"]]["columns"]
        for sample in arm["documents"][doc["name"]]["samples"].values():
            values = sample["values"]
            forced = sample["forced_token"]
            if any(not math.isfinite(value) for value in values):
                nonfinite_samples += 1
                continue
            nll, _ = _logit_nll(values, forced)
            if nll is None:
                nonfinite_samples += 1
                continue
            offset = sample["index"] - cols["first_index"]
            record_nll = bits_to_f32(cols["nll_bits"][offset])
            error = abs(nll - record_nll)
            max_error = max(max_error, error)
            if not math.isfinite(error) or error > tolerance:
                inconsistent += 1
            recomputed_argmax, _ = _argmax(values)
            if recomputed_argmax != cols["arg_max_ids"][offset]:
                argmax_mismatches.append({
                    "doc": sample["doc"],
                    "index": sample["index"],
                    "detail_sha256": sha256_text(
                        f"{recomputed_argmax}:{cols['arg_max_ids'][offset]}"),
                })
                inconsistent += 1
            docs[(sample["doc"], sample["index"])] = {
                "nll_recompute_error": error,
                "argmax_consistent": recomputed_argmax == cols["arg_max_ids"][offset],
            }
    return {
        "samples": len(docs) + nonfinite_samples,
        "nonfinite_samples": nonfinite_samples,
        "max_nll_recompute_error": max_error,
        "argmax_mismatches": argmax_mismatches,
        "consistent": inconsistent == 0 and nonfinite_samples == 0,
        "per_sample": [
            {"doc": doc, "index": index, **value} for (doc, index), value in sorted(docs.items())
        ],
    }


def compare_records(candidate, legacy, plan, corpus):
    near_tie_margin = plan["thresholds"]["near_tie_margin"]
    total = 0
    delta_sum = 0.0
    finite = 0
    bucket_delta = {name: 0.0 for name in BUCKET_NAMES}
    bucket_tokens = {name: 0 for name in BUCKET_NAMES}
    mismatches = 0
    near_tie_mismatches = 0
    non_near_tie_mismatches = 0
    first_divergence = None
    examples = []
    cumulative = 0
    for doc in corpus["documents"]:
        c_cols = candidate["documents"][doc["name"]]["columns"]
        l_cols = legacy["documents"][doc["name"]]["columns"]
        first = l_cols["first_index"]
        n = doc["scored_tokens"]
        for offset in range(n):
            total += 1
            index = first + offset
            context_length = index
            bucket = bucket_for_context(context_length)
            c_nll_raw = c_cols["nll_bits"][offset]
            l_nll_raw = l_cols["nll_bits"][offset]
            c_nll = bits_to_f32(c_nll_raw)
            l_nll = bits_to_f32(l_nll_raw)
            nonfinite = (
                c_cols["nan_counts"][offset] or c_cols["infinite_counts"][offset]
                or l_cols["nan_counts"][offset] or l_cols["infinite_counts"][offset]
                or not math.isfinite(c_nll) or not math.isfinite(l_nll)
            )
            if not nonfinite:
                delta = c_nll - l_nll
                delta_sum += delta
                finite += 1
                bucket_delta[bucket] += delta
                bucket_tokens[bucket] += 1
            c_top = c_cols["arg_max_ids"][offset]
            l_top = l_cols["arg_max_ids"][offset]
            if c_top != l_top:
                mismatches += 1
                margin = bits_to_f32(l_cols["top_two_margin_bits"][offset])
                is_near = margin <= near_tie_margin
                if is_near:
                    near_tie_mismatches += 1
                else:
                    non_near_tie_mismatches += 1
                entry = {
                    "doc": doc["name"],
                    "index": index,
                    "context_length": context_length,
                    "scored_position": cumulative,
                    "bucket": bucket,
                    "legacy_top_two_margin": margin,
                    "near_tie": is_near,
                    "detail_sha256": sha256_text(
                        f"{l_cols['forced_tokens'][offset]}:{l_top}:{c_top}"),
                }
                if first_divergence is None:
                    first_divergence = entry
                if len(examples) < 8:
                    examples.append(entry)
            cumulative += 1
    mean_delta = delta_sum / finite if finite else None
    bucket_deltas = {}
    for name in BUCKET_NAMES:
        tokens = bucket_tokens[name]
        bucket_deltas[name] = {
            "scored_tokens": tokens,
            "mean_nll_delta": bucket_delta[name] / tokens if tokens else None,
        }
    return {
        "scored_tokens": total,
        "finite_tokens": finite,
        "mean_nll_delta": mean_delta,
        "bucket_nll_deltas": bucket_deltas,
        "argmax_mismatch_count": mismatches,
        "argmax_mismatch_rate": mismatches / total if total else None,
        "near_tie_argmax_mismatches": near_tie_mismatches,
        "non_near_tie_argmax_mismatches": non_near_tie_mismatches,
        "first_greedy_divergence": first_divergence,
        "mismatch_examples": examples,
        "top1_agreement_rate": (total - mismatches) / total if total else None,
    }


def compare_logit_samples(candidate, legacy, plan, corpus):
    keys = sorted(candidate["samples"])
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    values_count = 0
    nonfinite = 0
    argmax_mismatches = 0
    examples = []
    per_sample = []
    for key in keys:
        c_sample = candidate["samples"][key]
        l_sample = legacy["samples"][key]
        c_values = c_sample["values"]
        l_values = l_sample["values"]
        sample_max = 0.0
        sample_abs = 0.0
        sample_nonfinite = 0
        for index in range(len(c_values)):
            cv = c_values[index]
            lv = l_values[index]
            if not math.isfinite(cv) or not math.isfinite(lv):
                sample_nonfinite += 1
                nonfinite += 1
                continue
            diff = cv - lv
            magnitude = abs(diff)
            sample_max = max(sample_max, magnitude)
            sample_abs += magnitude
            sum_sq += diff * diff
            values_count += 1
            if magnitude > max_abs:
                max_abs = magnitude
        c_argmax, _ = _argmax(c_values)
        l_argmax, _ = _argmax(l_values)
        if c_argmax != l_argmax:
            argmax_mismatches += 1
            if len(examples) < 8:
                examples.append({
                    "doc": key[0],
                    "index": key[1],
                    "bucket": c_sample["bucket"],
                    "detail_sha256": sha256_text(f"{l_argmax}:{c_argmax}"),
                })
        sum_abs += sample_abs
        per_sample.append({
            "doc": key[0],
            "index": key[1],
            "context_length": c_sample["context_length"],
            "bucket": c_sample["bucket"],
            "max_abs_logit_error": sample_max if sample_nonfinite == 0 else None,
            "nonfinite_values": sample_nonfinite,
            "argmax_disagrees": c_argmax != l_argmax,
        })
    return {
        "sample_count": len(keys),
        "vocabulary_values_compared": values_count,
        "nonfinite_values": nonfinite,
        "max_abs_logit_error": max_abs if nonfinite == 0 else None,
        "mean_abs_logit_error": sum_abs / values_count if values_count and nonfinite == 0 else None,
        "rmse_logit_error": math.sqrt(sum_sq / values_count) if values_count and nonfinite == 0 else None,
        "argmax_disagreements": argmax_mismatches,
        "argmax_disagreement_examples": examples,
        "per_sample": per_sample,
    }


def control_exact(legacy, control, corpus):
    if legacy["vocabulary_size"] != control["vocabulary_size"]:
        return {"exact": False, "first_diff": {"field": "vocabulary_size"}}
    if legacy["logit_dtype"] != control["logit_dtype"]:
        return {"exact": False, "first_diff": {"field": "logit_dtype"}}
    if set(legacy["samples"]) != set(control["samples"]):
        return {"exact": False, "first_diff": {"field": "logit_sample_set"}}
    for doc in corpus["documents"]:
        l_cols = legacy["documents"][doc["name"]]["columns"]
        c_cols = control["documents"][doc["name"]]["columns"]
        for key in COLUMN_KEYS:
            if l_cols[key] != c_cols[key]:
                return {"exact": False, "first_diff": {"field": f"columns.{key}", "doc": doc["name"]}}
        for key in sorted(legacy["documents"][doc["name"]]["samples"]):
            l_sample = legacy["documents"][doc["name"]]["samples"][key]
            c_sample = control["documents"][doc["name"]]["samples"][key]
            if l_sample["raw"] != c_sample["raw"]:
                return {"exact": False, "first_diff": {"field": "logit_sample", "doc": doc["name"], "index": key[1]}}
    return {"exact": True, "first_diff": None}


def compute_metrics(plan, corpus, arms):
    summaries = {name: arm_summary(arm, corpus) for name, arm in arms.items()}
    tolerance = plan["thresholds"]["nll_recompute_tolerance"]
    recompute = {name: recompute_logit_checks(arm, corpus, tolerance) for name, arm in arms.items()}
    record_delta = compare_records(arms["candidate"], arms["legacy"], plan, corpus)
    logit_delta = compare_logit_samples(arms["candidate"], arms["legacy"], plan, corpus)
    control = control_exact(arms["legacy"], arms["control"], corpus)
    return {
        "arms": summaries,
        "recompute_checks": recompute,
        "candidate_vs_legacy": {
            "nll": record_delta,
            "logits": logit_delta,
        },
        "legacy_vs_control": control,
    }
