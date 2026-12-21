"""Round loading, gate evaluation, deterministic receipt creation and verification."""
from __future__ import annotations

from pathlib import Path

from .arms import ARM_NAMES, load_arm
from .common import (
    ProofError,
    canonical_sha256,
    read_json,
    require,
    sha256_file,
    write_json,
)
from .corpus import BUCKET_NAMES, load_corpus
from .metrics import compute_metrics
from .plan import load_plan
from .registry import flag_counter

RECEIPT_SCHEMA = "inexact-quality-proof-receipt-v1"

GATE_NAMES = (
    "corpus_min_scored_tokens",
    "corpus_min_documents",
    "bucket_coverage",
    "logit_sample_coverage",
    "weights_and_flags_pinned",
    "nonfinite_free",
    "logit_recompute_consistent",
    "route_counters_executed",
    "control_exact",
    "mean_nll_delta",
    "bucket_nll_delta",
    "max_logit_error",
    "argmax_mismatch_rate",
    "non_near_tie_argmax_mismatches",
)

RECEIPT_KEYS = (
    "schema",
    "plan_id",
    "plan_sha256",
    "evidence_kind",
    "synthetic",
    "synthetic_harness_only",
    "verdict",
    "quality_proven",
    "qualifies_real_weights",
    "on_ready",
    "model_type",
    "candidate",
    "flags",
    "machine",
    "pins",
    "thresholds",
    "corpus",
    "input_digests",
    "metrics",
    "gates",
    "notes",
    "receipt_sha256",
)

GATE_KEYS = ("name", "passed", "observed", "limit", "detail")


def _gate(name, passed, observed, limit, detail):
    return {
        "name": name,
        "passed": bool(passed),
        "observed": observed,
        "limit": limit,
        "detail": detail,
    }


def evaluate_gates(plan, corpus, arms, metrics):
    thresholds = plan["thresholds"]
    delta = metrics["candidate_vs_legacy"]["nll"]
    logits = metrics["candidate_vs_legacy"]["logits"]
    recompute = metrics["recompute_checks"]
    control = metrics["legacy_vs_control"]
    summaries = metrics["arms"]

    planned = plan["candidate"]["flags"]
    planned_counters = {flag_counter(flag) for flag in planned}
    other_counters = {key for key in arms["candidate"]["route_counters"] if key not in planned_counters}
    candidate_counters = arms["candidate"]["route_counters"]
    legacy_counters = arms["legacy"]["route_counters"]
    control_counters = arms["control"]["route_counters"]
    counters_ok = all(candidate_counters[key] > 0 for key in planned_counters)
    counters_ok = counters_ok and all(candidate_counters[key] == 0 for key in other_counters)
    counters_ok = counters_ok and all(value == 0 for value in legacy_counters.values())
    counters_ok = counters_ok and all(value == 0 for value in control_counters.values())
    counters_detail = {
        "planned_counters": sorted(planned_counters),
        "candidate": candidate_counters,
        "legacy": legacy_counters,
        "control": control_counters,
    }

    nonfinite_total = sum(summary["nonfinite_records"] + summary["nonfinite_nll_bits"]
                          for summary in summaries.values())
    nonfinite_total += sum(check["nonfinite_samples"] for check in recompute.values())
    nonfinite_total += logits["nonfinite_values"]
    nonfinite_ok = nonfinite_total == 0

    recompute_ok = all(check["consistent"] for check in recompute.values())

    pending = [sample for sample in corpus["samples"]]
    sample_buckets = {name: 0 for name in BUCKET_NAMES}
    for sample in pending:
        sample_buckets[sample["bucket"]] += 1
    samples_ok = len(corpus["samples"]) >= plan["samples"]["min_logit_samples"]
    samples_ok = samples_ok and all(sample_buckets[name] >= plan["samples"]["min_per_bucket"] for name in BUCKET_NAMES)
    samples_ok = samples_ok and all(set(arm["samples"]) == {(s["doc"], s["index"]) for s in corpus["samples"]}
                                    for arm in arms.values())

    mean_delta = delta["mean_nll_delta"]
    mean_delta_ok = mean_delta is not None and abs(mean_delta) <= thresholds["max_abs_mean_nll_delta"]

    bucket_deltas = delta["bucket_nll_deltas"]
    bucket_ok = all(
        bucket_deltas[name]["mean_nll_delta"] is not None
        and abs(bucket_deltas[name]["mean_nll_delta"]) <= thresholds["max_abs_bucket_nll_delta"]
        for name in BUCKET_NAMES
    )
    max_bucket_abs = None
    if all(bucket_deltas[name]["mean_nll_delta"] is not None for name in BUCKET_NAMES):
        max_bucket_abs = max(abs(bucket_deltas[name]["mean_nll_delta"]) for name in BUCKET_NAMES)

    max_logit = logits["max_abs_logit_error"]
    max_logit_ok = max_logit is not None and max_logit <= thresholds["max_abs_logit_error"]

    rate = delta["argmax_mismatch_rate"]
    rate_ok = rate is not None and rate <= thresholds["max_argmax_mismatch_rate"]
    non_near = delta["non_near_tie_argmax_mismatches"]
    non_near_ok = non_near <= thresholds["max_non_near_tie_argmax_mismatches"]

    gates = [
        _gate(
            "corpus_min_scored_tokens",
            corpus["scored_tokens"] >= plan["corpus"]["min_scored_tokens"],
            corpus["scored_tokens"],
            plan["corpus"]["min_scored_tokens"],
            "total teacher-forced scored tokens",
        ),
        _gate(
            "corpus_min_documents",
            len(corpus["documents"]) >= plan["corpus"]["min_documents"],
            len(corpus["documents"]),
            plan["corpus"]["min_documents"],
            "independent real-token documents",
        ),
        _gate(
            "bucket_coverage",
            all(corpus["bucket_tokens"][name] >= plan["corpus"]["min_bucket_tokens"] for name in BUCKET_NAMES),
            corpus["bucket_tokens"],
            plan["corpus"]["min_bucket_tokens"],
            "scored tokens in early/mid/late context buckets",
        ),
        _gate(
            "logit_sample_coverage",
            samples_ok,
            {"samples": len(corpus["samples"]), "buckets": sample_buckets},
            {"min_samples": plan["samples"]["min_logit_samples"], "min_per_bucket": plan["samples"]["min_per_bucket"]},
            "full-vocabulary logit samples across context buckets in every arm",
        ),
        _gate(
            "weights_and_flags_pinned",
            all(arm["pins"] == plan["pins"] for arm in arms.values()),
            plan["pins"],
            plan["pins"],
            "arms share identical model weights/config/index/tokenizer/binary/metallib pins; flags are explicit",
        ),
        _gate(
            "nonfinite_free",
            nonfinite_ok,
            nonfinite_total,
            0,
            "NaN/Inf records and logit values across all arms",
        ),
        _gate(
            "logit_recompute_consistent",
            recompute_ok,
            {name: {"consistent": check["consistent"], "max_nll_recompute_error": check["max_nll_recompute_error"]}
             for name, check in recompute.items()},
            thresholds["nll_recompute_tolerance"],
            "sampled full-vocabulary logits reproduce recorded argmax and NLL within tolerance",
        ),
        _gate(
            "route_counters_executed",
            counters_ok,
            counters_detail,
            "planned counters > 0 on candidate; all counters == 0 on legacy/control and unrelated flags",
            "asserts the candidate kernels ran and the parent rollback path ran the parent kernels",
        ),
        _gate(
            "control_exact",
            control["exact"],
            control,
            {"exact": True},
            "legacy arm repeated as control must match bit for bit",
        ),
        _gate(
            "mean_nll_delta",
            mean_delta_ok,
            mean_delta,
            thresholds["max_abs_mean_nll_delta"],
            "candidate minus legacy teacher-forced mean NLL (nats/token)",
        ),
        _gate(
            "bucket_nll_delta",
            bucket_ok,
            {name: bucket_deltas[name]["mean_nll_delta"] for name in BUCKET_NAMES},
            thresholds["max_abs_bucket_nll_delta"],
            "candidate minus legacy mean NLL per early/mid/late context bucket",
        ),
        _gate(
            "max_logit_error",
            max_logit_ok,
            max_logit,
            thresholds["max_abs_logit_error"],
            "max |candidate - legacy| full-vocabulary logit error at sampled positions",
        ),
        _gate(
            "argmax_mismatch_rate",
            rate_ok,
            rate,
            thresholds["max_argmax_mismatch_rate"],
            "teacher-forced top-1 mismatch rate over the corpus",
        ),
        _gate(
            "non_near_tie_argmax_mismatches",
            non_near_ok,
            non_near,
            thresholds["max_non_near_tie_argmax_mismatches"],
            "top-1 mismatches where legacy top-two margin exceeded near_tie_margin",
        ),
    ]
    return gates


def verdict_from_gates(plan, gates):
    synthetic = plan["synthetic"]
    control = next(gate for gate in gates if gate["name"] == "control_exact")
    if not control["passed"]:
        return "SYNTHETIC_HARNESS_INCONCLUSIVE" if synthetic else "INCONCLUSIVE_UNSTABLE_CONTROL"
    if all(gate["passed"] for gate in gates):
        return "SYNTHETIC_HARNESS_PASS" if synthetic else "QUALITY_NEUTRAL"
    return "SYNTHETIC_HARNESS_REJECT" if synthetic else "QUALITY_REJECTED"


def _corpus_public(corpus, plan):
    public = {
        "scored_tokens": corpus["scored_tokens"],
        "bucket_tokens": corpus["bucket_tokens"],
        "synthetic": plan["synthetic"],
        "documents": [
            {
                "name": doc["name"],
                "kind": doc["kind"],
                "prefix_tokens": doc["prefix_tokens"],
                "token_count": doc["token_count"],
                "scored_tokens": doc["scored_tokens"],
            }
            for doc in corpus["documents"]
        ],
        "samples": [
            {
                "doc": sample["doc"],
                "index": sample["index"],
                "context_length": sample["context_length"],
                "bucket": sample["bucket"],
            }
            for sample in corpus["samples"]
        ],
    }
    source = corpus["raw"].get("source", {})
    for key in ("dataset", "revision", "split", "tokenizer", "tokenizer_sha256", "fixture"):
        if key in source:
            public[f"source_{key}"] = source[key]
    return public


def build_receipt(plan, corpus, arms, metrics, gates, input_digests):
    verdict = verdict_from_gates(plan, gates)
    synthetic = plan["synthetic"]
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "plan_id": plan["plan_id"],
        "plan_sha256": plan["plan_sha256"],
        "evidence_kind": plan["evidence_kind"],
        "synthetic": synthetic,
        "synthetic_harness_only": synthetic,
        "verdict": verdict,
        "quality_proven": verdict == "QUALITY_NEUTRAL",
        "qualifies_real_weights": False,
        "on_ready": False,
        "model_type": plan["candidate"]["model_type"],
        "candidate": plan["candidate"]["name"],
        "flags": plan["candidate"]["flags"],
        "machine": plan["machine"],
        "pins": plan["pins"],
        "thresholds": plan["thresholds"],
        "corpus": _corpus_public(corpus, plan),
        "input_digests": input_digests,
        "metrics": metrics,
        "gates": gates,
        "notes": [
            "Quality proof only: teacher-forced NLL/perplexity, sampled full-vocabulary logit error, "
            "first greedy divergence and control-arm repeatability.",
            "Synthetic receipts are harness self-tests and never qualify real weights.",
            "ON-readiness additionally requires separate speed/ABBA evidence and owner review; this harness never approves a flip.",
        ],
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    return receipt


def prove_round(plan_path, round_dir):
    plan = load_plan(plan_path)
    round_dir = Path(round_dir)
    pins_path = round_dir / "pins.json"
    require(pins_path.is_file(), f"missing round pins file: {pins_path}")
    round_pins = read_json(pins_path)
    require(round_pins == plan["pins"], "round/pins.json does not match plan.pins")
    corpus_path = round_dir / "tokens.json"
    require(corpus_path.is_file(), f"missing tokens file: {corpus_path}")
    corpus = load_corpus(corpus_path, plan)
    arms = {}
    for arm_name in ARM_NAMES:
        arm_path = round_dir / f"{arm_name}.json"
        require(arm_path.is_file(), f"missing {arm_name} arm observation: {arm_path}")
        arms[arm_name] = load_arm(arm_path, arm_name, plan, corpus)
    vocab = arms["candidate"]["vocabulary_size"]
    require(all(arm["vocabulary_size"] == vocab for arm in arms.values()),
            "all arms must share vocabulary_size")
    metrics = compute_metrics(plan, corpus, arms)
    gates = evaluate_gates(plan, corpus, arms, metrics)
    input_digests = {
        "plan_sha256": plan["plan_sha256"],
        "tokens_sha256": corpus["sha256"],
        "pins_sha256": sha256_file(pins_path),
        "arm_files": {name: {"path": f"{name}.json", "sha256": arms[name]["sha256"]} for name in ARM_NAMES},
        "logit_samples": {
            name: [
                {"doc": key[0], "index": key[1], "path": sample["path"], "sha256": sample["sha256"]}
                for key, sample in sorted(arms[name]["samples"].items())
            ]
            for name in ARM_NAMES
        },
    }
    return build_receipt(plan, corpus, arms, metrics, gates, input_digests)


def prove_and_write(plan_path, round_dir, out_path):
    receipt = prove_round(plan_path, round_dir)
    write_json(out_path, receipt)
    return receipt


def _validate_receipt_shape(receipt):
    require(isinstance(receipt, dict), "receipt must be a JSON object")
    require(set(receipt) == set(RECEIPT_KEYS),
            f"receipt keys must be exactly {list(RECEIPT_KEYS)}")
    require(receipt.get("schema") == RECEIPT_SCHEMA, f"receipt schema must be {RECEIPT_SCHEMA}")
    require(isinstance(receipt.get("plan_id"), str) and receipt["plan_id"].strip() != "",
            "receipt.plan_id must be a nonempty string")
    require(isinstance(receipt.get("plan_sha256"), str) and len(receipt["plan_sha256"]) == 64,
            "receipt.plan_sha256 must be 64 hex")
    require(isinstance(receipt.get("machine"), dict) and set(receipt["machine"]) == {"chip", "lane", "gpu_lock_owner"},
            "receipt.machine must carry chip, lane and gpu_lock_owner")
    require(isinstance(receipt.get("pins"), dict), "receipt.pins must be an object")
    require(isinstance(receipt.get("corpus"), dict), "receipt.corpus must be an object")
    require(isinstance(receipt.get("metrics"), dict), "receipt.metrics must be an object")
    require(isinstance(receipt.get("thresholds"), dict), "receipt.thresholds must be an object")
    require(isinstance(receipt.get("flags"), list) and receipt["flags"], "receipt.flags must be a nonempty list")
    require(isinstance(receipt.get("qualifies_real_weights"), bool) and receipt["qualifies_real_weights"] is False,
            "receipt must not claim real-weight qualification")
    require(isinstance(receipt.get("on_ready"), bool) and receipt["on_ready"] is False,
            "receipt must not claim ON-readiness")
    synthetic = receipt.get("synthetic")
    require(isinstance(synthetic, bool), "receipt.synthetic must be bool")
    require(receipt.get("evidence_kind") == ("synthetic" if synthetic else "real_model"),
            "receipt.evidence_kind disagrees with synthetic flag")
    require(receipt.get("synthetic_harness_only") is synthetic,
            "receipt.synthetic_harness_only disagrees with synthetic flag")
    gates = receipt.get("gates")
    require(isinstance(gates, list) and len(gates) == len(GATE_NAMES), "receipt.gates has the wrong length")
    names = []
    for gate in gates:
        require(isinstance(gate, dict) and set(gate) == set(GATE_KEYS),
                f"each receipt gate must have exactly {list(GATE_KEYS)}")
        require(isinstance(gate["name"], str), "gate.name must be a string")
        require(isinstance(gate["passed"], bool), "gate.passed must be bool")
        names.append(gate["name"])
    require(len(set(names)) == len(names) and set(names) == set(GATE_NAMES),
            f"receipt.gates must name the complete gate set exactly {list(GATE_NAMES)}")
    control = next(gate for gate in gates if gate["name"] == "control_exact")
    all_ok = all(gate["passed"] is True for gate in gates)
    expected = (
        ("SYNTHETIC_HARNESS_INCONCLUSIVE" if synthetic else "INCONCLUSIVE_UNSTABLE_CONTROL")
        if control["passed"] is False
        else ("SYNTHETIC_HARNESS_PASS" if synthetic else "QUALITY_NEUTRAL")
        if all_ok
        else ("SYNTHETIC_HARNESS_REJECT" if synthetic else "QUALITY_REJECTED")
    )
    require(receipt.get("verdict") == expected, "receipt.verdict disagrees with its gates")
    require(receipt.get("quality_proven") is (expected == "QUALITY_NEUTRAL"),
            "receipt.quality_proven disagrees with verdict")


def verify_receipt(receipt, plan_path, round_dir):
    require(plan_path is not None and round_dir is not None,
            "verify-receipt requires both --plan and --round for fresh recomputation")
    _validate_receipt_shape(receipt)
    require("receipt_sha256" in receipt, "receipt missing receipt_sha256")
    body = dict(receipt)
    recorded = body.pop("receipt_sha256")
    require(canonical_sha256(body) == recorded, "receipt_sha256 does not match receipt body")
    rebuilt = prove_round(plan_path, round_dir)
    require(rebuilt == receipt, "receipt does not match a fresh proof of the supplied plan and round")
    return True
