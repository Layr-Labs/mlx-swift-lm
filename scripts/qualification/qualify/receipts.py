"""Receipt and command-metrics validation for qualification samples."""
from __future__ import annotations

import re
import statistics
from pathlib import Path

from .common import (
    SHA256,
    QualifyError,
    canonical_sha256,
    is_finite_number,
    is_int,
    is_positive_number,
    read_json,
    require,
    sha256_file,
    token_list_sha256,
)

CAMPAIGN_REQUIRED = (
    "schemaVersion",
    "modelPath",
    "modelRevision",
    "sourceRevision",
    "mlxSwiftRevision",
    "profile",
    "promptSHA256",
    "promptTokenIDs",
    "generatedTokenIDs",
    "requestedGeneratedTokens",
    "generatedText",
    "phaseMetrics",
    "prefillChunk",
    "mtpDepth",
    "routeSummary",
    "gpuLockOwner",
    "peakMemoryBytes",
)
MTP_ROUTE = re.compile(
    r"^inline-fixed-k(?P<depth>\d+),verify=(?P<verify>[a-z_]+),"
    r"rounds=(?P<rounds>\d+),proposed=(?P<proposed>\d+),"
    r"accepted=(?P<accepted>\d+),emitted=(?P<emitted>\d+)$"
)
PARITIES = ("fast", "byte-exact")
VERIFY_MODE = {"fast": "rectangular", "byte-exact": "rectangular_exact"}
VERIFY_ROUTE = {
    "fast": "rectangular-target-authoritative",
    "byte-exact": "rectangular-timewise-byte-exact",
}


def campaign_command(plan, cell, arm, receipt_path, gpu_lock_owner="big-05"):
    sdk = plan["sdk"]
    argv = [
        sdk["bench_binary"],
        "--model",
        str(Path(plan["model"]["path"]).resolve()),
        "--mode",
        "perf",
        "--prompt-file",
        str(Path(plan["prompt"]["path"]).resolve()),
        "--steps",
        str(cell["steps"]),
        "--kv-gb",
        str(cell.get("kv_gb", 16)),
        "--receipt",
        str(receipt_path),
        "--profile",
        arm["profile"],
        "--mtp-depth",
        str(arm["mtp_depth"]),
        "--prefill-chunk",
        str(arm["prefill_chunk"]),
        "--model-revision",
        plan["model"]["revision"],
        "--mlx-swift-revision",
        sdk["mlx_swift_commit"],
        "--gpu-lock-owner",
        gpu_lock_owner,
        "--label",
        f"{plan['plan_id']}/{cell['id']}/{arm['label']}",
    ]
    if arm["solo_stripe"] is not None:
        argv.extend(["--solo-stripe", str(arm["solo_stripe"])])
    if arm["output_parity"] is not None:
        argv.extend(["--output-parity", arm["output_parity"]])
    return argv


def route_expectations(route_text, arm):
    missing = [token for token in arm.get("expect_route_contains", []) if token not in route_text]
    return len(missing) == 0, missing


def validate_campaign_receipt(receipt_path, plan, cell, arm, bench_revision_value):
    receipt = read_json(receipt_path)
    require(isinstance(receipt, dict), "campaign receipt must be an object")
    for key in CAMPAIGN_REQUIRED:
        require(key in receipt, f"campaign receipt missing {key}")
    require(receipt.get("schemaVersion") == 2, "campaign receipt schemaVersion must be 2")
    model_path = str(Path(plan["model"]["path"]).resolve())
    require(str(Path(str(receipt["modelPath"])).resolve()) == model_path, "receipt modelPath mismatch")
    require(receipt["modelRevision"] == plan["model"]["revision"], "receipt modelRevision mismatch")
    source_revision = receipt["sourceRevision"]
    require(isinstance(source_revision, str) and re.fullmatch(r"[0-9a-f]{7,64}", source_revision) is not None,
            "receipt sourceRevision invalid")
    require(source_revision == bench_revision_value, "receipt sourceRevision differs from bench build revision")
    require(plan["sdk"]["commit"].startswith(source_revision), "bench build revision differs from pinned commit")
    require(receipt["mlxSwiftRevision"] == plan["sdk"]["mlx_swift_commit"], "receipt mlxSwiftRevision mismatch")
    require(receipt["profile"] == arm["profile"], "receipt profile mismatch")
    require(receipt["promptSHA256"] == plan["prompt"]["sha256"], "receipt promptSHA256 mismatch")
    prompt_ids = receipt["promptTokenIDs"]
    generated_ids = receipt["generatedTokenIDs"]
    require(isinstance(prompt_ids, list) and all(is_int(v) for v in prompt_ids)
            and 80 <= len(prompt_ids) <= 70_000, "receipt promptTokenIDs invalid")
    require(plan["prompt"]["min_tokens"] <= len(prompt_ids) <= plan["prompt"]["max_tokens"],
            "receipt prompt token count outside plan prompt bucket")
    require(isinstance(generated_ids, list) and all(is_int(v) for v in generated_ids),
            "receipt generatedTokenIDs invalid")
    require(isinstance(receipt["generatedText"], str), "receipt generatedText invalid")
    require(receipt["requestedGeneratedTokens"] == cell["steps"], "receipt requestedGeneratedTokens mismatch")
    require(len(generated_ids) == cell["steps"], "receipt generatedTokenIDs length mismatch")
    phase = receipt["phaseMetrics"]
    require(isinstance(phase, dict), "receipt phaseMetrics must be an object")
    for key in ("promptTokens", "submittedAt", "firstTokenAt", "lastTokenAt", "generatedTokens"):
        require(key in phase, f"receipt phaseMetrics missing {key}")
    require(phase["promptTokens"] == len(prompt_ids), "receipt phaseMetrics.promptTokens mismatch")
    require(phase["generatedTokens"] == len(generated_ids), "receipt phaseMetrics.generatedTokens mismatch")
    submitted, first, last = phase["submittedAt"], phase["firstTokenAt"], phase["lastTokenAt"]
    require(all(is_finite_number(value) for value in (submitted, first, last)), "receipt timestamps invalid")
    require(submitted > 0 and first >= submitted and last > first, "receipt timestamp ordering invalid")
    require(receipt["prefillChunk"] == arm["prefill_chunk"], "receipt prefillChunk mismatch")
    require(receipt.get("soloStripe") == arm["solo_stripe"], "receipt soloStripe mismatch")
    require(receipt["mtpDepth"] == arm["mtp_depth"], "receipt mtpDepth mismatch")
    if arm["mtp_depth"] > 0:
        require(arm["output_parity"] in PARITIES, "MTP arm requires explicit output_parity")
        require(receipt.get("outputParity") == arm["output_parity"],
                "receipt outputParity requires explicit matching output_parity")
        require(receipt.get("verificationRoute") == VERIFY_ROUTE[arm["output_parity"]],
                "receipt verificationRoute mismatch")
    else:
        require(receipt.get("outputParity") is None and receipt.get("verificationRoute") is None,
                "non-MTP receipt cannot claim output parity")
    require(isinstance(receipt["gpuLockOwner"], str) and receipt["gpuLockOwner"].strip() != "",
            "receipt gpuLockOwner missing")
    peak = receipt["peakMemoryBytes"]
    require(is_int(peak) and peak > 0, "receipt peakMemoryBytes invalid")
    route_summary = receipt["routeSummary"]
    require(isinstance(route_summary, dict) and all(
        isinstance(key, str) and isinstance(value, str) for key, value in route_summary.items()),
        "receipt routeSummary invalid")
    for key in ("engine", "target", "prefill", "decode", "mtp"):
        require(key in route_summary, f"receipt routeSummary missing {key}")
    mtp_route = route_summary["mtp"]
    if arm["mtp_depth"] > 0:
        match = MTP_ROUTE.fullmatch(mtp_route)
        require(match is not None, "receipt MTP route summary malformed")
        require(int(match.group("depth")) == arm["mtp_depth"], "receipt MTP depth summary mismatch")
        require(arm["output_parity"] in VERIFY_MODE, "MTP arm requires explicit output_parity")
        require(match.group("verify") == VERIFY_MODE[arm["output_parity"]], "receipt MTP verifier mismatch")
        require(int(match.group("rounds")) > 0 and int(match.group("proposed")) > 0
                and int(match.group("emitted")) > 0, "requested MTP did not actually run")
        require(route_summary.get("outputParity") == arm["output_parity"],
                "receipt route outputParity mismatch")
        require(route_summary.get("verificationRoute") == VERIFY_ROUTE[arm["output_parity"]],
                "receipt route verificationRoute mismatch")
    else:
        require(mtp_route == "disabled", "non-MTP receipt reports MTP activity")
    route_text = "; ".join(f"{key}={value}" for key, value in sorted(route_summary.items()))
    route_ok, missing = route_expectations(route_text, arm)
    decode_tps = (len(generated_ids) - 1) / (last - first)
    prefill_tps = len(prompt_ids) / (first - submitted)
    ttft_ms = (first - submitted) * 1e3
    require(is_positive_number(decode_tps) and is_positive_number(prefill_tps) and is_positive_number(ttft_ms),
            "receipt timings produce nonpositive metric")
    metrics = {
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "ttft_ms": ttft_ms,
        "peak_memory_bytes": peak,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated_ids),
    }
    return {
        "metrics": metrics,
        "token_sha256": token_list_sha256(generated_ids),
        "aux_token_sha256": None,
        "prompt_token_sha256": token_list_sha256(prompt_ids),
        "first_divergence_present": False,
        "route_summary": route_text,
        "feature_route_ok": route_ok,
        "missing_route_tokens": missing,
        "token_sha256_cold": None,
        "token_sha256_hit": None,
    }


def _metric_keys(metrics, keys, name):
    require(isinstance(metrics, dict), f"{name} metrics must be an object")
    extra = sorted(set(metrics) - set(keys))
    require(not extra, f"{name} metrics has unknown keys: {', '.join(extra)}")
    missing = sorted(set(keys) - set(metrics))
    require(not missing, f"{name} metrics missing keys: {', '.join(missing)}")


def validate_command_output(out_path, context, cell, arm, arm_key, plan):
    require(Path(out_path).is_file(), "command driver did not write metrics output")
    output = read_json(out_path)
    require(isinstance(output, dict), "command output must be an object")
    require(set(output) == {"schema_version", "cell", "arm", "kind", "context_sha256", "route_summary", "metrics"},
            "command output has unknown or missing top-level keys")
    require(output["schema_version"] == 1, "command output schema_version must be 1")
    require(output["cell"] == cell["id"], "command output cell mismatch")
    require(output["arm"] == arm_key, "command output arm mismatch")
    require(output["kind"] == cell["kind"], "command output kind mismatch")
    require(output["context_sha256"] == sha256_file(context), "command output context digest mismatch")
    require(isinstance(output["route_summary"], str), "command output route_summary must be a string")
    route_ok, missing = route_expectations(output["route_summary"], arm)
    metrics = output["metrics"]
    kind = cell["kind"]
    if kind in ("throughput", "parity"):
        keys = ("decode_tps", "prefill_tps", "ttft_ms", "peak_memory_bytes",
                "prompt_tokens", "generated_tokens", "token_sha256", "prompt_token_sha256")
        _metric_keys(metrics, keys, "throughput")
        for key in ("decode_tps", "prefill_tps", "ttft_ms"):
            require(is_positive_number(metrics[key]), f"command metrics {key} invalid")
        require(is_int(metrics["peak_memory_bytes"]) and metrics["peak_memory_bytes"] > 0,
                "command metrics peak_memory_bytes invalid")
        require(is_int(metrics["prompt_tokens"]) and metrics["prompt_tokens"] > 0, "command prompt_tokens invalid")
        require(plan["prompt"]["min_tokens"] <= metrics["prompt_tokens"] <= plan["prompt"]["max_tokens"],
                "command prompt token count outside plan prompt bucket")
        require(is_int(metrics["generated_tokens"]) and metrics["generated_tokens"] > 0,
                "command generated_tokens invalid")
        for key in ("token_sha256", "prompt_token_sha256"):
            require(isinstance(metrics[key], str) and SHA256.fullmatch(metrics[key]) is not None,
                    f"command metrics {key} invalid")
        return _validated(metrics, metrics["token_sha256"], None, metrics["prompt_token_sha256"],
                          False, output["route_summary"], route_ok, missing, None, None)
    if kind == "cache-hit":
        keys = ("cold_ttft_ms", "hit_ttft_ms", "hit_tokens", "prefix_tokens",
                "token_sha256_cold", "token_sha256_hit", "prompt_token_sha256",
                "peak_memory_bytes", "hit_observed", "first_divergence")
        _metric_keys(metrics, keys, "cache-hit")
        require(is_positive_number(metrics["cold_ttft_ms"]) and is_positive_number(metrics["hit_ttft_ms"]),
                "command cache-hit ttft invalid")
        require(is_int(metrics["hit_tokens"]) and metrics["hit_tokens"] > 0, "command hit_tokens invalid")
        require(is_int(metrics["prefix_tokens"]) and metrics["prefix_tokens"] >= metrics["hit_tokens"],
                "command prefix_tokens invalid")
        for key in ("token_sha256_cold", "token_sha256_hit", "prompt_token_sha256"):
            require(isinstance(metrics[key], str) and SHA256.fullmatch(metrics[key]) is not None,
                    f"command metrics {key} invalid")
        require(is_int(metrics["peak_memory_bytes"]) and metrics["peak_memory_bytes"] > 0,
                "command peak_memory_bytes invalid")
        require(isinstance(metrics["hit_observed"], bool), "command hit_observed must be boolean")
        divergence = metrics["first_divergence"]
        require(divergence is None or (is_int(divergence) and divergence >= 0),
                "command first_divergence must be null or a nonnegative integer")
        normalized = dict(metrics)
        normalized["hit_ratio"] = metrics["hit_tokens"] / float(metrics["prefix_tokens"])
        normalized["cold_over_hit_ttft"] = metrics["cold_ttft_ms"] / float(metrics["hit_ttft_ms"])
        return _validated(
            normalized, metrics["token_sha256_cold"], metrics["token_sha256_hit"],
            metrics["prompt_token_sha256"], divergence is not None,
            output["route_summary"], route_ok, missing,
            metrics["token_sha256_cold"], metrics["token_sha256_hit"])
    if kind == "contention":
        keys = ("incumbents", "solo_decode_tps", "solo_ttft_ms", "peak_memory_bytes", "arrivals")
        _metric_keys(metrics, keys, "contention")
        require(is_int(metrics["incumbents"]) and metrics["incumbents"] in (1, 3),
                "command contention incumbents invalid")
        require(metrics["incumbents"] == arm.get("incumbents", 1), "command contention incumbents mismatch")
        require(is_positive_number(metrics["solo_decode_tps"]) and is_positive_number(metrics["solo_ttft_ms"]),
                "command solo metrics invalid")
        require(is_int(metrics["peak_memory_bytes"]) and metrics["peak_memory_bytes"] > 0,
                "command peak_memory_bytes invalid")
        arrivals = metrics["arrivals"]
        require(isinstance(arrivals, list) and arrivals, "command contention arrivals missing")
        prompts = []
        for row in arrivals:
            require(isinstance(row, dict), "arrival row must be an object")
            row_keys = ("prompt_tokens", "new_ttft_ms", "overlap_decode_tps",
                        "worst_token_gap_ms", "e2e_tps", "aggregate_output_tps", "token_sha256")
            require(set(row) == set(row_keys), "arrival row has unknown or missing keys")
            require(is_int(row["prompt_tokens"]) and row["prompt_tokens"] > 0, "arrival prompt_tokens invalid")
            for key in ("new_ttft_ms", "overlap_decode_tps", "e2e_tps", "aggregate_output_tps"):
                require(is_positive_number(row[key]), f"arrival {key} invalid")
            require(is_finite_number(row["worst_token_gap_ms"]) and row["worst_token_gap_ms"] >= 0,
                    "arrival worst_token_gap_ms invalid")
            require(isinstance(row["token_sha256"], str) and SHA256.fullmatch(row["token_sha256"]) is not None,
                    "arrival token_sha256 invalid")
            prompts.append(row["prompt_tokens"])
        require(len(prompts) == len(set(prompts)), "duplicate arrival prompt_tokens")
        require(sorted(prompts) == sorted(cell["require_arrivals"]),
                "arrival prompt set differs from required arrivals")
        normalized = {
            "incumbents": metrics["incumbents"],
            "solo_decode_tps": metrics["solo_decode_tps"],
            "solo_ttft_ms": metrics["solo_ttft_ms"],
            "peak_memory_bytes": metrics["peak_memory_bytes"],
            "arrivals": arrivals,
            "aggregate_tps": statistics.fmean(row["aggregate_output_tps"] for row in arrivals),
            "new_ttft_ms": max(row["new_ttft_ms"] for row in arrivals),
            "worst_token_gap_ms": max(row["worst_token_gap_ms"] for row in arrivals),
            "overlap_decode_tps": min(row["overlap_decode_tps"] for row in arrivals),
            "e2e_tps": statistics.fmean(row["e2e_tps"] for row in arrivals),
        }
        token_digest = canonical_sha256(sorted((row["prompt_tokens"], row["token_sha256"]) for row in arrivals))
        return _validated(normalized, token_digest, None, None, False,
                          output["route_summary"], route_ok, missing, None, None)
    raise QualifyError(f"unsupported command cell kind: {kind}")


def _validated(metrics, token_sha, aux_token_sha, prompt_token_sha, divergence_present,
               route_summary, route_ok, missing, token_cold, token_hit):
    return {
        "metrics": metrics,
        "token_sha256": token_sha,
        "aux_token_sha256": aux_token_sha,
        "prompt_token_sha256": prompt_token_sha,
        "first_divergence_present": divergence_present,
        "route_summary": route_summary,
        "feature_route_ok": route_ok,
        "missing_route_tokens": missing,
        "token_sha256_cold": token_cold,
        "token_sha256_hit": token_hit,
    }
