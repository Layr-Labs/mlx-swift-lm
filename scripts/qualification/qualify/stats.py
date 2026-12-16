"""ABBA block statistics, gates and summary generation."""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .common import (
    QualifyError,
    canonical_sha256,
    is_finite_number,
    read_json,
    require,
    utc_now,
    write_json,
)
from .identity import identity_digest
from .plan import METRIC_DIRECTION, validate_plan


def _betacf(a, b, x):
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regbeta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    require(df > 0 and t >= 0, "invalid t or df")
    x = df / (df + t * t)
    return _regbeta(df / 2.0, 0.5, x)


def t_critical(df, alpha=0.05):
    require(df > 0, "df must be positive")
    require(0 < alpha < 1, "alpha must be in (0, 1)")
    lo, hi = 0.0, 1.0
    while t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
        require(hi < 1e9, "t critical search escaped")
    for _ in range(120):
        mid = (lo + hi) / 2.0
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def normal_quantile(p):
    return statistics.NormalDist().inv_cdf(p)


def sign_test_p(ratios):
    nonzero = [r for r in ratios if r != 1.0 and r > 0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    above = sum(1 for r in nonzero if r > 1.0)
    below = n - above
    tail = min(above, below)
    p = 2.0 * sum(math.comb(n, k) for k in range(0, tail + 1)) / float(2 ** n)
    return min(1.0, p)


def ratio_stats(ratios, alpha=0.05):
    require(isinstance(ratios, list) and ratios, "ratios must be nonempty")
    require(all(is_finite_number(r) and r > 0 for r in ratios), "ratios must be finite positive")
    n = len(ratios)
    logs = [math.log(r) for r in ratios]
    mean_log = statistics.fmean(logs)
    point = math.exp(mean_log)
    if n >= 2:
        sd = statistics.stdev(logs)
        se = sd / math.sqrt(n)
    else:
        sd, se = 0.0, 0.0
    df = n - 1
    if n >= 2 and sd == 0.0:
        established = n >= 6
        low = high = point
    elif n >= 2:
        crit = t_critical(df, alpha)
        low = math.exp(mean_log - crit * se)
        high = math.exp(mean_log + crit * se)
        established = True
    else:
        low = high = point
        established = False
    if se > 0:
        mde = math.exp((normal_quantile(1 - alpha / 2.0) + normal_quantile(0.8)) * se)
    else:
        mde = 1.0
    return {
        "n_blocks": n,
        "paired_ratios": ratios,
        "point": point,
        "geometric_mean_ratio": point,
        "median_of_ratios": statistics.median(ratios),
        "log_t_ci": {
            "df": df,
            "low": low,
            "high": high,
            "established": established,
            "zero_variance": n >= 2 and sd == 0.0,
            "alpha": alpha,
        },
        "ci_low": low,
        "ci_high": high,
        "ci_established": established,
        "sign_test_p": sign_test_p(ratios),
        "mde_ratio_approx": mde,
    }


def _scalar_metrics(metrics):
    return {
        key: value
        for key, value in metrics.items()
        if is_finite_number(value) and not isinstance(value, bool)
    }


def _median_or_none(values):
    return statistics.median(values) if values else None


def _load_samples(run_dir):
    samples_path = Path(run_dir) / "samples.jsonl"
    samples = []
    if not samples_path.is_file():
        return samples
    with open(samples_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise QualifyError(f"invalid sample row at line {line_number}: {error.msg}") from error
    return samples


def _summarize_cell(cell, samples, manifest):
    nonwarm = [sample for sample in samples if not sample.get("warmup")]
    if cell.get("status") == "blocked":
        return {
            "id": cell["id"],
            "bet": cell["bet"],
            "kind": cell["kind"],
            "driver": cell["driver"],
            "primary_metric": cell["primary_metric"],
            "direction": METRIC_DIRECTION[cell["primary_metric"]],
            "verdict": "BLOCKED",
            "errors": [cell.get("blocker", "blocked")],
            "confounds": [],
            "gates": {},
            "speedup": None,
            "arm_summary": {},
            "token_sha256": None,
            "aux_token_sha256": None,
            "prompt_token_sha256": None,
            "samples": 0,
            "valid_samples": 0,
            "blocks": cell["blocks"],
            "gates_spec": cell["gates"],
            "warmup_samples": cell.get("warmup_samples", 0),
        }
    errors = []
    gates = {}
    expected_slots = cell["blocks"] * 4
    if len(nonwarm) != expected_slots:
        errors.append(f"incomplete schedule: expected {expected_slots} samples, found {len(nonwarm)}")
    for sample in nonwarm:
        if sample.get("exit_code") != 0:
            errors.append(f"sample {sample.get('index')} exited {sample.get('exit_code')}")
        if not sample.get("valid", False):
            errors.append(f"sample {sample.get('index')} invalid: {sample.get('validation_error', 'unknown')}")
        if not sample.get("identity_recheck_ok", False):
            errors.append(f"sample {sample.get('index')} identity changed during run")
        if sample.get("identity_sha256") != manifest.get("identity_sha256"):
            errors.append(f"sample {sample.get('index')} identity differs from manifest")
    valid_samples = [s for s in nonwarm if s.get("valid") and not errors]
    if len(valid_samples) != len(nonwarm):
        valid_samples = []
    primary = cell["primary_metric"]
    direction = METRIC_DIRECTION[primary]
    arms = cell["arms"]
    arm_values = {arm: [] for arm in ("A", "B")}
    block_values = {arm: defaultdict(list) for arm in ("A", "B")}
    if valid_samples:
        for sample in valid_samples:
            value = sample.get("metrics", {}).get(primary)
            if not is_finite_number(value) or value <= 0:
                errors.append(f"sample {sample.get('index')} has invalid primary metric {primary}")
                continue
            arm_values[sample["arm"]].append(value)
            block_values[sample["arm"]][sample["block"]].append(value)
    ratios = []
    speedup = None
    for block in range(cell["blocks"]):
        a_slots = block_values["A"].get(block, [])
        b_slots = block_values["B"].get(block, [])
        if len(a_slots) == 2 and len(b_slots) == 2:
            a_block = statistics.median(a_slots)
            b_block = statistics.median(b_slots)
            if a_block > 0 and b_block > 0:
                ratios.append(b_block / a_block if direction == "higher" else a_block / b_block)
    if len(ratios) == cell["blocks"] and ratios:
        speedup = ratio_stats(ratios)
    # Exactness gates.
    tokens = [s.get("token_sha256") for s in nonwarm]
    aux = [s.get("aux_token_sha256") for s in nonwarm if s.get("aux_token_sha256") is not None]
    prompt_tokens = [s.get("prompt_token_sha256") for s in nonwarm if s.get("prompt_token_sha256") is not None]
    divergence = any(s.get("first_divergence_present") for s in nonwarm)
    exact_pass = bool(nonwarm) and all(t is not None for t in tokens) and len(set(tokens)) == 1
    exact_detail = "all samples emit identical token digest"
    if not exact_pass:
        exact_detail = "token digests missing or differ across arms/repeats"
    if aux and len(set(aux)) != 1:
        exact_pass = False
        exact_detail = "secondary (cache-hit) token digest differs"
    if aux and tokens and any(a != tokens[0] for a in aux):
        exact_pass = False
        exact_detail = "cold and cache-hit token digests differ"
    if prompt_tokens and len(set(prompt_tokens)) != 1:
        exact_pass = False
        exact_detail = "prompt token digest differs across samples"
    if divergence:
        exact_pass = False
        exact_detail = "first_divergence is present"
    gates["exact_tokens"] = {"pass": exact_pass, "detail": exact_detail}
    feature_ok = bool(nonwarm) and all(s.get("feature_route_ok") for s in nonwarm)
    missing = sorted({token for s in nonwarm for token in s.get("missing_route_tokens", [])})
    gates["feature_engaged"] = {
        "pass": feature_ok,
        "detail": "route expectations satisfied" if feature_ok
        else f"route expectations missing: {', '.join(missing) if missing else 'sample route missing'}",
    }
    for arm in ("A", "B"):
        arm_sample = [s for s in nonwarm if s["arm"] == arm]
        arm_route_ok = bool(arm_sample) and all(s.get("feature_route_ok") for s in arm_sample)
        if not arm_route_ok:
            arm_missing = sorted({token for s in arm_sample for token in s.get("missing_route_tokens", [])})
            gates["feature_engaged"]["detail"] = (
                f"arm {arm} route missing: {', '.join(arm_missing) if arm_missing else 'no samples'}")
    # Arm metric summaries.
    arm_summary = {}
    for arm in ("A", "B"):
        rows = [s for s in nonwarm if s["arm"] == arm and s.get("valid")]
        scalars = [_scalar_metrics(s.get("metrics", {})) for s in rows]
        keys = sorted({key for row in scalars for key in row})
        arm_summary[arm] = {key: _median_or_none([row[key] for row in scalars if key in row]) for key in keys}
        peaks = [row.get("peak_memory_bytes") for row in scalars if "peak_memory_bytes" in row]
        arm_summary[arm]["peak_memory_max_bytes"] = max(peaks) if peaks else None
    # Numeric gates.
    min_speedup = cell["gates"]["min_speedup"]
    point_pass = speedup is not None and speedup["point"] >= min_speedup
    ci_threshold = cell["gates"].get("ci_lower_min", min_speedup)
    ci_pass = speedup is not None and speedup["ci_established"] and speedup["ci_low"] >= ci_threshold
    gates["min_speedup"] = {
        "pass": bool(point_pass),
        "detail": f"point {speedup['point']:.4f}" if speedup else "speedup not computable",
    }
    gates["ci_lower"] = {
        "pass": ci_pass,
        "detail": (
            f"CI low {speedup['ci_low']:.4f} vs {ci_threshold:.4f}"
            if speedup and speedup["ci_established"] else "CI not established"
        ),
    }
    if not point_pass and speedup is not None and min_speedup > 0:
        errors.append(f"speedup {speedup['point']:.4f} below minimum {min_speedup}")
    if "min_hit_ratio" in cell["gates"]:
        b_rows = [s for s in nonwarm if s["arm"] == "B" and s.get("valid")]
        hit_observed = bool(b_rows) and all(s["metrics"].get("hit_observed") is True for s in b_rows)
        gates["hit_observed"] = {
            "pass": hit_observed,
            "detail": "candidate arm observed prefix hit" if hit_observed else "candidate arm did not observe a hit",
        }
        ratios_hit = [s["metrics"].get("hit_ratio") for s in b_rows if is_finite_number(s["metrics"].get("hit_ratio"))]
        value = _median_or_none(ratios_hit)
        threshold = cell["gates"]["min_hit_ratio"]
        gates["min_hit_ratio"] = {
            "pass": hit_observed and value is not None and value >= threshold,
            "detail": f"median hit ratio {value:.4f} vs {threshold:.4f}" if value is not None else "missing hit ratio",
        }
    elif cell["kind"] == "cache-hit":
        b_rows = [s for s in nonwarm if s["arm"] == "B" and s.get("valid")]
        hit_observed = bool(b_rows) and all(s["metrics"].get("hit_observed") is True for s in b_rows)
        gates["hit_observed"] = {
            "pass": hit_observed,
            "detail": "candidate arm observed prefix hit" if hit_observed else "candidate arm did not observe a hit",
        }
    if "min_cache_speedup" in cell["gates"]:
        b_rows = [s for s in nonwarm if s["arm"] == "B" and s.get("valid")]
        ratios_hit = [s["metrics"].get("cold_over_hit_ttft") for s in b_rows
                      if is_finite_number(s["metrics"].get("cold_over_hit_ttft"))]
        value = _median_or_none(ratios_hit)
        threshold = cell["gates"]["min_cache_speedup"]
        gates["min_cache_speedup"] = {
            "pass": value is not None and value >= threshold,
            "detail": f"median cold/hit TTFT {value:.4f} vs {threshold:.4f}" if value is not None else "missing cache speedup",
        }
    if "max_worst_token_gap_ms" in cell["gates"]:
        b_rows = [s for s in nonwarm if s["arm"] == "B" and s.get("valid")]
        gaps = [row.get("worst_token_gap_ms") for s in b_rows for row in s["metrics"].get("arrivals", [])]
        value = max(gaps) if gaps else None
        threshold = cell["gates"]["max_worst_token_gap_ms"]
        gates["max_worst_token_gap_ms"] = {
            "pass": value is not None and value <= threshold,
            "detail": f"worst gap {value:.2f} ms vs max {threshold:.2f} ms" if value is not None else "missing gaps",
        }
    if "min_overlap_ratio" in cell["gates"]:
        b_rows = [s for s in nonwarm if s["arm"] == "B" and s.get("valid")]
        values = []
        for sample in b_rows:
            solo = sample["metrics"].get("solo_decode_tps")
            if not is_finite_number(solo) or solo <= 0:
                continue
            for row in sample["metrics"].get("arrivals", []):
                values.append(row.get("overlap_decode_tps", 0) / solo)
        value = min(values) if values else None
        threshold = cell["gates"]["min_overlap_ratio"]
        gates["min_overlap_ratio"] = {
            "pass": value is not None and value >= threshold,
            "detail": f"min overlap/solo {value:.4f} vs {threshold:.4f}" if value is not None else "missing overlap ratios",
        }
    if "min_solo_regression" in cell["gates"]:
        a_solo = [s["metrics"].get("solo_decode_tps") for s in nonwarm if s["arm"] == "A" and s.get("valid")]
        b_solo = [s["metrics"].get("solo_decode_tps") for s in nonwarm if s["arm"] == "B" and s.get("valid")]
        a_med = _median_or_none([v for v in a_solo if is_finite_number(v) and v > 0])
        b_med = _median_or_none([v for v in b_solo if is_finite_number(v) and v > 0])
        ratio = (b_med / a_med) if (a_med and b_med) else None
        threshold = cell["gates"]["min_solo_regression"]
        gates["min_solo_regression"] = {
            "pass": ratio is not None and ratio >= threshold,
            "detail": f"solo B/A {ratio:.4f} vs {threshold:.4f}" if ratio is not None else "missing solo metrics",
        }
    if "max_peak_memory_ratio" in cell["gates"]:
        a_peak = arm_summary["A"].get("peak_memory_max_bytes")
        b_peak = arm_summary["B"].get("peak_memory_max_bytes")
        ratio = (b_peak / a_peak) if (a_peak and b_peak) else None
        threshold = cell["gates"]["max_peak_memory_ratio"]
        gates["max_peak_memory_ratio"] = {
            "pass": ratio is not None and ratio <= threshold,
            "detail": f"peak B/A {ratio:.4f} vs max {threshold:.4f}" if ratio is not None else "missing peak memory",
        }
    # Confound checks.
    confounds = []
    if cell.get("resource") == "gpu":
        for sample in nonwarm:
            if sample.get("host_before_failures") or sample.get("host_after_failures"):
                confounds.append(f"sample {sample.get('index')} host guard failure")
    if cell.get("resource") == "cpu-light":
        for sample in nonwarm:
            if sample.get("provider_blocker_during"):
                confounds.append(f"sample {sample.get('index')} provider process appeared")
    loads = [s.get("host_load_before") for s in nonwarm if is_finite_number(s.get("host_load_before"))]
    if loads and min(loads) > 0 and max(loads) / min(loads) > 1.5:
        confounds.append("host load drift above 50%")
    arm_loads = {}
    for arm in ("A", "B"):
        values = [s.get("host_load_before") for s in nonwarm
                  if s["arm"] == arm and is_finite_number(s.get("host_load_before"))]
        arm_loads[arm] = statistics.fmean(values) if values else 0.0
    if max(arm_loads.values()) > 0:
        imbalance = abs(arm_loads["A"] - arm_loads["B"]) / max(arm_loads["A"], arm_loads["B"])
        if imbalance > 0.2:
            confounds.append("arm load imbalance above 20%")
    prereq_fail = not (gates["exact_tokens"]["pass"] and gates["feature_engaged"]["pass"])
    hard_gate_fail = gates["min_speedup"]["pass"] is False or any(
        entry.get("pass") is False
        for key, entry in gates.items()
        if key not in ("exact_tokens", "feature_engaged", "ci_lower", "min_speedup")
    )
    if confounds:
        verdict = "CONFOUNDED_RERUN"
    elif errors or prereq_fail or hard_gate_fail:
        verdict = "NOT_VALIDATED"
    elif gates["ci_lower"]["pass"] is False or (
        speedup is not None and not speedup["ci_established"]
    ):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "VALIDATED"
    prompt_counts = [s.get("metrics", {}).get("prompt_tokens") for s in nonwarm
                     if s.get("valid") and is_finite_number(s.get("metrics", {}).get("prompt_tokens"))]
    return {
        "id": cell["id"],
        "bet": cell["bet"],
        "kind": cell["kind"],
        "driver": cell["driver"],
        "primary_metric": primary,
        "direction": direction,
        "verdict": verdict,
        "errors": errors,
        "confounds": confounds,
        "gates": gates,
        "speedup": speedup,
        "arm_summary": arm_summary,
        "token_sha256": tokens[0] if tokens and tokens[0] else None,
        "aux_token_sha256": aux[0] if aux else None,
        "prompt_token_sha256": prompt_tokens[0] if prompt_tokens else None,
        "samples": len(nonwarm),
        "valid_samples": len(valid_samples),
        "blocks": cell["blocks"],
        "prompt_tokens": min(prompt_counts) if prompt_counts else None,
        "gates_spec": cell["gates"],
        "warmup_samples": cell.get("warmup_samples", 0),
    }


def _validate_manifest(manifest, run_dir):
    require(isinstance(manifest, dict), "manifest must be an object")
    require(manifest.get("schema_version") == 1, "manifest schema_version must be 1")
    require(manifest.get("kind") == "bigbet_qualification_manifest", "manifest kind mismatch")
    require(manifest.get("execute") is True, "manifest does not record an executed run")
    require(isinstance(manifest.get("plan"), dict), "manifest plan missing")
    plan = validate_plan(manifest["plan"])
    require(canonical_sha256(plan) == manifest.get("plan_sha256"),
            "manifest plan hash differs from validated plan")
    identity = manifest.get("identity")
    require(isinstance(identity, dict), "manifest identity missing")
    for key in ("sdk_commit", "chip", "mlx_swift_commit", "bench_binary", "bench_binary_sha256",
                "bench_revision", "metallib_files", "metallib_digest", "model_path",
                "model_revision", "weights_sha256", "weight_files", "prompt_path", "prompt_sha256"):
        require(key in identity, f"manifest identity missing {key}")
    require(isinstance(identity["chip"], str) and identity["chip"].startswith(plan["machine"]["chip_prefix"]),
            "manifest identity chip does not match machine.chip_prefix")
    require(identity_digest(identity) == manifest.get("identity_sha256"),
            "manifest identity digest mismatch")
    return plan, identity


def recompute_summary(run_dir, check_existing=True):
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    samples_path = run_dir / "samples.jsonl"
    require(manifest_path.is_file(), f"manifest.json missing in {run_dir}")
    require(samples_path.is_file(), f"samples.jsonl missing in {run_dir}")
    manifest = read_json(manifest_path)
    plan, identity = _validate_manifest(manifest, run_dir)
    samples = _load_samples(run_dir)
    by_cell = defaultdict(list)
    for sample in samples:
        by_cell[sample["cell"]].append(sample)
    cells = []
    for cell in plan["cells"]:
        cell_samples = by_cell.get(cell["id"], [])
        cells.append(_summarize_cell(cell, cell_samples, manifest))
    summary = {
        "schema_version": 1,
        "kind": "bigbet_qualification_summary",
        "generated_at": utc_now(),
        "plan_id": plan["plan_id"],
        "plan_sha256": manifest["plan_sha256"],
        "machine": plan["machine"],
        "chip": identity["chip"],
        "identity": identity,
        "identity_sha256": manifest["identity_sha256"],
        "allow_busy_cpu": bool(manifest.get("allow_busy_cpu", False)),
        "busy_host_acknowledged": bool(manifest.get("busy_host_acknowledged", False)),
        "cells": cells,
        "verdicts": {cell["id"]: cell["verdict"] for cell in cells},
        "all_validated": bool(cells) and all(cell["verdict"] == "VALIDATED" for cell in cells),
    }
    summary_path = run_dir / "summary.json"
    if check_existing and summary_path.is_file():
        existing = read_json(summary_path)
        require(isinstance(existing, dict) and existing.get("kind") == "bigbet_qualification_summary"
                and existing.get("schema_version") == 1,
                "summary.json is not a bigbet qualification summary")
        require(existing.get("plan_sha256") == summary["plan_sha256"]
                and existing.get("identity_sha256") == summary["identity_sha256"]
                and existing.get("verdicts") == summary["verdicts"],
                "summary.json does not match recomputed manifest/samples verdicts")
    return summary


def summarize_run(run_dir):
    summary = recompute_summary(run_dir, check_existing=False)
    run_dir = Path(run_dir)
    write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(render_summary_markdown(summary), encoding="utf-8")
    return summary


def render_summary_markdown(summary):
    lines = [
        f"# Big-bet qualification summary — {summary['plan_id']}",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Plan SHA-256: `{summary.get('plan_sha256')}`",
        f"- Identity SHA-256: `{summary.get('identity_sha256')}`",
        f"- Chip: `{summary.get('chip')}`",
        f"- allow_busy_cpu: `{summary.get('allow_busy_cpu', False)}` "
        f"(acknowledged: `{summary.get('busy_host_acknowledged', False)}`)",
        f"- All validated: **{'yes' if summary['all_validated'] else 'no'}**",
        "",
        "| Cell | Bet | Kind | Verdict | Primary metric | Point (A/B) | CI low | CI high | Token digest |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cell in summary["cells"]:
        speed = cell.get("speedup") or {}
        token = cell.get("token_sha256") or ""
        lines.append(
            f"| {cell['id']} | {cell['bet']} | {cell['kind']} | {cell['verdict']} | "
            f"{cell['primary_metric']} | {speed.get('point', 0):.4f} | "
            f"{speed.get('ci_low', 0):.4f} | {speed.get('ci_high', 0):.4f} | "
            f"{token[:16]} |"
        )
    for cell in summary["cells"]:
        lines.extend(["", f"## {cell['id']} — {cell['verdict']}", ""])
        if cell["errors"]:
            lines.append("- Errors: " + "; ".join(cell["errors"]))
        if cell["confounds"]:
            lines.append("- Confounds: " + "; ".join(cell["confounds"]))
        for name, gate in sorted(cell["gates"].items()):
            state = "PASS" if gate.get("pass") is True else ("FAIL" if gate.get("pass") is False else "SKIP")
            lines.append(f"- {name}: {state} — {gate.get('detail', '')}")
        for arm in ("A", "B"):
            arm_data = cell["arm_summary"].get(arm, {})
            if arm_data:
                cleaned = {key: round(value, 4) for key, value in sorted(arm_data.items())
                           if is_finite_number(value)}
                lines.append(f"- Arm {arm}: {json.dumps(cleaned, sort_keys=True)}")
    return "\n".join(lines) + "\n"
