#!/usr/bin/env python3
"""CPU-only tests for the Qwen4 BIG-02 ABBA/parity harness.

All receipts are synthetic fixtures built in temporary directories. No GPU,
model, benchmark binary, provider service, network or production endpoint is
touched.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_abba as q  # noqa: E402


def fake_hex(label: str, length: int = 64) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()[:length]


def make_pins(chip: str = "Apple M5 Max") -> dict:
    return {
        "schema_version": 1,
        "sdk_commit": fake_hex("sdk", 64),
        "mlx_swift_commit": fake_hex("mlx", 64),
        "bench_binary": "/lane/.build/release/BenchCBv2",
        "bench_binary_sha256": fake_hex("bench", 64),
        "metallib_paths": ["/lane/.build/release/mlx.metallib"],
        "metallib_sha256": fake_hex("metallib", 64),
        "model_path": "/lane/models/qwen4-35b-a3b",
        "model_revision": fake_hex("model", 64),
        "weights_sha256": fake_hex("weights", 64),
        "chip": chip,
        "gpu_lock_owner": "t3-hw",
        "prompts": {
            bucket: {
                "path": f"/lane/prompts/qwen4-{bucket}.txt",
                "sha256": fake_hex(f"prompt-{bucket}", 64),
                "min_tokens": bounds["min_tokens"],
                "max_tokens": bounds["max_tokens"],
            }
            for bucket, bounds in q.THROUGHPUT_BUCKETS.items()
        },
    }


def make_identity() -> dict:
    sdk = fake_hex("parity-sdk", 64)
    return {
        "sdk_commit": sdk,
        "source_revision": sdk[:12],
        "mlx_swift_commit": fake_hex("parity-mlx", 64),
        "model_revision": fake_hex("parity-model", 64),
        "weights_sha256": fake_hex("parity-weights", 64),
        "chip": "Apple M5 Max",
    }


def make_bench_receipt(
    cell: dict,
    pins: dict,
    factor: float = 1.0,
    generated_tokens: list[int] | None = None,
    prompt_tokens_count: int | None = None,
    memory_bytes: int = 16 * 1024 ** 3,
    decode_tps: float = 100.0,
    prefill_tps: float = 5000.0,
) -> dict:
    bucket = q.THROUGHPUT_BUCKETS[cell["prompt_bucket"]]
    prompt_count = prompt_tokens_count or (bucket["min_tokens"] + bucket["max_tokens"]) // 2
    prompt_ids = [100 + (i % 97) for i in range(prompt_count)]
    tokens = list(generated_tokens) if generated_tokens is not None else [2000 + i for i in range(cell["steps"])]
    assert len(tokens) == cell["steps"]
    submitted = 123.0
    prefill_seconds = prompt_count / (prefill_tps * factor)
    decode_seconds = (cell["steps"] - 1) / (decode_tps * factor)
    first = submitted + prefill_seconds
    last = first + decode_seconds
    route = {
        "engine": "v2-contiguous",
        "target": cell["target_route"],
        "prefill": f"chunk={cell['prefill_chunk']},solo-stripe={cell['solo_stripe'] if cell['solo_stripe'] is not None else 'off'}",
        "decode": cell["decode_route"],
        "modelOptimizations": "layer18(requested=false, effective=false, interval=n/a); weightedUnsort(requested=false, effective=false); safeR1GeometryEligible=true",
    }
    if cell["mtp_depth"] > 0:
        route["outputParity"] = cell["output_parity"]
        route["verificationRoute"] = q.VERIFICATION_ROUTE[cell["output_parity"]]
        route["mtp"] = (
            f"inline-fixed-k{cell['mtp_depth']},verify={q.VERIFY_MODE[cell['output_parity']]},"
            "rounds=8,proposed=24,accepted=15,emitted=32"
        )
    else:
        route["mtp"] = "disabled"
    receipt = {
        "schemaVersion": 2,
        "modelPath": pins["model_path"],
        "modelRevision": pins["model_revision"],
        "sourceRevision": pins["sdk_commit"][:12],
        "mlxSwiftRevision": pins["mlx_swift_commit"],
        "profile": cell["profile"],
        "promptSHA256": pins["prompts"][cell["prompt_bucket"]]["sha256"],
        "promptTokenIDs": prompt_ids,
        "generatedTokenIDs": tokens,
        "requestedGeneratedTokens": cell["steps"],
        "generatedText": "synthetic fixture",
        "phaseMetrics": {
            "promptTokens": prompt_count,
            "submittedAt": submitted,
            "firstTokenAt": first,
            "lastTokenAt": last,
            "generatedTokens": len(tokens),
        },
        "prefillChunk": cell["prefill_chunk"],
        "soloStripe": cell["solo_stripe"],
        "mtpDepth": cell["mtp_depth"],
        "routeSummary": route,
        "gpuLockOwner": pins["gpu_lock_owner"],
        "peakMemoryBytes": memory_bytes,
    }
    if cell["mtp_depth"] > 0:
        receipt["outputParity"] = cell["output_parity"]
        receipt["verificationRoute"] = q.VERIFICATION_ROUTE[cell["output_parity"]]
    return receipt


def base_sample_host() -> dict:
    return {
        "load_per_core": 0.10,
        "providers_running": False,
        "heavy_build_running": False,
        "ac_power": True,
        "disk_free_gib": 100.0,
        "gpu_lease_acquired": True,
        "quiet_host": True,
        "thermal_pressure": "nominal",
        "contaminated": False,
        "contamination_reasons": [],
    }


def write_run(
    tmp: Path,
    plan: dict,
    pins: dict,
    factors: dict[int, float] | None = None,
    baseline_factors: dict[int, float] | None = None,
    repeat_spread: float = 0.0,
    memory_factor: float = 1.0,
    token_divergence: tuple[int, int] | None = None,
    load_by_arm: dict[str, float] | None = None,
    missing_index: int | None = None,
    providers_running: bool = False,
    env_override: dict | None = None,
    contaminated_indices: set[int] | None = None,
    host_overrides: dict | None = None,
    drop_host_key: str | None = None,
    run_host_overrides: dict | None = None,
    duplicate_pid: bool = False,
    fresh_process: bool = True,
) -> Path:
    run_dir = tmp / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_host = {
        "providers_running": providers_running,
        "heavy_build_running": False,
        "ac_power": True,
        "disk_free_gib": 100.0,
        "gpu_lease_acquired": True,
        "quiet_host": True,
        "thermal_pressure": "nominal",
    }
    if run_host_overrides:
        run_host.update(run_host_overrides)
    q.write_json(
        run_dir / "run.json",
        {
            "schema_version": 1,
            "plan_sha256": q.plan_sha256(plan),
            "pins": pins,
            "host": run_host,
            "env_cleared_prefixes": q.ENV_SCRUB_PREFIXES,
        },
    )
    cells = {cell["id"]: cell for cell in plan["throughput_cells"]}
    samples = []
    manifest = q.expand_manifest_samples(plan)
    for index, sample in enumerate(manifest):
        if missing_index is not None and index == missing_index:
            continue
        cell = cells[sample["cell"]]
        is_candidate = sample["arm"] != "A"
        block = sample["block"]
        if is_candidate:
            factor = factors.get(block, 1.0) if factors else 1.0
            if repeat_spread and block >= 0:
                factor *= (1.0 + repeat_spread) if sample["slot"] % 2 == 0 else (1.0 - repeat_spread)
        else:
            factor = baseline_factors.get(block, 1.0) if baseline_factors else 1.0
        tokens = None
        if token_divergence and token_divergence[0] == index:
            tokens = [2000 + i for i in range(cell["steps"])]
            tokens[token_divergence[1]] += 1
        memory = int(16 * 1024 ** 3 * (memory_factor if is_candidate else 1.0))
        receipt = make_bench_receipt(cell, pins, factor=factor, generated_tokens=tokens, memory_bytes=memory)
        path = run_dir / sample["receipt_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        q.write_json(path, receipt)
        record = dict(sample)
        record["env"] = env_override if env_override is not None else sample["env"]
        record["fresh_process"] = fresh_process
        record["process_pid"] = 10000 + (0 if (duplicate_pid and index == 1) else index)
        host = base_sample_host()
        host["load_per_core"] = (load_by_arm or {"A": 0.10, "B": 0.10}).get(sample["arm"], 0.10)
        if contaminated_indices and index in contaminated_indices:
            host["contaminated"] = True
            host["contamination_reasons"] = ["overlapping synthetic heavy build"]
        if host_overrides:
            host.update(host_overrides)
        if drop_host_key:
            host.pop(drop_host_key, None)
        record["host"] = host
        samples.append(record)
    q.dump_jsonl(run_dir / "samples.jsonl", samples)
    return run_dir


def narrow_throughput_plan(comparison_id: str = "A-to-B/q4-4k-decode-plain", blocks: int = 6) -> tuple[dict, dict]:
    plan = q.build_plan(blocks=blocks)
    comparison = next(item for item in plan["throughput_comparisons"] if item["id"] == comparison_id)
    comparison = copy.deepcopy(comparison)
    comparison["blocks"] = blocks
    plan["throughput_comparisons"] = [comparison]
    return plan, comparison


def make_parity_receipt(
    scenario: dict,
    row: dict,
    arm: str,
    tokens: list[int] | None = None,
    repeat: int = 1,
    identity: dict | None = None,
    env: dict | None = None,
    witnesses: dict | None = None,
    prompt_tokens: int | None = None,
    prompt_sha: str | None = None,
    mtp_activity: object = "auto",
    route_summary: object = "auto",
    token_sha: str | None = None,
) -> dict:
    config = dict(row)
    bucket = row.get("prompt_bucket")
    if prompt_tokens is None:
        if bucket in q.PARITY_BUCKETS:
            bounds = q.PARITY_BUCKETS[bucket]
            prompt_tokens = (bounds["min_tokens"] + bounds["max_tokens"]) // 2
        else:
            prompt_tokens = 4200
    env_value = q.expected_scenario_arm_env(scenario, arm) if env is None else env
    witness_value = {key: "synthetic fixture witness engaged" for key in env_value}
    if scenario.get("required_route_witness"):
        witness_value["route_witness"] = f"synthetic route witness {scenario['required_route_witness']}"
    if witnesses is not None:
        witness_value = witnesses
    token_list = tokens if tokens is not None else [7, 8, 9, 10]
    digest = token_sha if token_sha is not None else (q.sha256_int_list(token_list) if token_list is not None else fake_hex("tok"))
    mtp_depth = config.get("mtp_depth", 0)
    if mtp_activity == "auto":
        mtp_activity = (
            {"rounds": 4, "proposed": 9, "accepted": 5, "emitted": 7}
            if mtp_depth > 0 else None
        )
    if route_summary == "auto":
        if mtp_depth > 0:
            parity = config.get("output_parity")
            route_summary = {
                "decode": "inline-mtp",
                "mtp": f"inline-fixed-k{mtp_depth},verify={q.VERIFY_MODE[parity]},rounds=4,proposed=9,accepted=5,emitted=7",
                "outputParity": parity,
                "verificationRoute": q.VERIFICATION_ROUTE[parity],
            }
        else:
            route_summary = {"decode": "pinned-default", "mtp": "disabled"}
    receipt = {
        "schema_version": 1,
        "kind": "qwen4-abba-parity",
        "scenario": scenario["id"],
        "arm": arm,
        "rollback_key": scenario.get("rollback_key"),
        "repeat": repeat,
        "config": config,
        "prompt_sha256": prompt_sha if prompt_sha is not None else fake_hex(f"parity-prompt-{bucket}", 64),
        "prompt_tokens": prompt_tokens,
        "identity": identity if identity is not None else make_identity(),
        "env": env_value,
        "feature_witnesses": witness_value,
        "route_summary": route_summary,
        "mtp_activity": mtp_activity,
        "token_sha256": digest,
    }
    if tokens is not None:
        receipt["tokens"] = tokens
    return receipt


def sync_coverage(plan: dict) -> None:
    plan["agents_section7_coverage"] = {"test": [scenario["id"] for scenario in plan["parity_scenarios"]]}


def narrow_parity_plan(
    scenario_id: str = "decode-mtp-greedy",
    row_index: int = 0,
    arms: list[str] | None = None,
    min_repeats: int = 2,
    equivalence_groups: list | None = None,
) -> tuple[dict, dict]:
    plan = q.build_plan()
    scenario = next(item for item in plan["parity_scenarios"] if item["id"] == scenario_id)
    scenario = copy.deepcopy(scenario)
    scenario["grid"] = [scenario["grid"][row_index]]
    if arms is not None:
        scenario["arms"] = list(arms)
    scenario["min_repeats"] = min_repeats
    plan["parity_scenarios"] = [scenario]
    plan["parity_equivalence_groups"] = equivalence_groups or []
    sync_coverage(plan)
    return plan, scenario


def write_parity_dir(tmp: Path, receipts: list[dict]) -> Path:
    parity = tmp / "parity"
    parity.mkdir(parents=True, exist_ok=True)
    for index, receipt in enumerate(receipts):
        q.write_json(parity / f"receipt-{index:04d}.json", receipt)
    return parity


class PlanAndScheduleTests(unittest.TestCase):
    def test_plan_shape_scope_and_counts(self) -> None:
        plan = q.build_plan()
        q.validate_plan(plan)
        self.assertEqual(plan["hardware_scope"]["chip_prefixes"], ["Apple M5 Max", "Apple M5 Ultra"])
        self.assertEqual(len(plan["throughput_cells"]), 12)
        self.assertEqual(len(plan["throughput_comparisons"]), 36)
        self.assertTrue(all(c["blocks"] == 6 for c in plan["throughput_comparisons"]))
        self.assertTrue(all(c["primary_claim"] == (c["gates"]["min_speedup"] > 1.0)
                            for c in plan["throughput_comparisons"]))
        self.assertTrue(plan["unrun_status"].startswith("UNRUN"))
        self.assertEqual(set(plan["arms"]), {"A", "B", "C", "D", "E"})
        self.assertFalse(plan["arms"]["E"]["campaign_enabled"])
        blockers = " ".join(cell["blocker"] for cell in plan["external_cells"])
        self.assertIn("70,000", blockers)
        self.assertIn("maxConcurrentRequests=1", blockers)
        self.assertIn("prefill-4k", blockers)
        self.assertIn("shared-mac-provider-driver", [cell["driver"] for cell in plan["external_cells"]])
        self.assertEqual(len(plan["parity_scenarios"]), 28)
        configs = sum(len(s["grid"]) for s in plan["parity_scenarios"])
        self.assertEqual(configs, 97)
        receipt_count = sum(len(s["grid"]) * len(s["arms"]) * s["min_repeats"] for s in plan["parity_scenarios"])
        self.assertEqual(receipt_count, 886)
        self.assertEqual(len(plan["agents_section7_coverage"]), 13)
        self.assertEqual(plan["statistics"]["multiplicity"]["policy"], "holm-bonferroni")
        self.assertEqual(plan["statistics"]["min_blocks_for_ci"], 3)
        self.assertEqual(plan["statistics"]["primary_claim_min_blocks"], 6)
        self.assertTrue(plan["statistics"]["fresh_process_per_sample"])
        for scenario in plan["parity_scenarios"]:
            ids = {q.canonical_json(row) for row in scenario["grid"]}
            self.assertEqual(len(ids), len(scenario["grid"]), scenario["id"])

    def test_agents_section7_coverage_and_new_scenarios(self) -> None:
        plan = q.build_plan()
        by_id = {scenario["id"]: scenario for scenario in plan["parity_scenarios"]}
        coverage = plan["agents_section7_coverage"]
        self.assertIn("plain_vs_mtp_greedy_sampled", coverage)
        self.assertIn("forced_full_and_partial_draft_rejection", coverage)
        self.assertIn("next_step_kv", coverage)
        self.assertIn("page_partition_segment_sliding_ring", coverage)
        self.assertIn("cold_warm_ssd_ram_restore", coverage)
        self.assertIn("long_context_262k_524k", coverage)
        self.assertIn("wide_mtp_qmv_wide_route_witness", coverage)
        for name, scenario_ids in coverage.items():
            for scenario_id in scenario_ids:
                self.assertIn(scenario_id, by_id, name)
        rejection = by_id["decode-mtp-draft-rejection"]
        self.assertEqual({row["draft_rejection"] for row in rejection["grid"]},
                         {"natural", "forced-full", "forced-partial"})
        boundaries = by_id["page-partition-segment-sliding-ring"]
        self.assertEqual({row["boundary"] for row in boundaries["grid"]},
                         {"page", "partition", "segment", "sliding-ring"})
        restores = by_id["ssd-vs-ram-restore"]
        self.assertEqual({row["restore_source"] for row in restores["grid"]}, {"cold", "ram", "ssd"})
        long_context = by_id["long-context-parity"]
        self.assertEqual({row["prompt_bucket"] for row in long_context["grid"]}, {"262k", "524k"})
        wide = by_id["wide-mtp-route-witness"]
        self.assertEqual(wide["required_route_witness"], "qmv_wide")
        plain_sampled = by_id["decode-plain-sampled"]
        self.assertEqual({row["prompt_bucket"] for row in plain_sampled["grid"]}, {"4k", "16k", "64k"})
        mtp_sampled = by_id["decode-mtp-sampled"]
        self.assertEqual({row["mtp_depth"] for row in mtp_sampled["grid"]}, {1, 2, 3})
        self.assertIn("next-step-kv", by_id)

    def test_arms_env_and_rollback_values(self) -> None:
        plan = q.build_plan()
        self.assertEqual(plan["arms"]["B"]["env"], {q.EXACT_PACKAGE_KEY: "1"})
        self.assertEqual(plan["rollback"]["all_off_env"][q.EXACT_PACKAGE_KEY], "0")
        self.assertEqual(plan["rollback"]["all_off_env"]["DARKBLOOM_QWEN4_GDN_STEP_ROWS"], "4")
        union = set()
        for arm in ("B", "C", "D", "E"):
            union.update(plan["arms"][arm]["env"])
        union.update(key for key, _ in q.CONSTITUENT_ROLLBACK.values())
        self.assertEqual(union, set(plan["rollback"]["all_off_env"]))
        self.assertEqual(set(plan["rollback"]["constituent_rollback_values"]), set(q.CONSTITUENT_ROLLBACK))
        rollback_ids = {s["id"] for s in plan["parity_scenarios"] if s["id"].startswith("rollback-")}
        self.assertIn("rollback-all-off", rollback_ids)
        for key in q.CONSTITUENT_ROLLBACK:
            self.assertIn(f"rollback-{key}", rollback_ids)
        per_key = q.expected_scenario_arm_env({"rollback_key": "GDN_STEP_ROWS"}, "B-rollback")
        self.assertEqual(per_key, {q.EXACT_PACKAGE_KEY: "1", "DARKBLOOM_QWEN4_GDN_STEP_ROWS": "4"})

    def test_abba_order_alternates_with_unmeasured_warmups(self) -> None:
        order = q.abba_order("A", "B", 4, 1)
        warmups = [item for item in order if item["warmup"]]
        self.assertEqual([item["arm"] for item in warmups], ["A", "B"])
        self.assertEqual(len(order), 2 + 16)
        blocks: dict[int, list[str]] = {}
        for item in order:
            if not item["warmup"]:
                blocks.setdefault(item["block"], []).append(item["arm"])
        self.assertEqual(blocks[0], ["A", "B", "B", "A"])
        self.assertEqual(blocks[1], ["B", "A", "A", "B"])
        self.assertEqual(blocks[2], ["A", "B", "B", "A"])
        self.assertEqual(blocks[3], ["B", "A", "A", "B"])

    def test_blocks_below_three_rejected(self) -> None:
        with self.assertRaises(q.AbbaError):
            q.build_plan(blocks=2)
        plan, _ = narrow_throughput_plan(blocks=6)
        plan["throughput_comparisons"][0]["blocks"] = 2
        with self.assertRaises(q.AbbaError):
            q.validate_plan(plan)

    def test_manifest_and_commands_are_deterministic_and_pinned(self) -> None:
        plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=3)
        manifest = q.expand_manifest_samples(plan)
        self.assertEqual(len(manifest), 2 + 12)
        self.assertEqual(len({s["receipt_path"] for s in manifest}), len(manifest))
        self.assertEqual([s["sample_index"] for s in manifest], list(range(len(manifest))))
        pins = make_pins()
        q.validate_pins(pins, plan)
        commands = [q.build_command(sample, pins) for sample in manifest]
        for command in commands:
            self.assertEqual(command["argv"][0], pins["bench_binary"])
            self.assertEqual(command["argv"][1:3], ["--model", pins["model_path"]])
            self.assertIn("--mode", command["argv"])
            self.assertIn("perf", command["argv"])
            self.assertIn("--gpu-lock-owner", command["argv"])
            self.assertNotIn("--output-parity", command["argv"])
            self.assertTrue(command["fresh_process"])
            self.assertEqual(command["env_scrub_prefixes"], q.ENV_SCRUB_PREFIXES)
        plan_mtp, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-mtp3", blocks=3)
        mtp_manifest = q.expand_manifest_samples(plan_mtp)
        mtp_commands = [q.build_command(sample, pins) for sample in mtp_manifest]
        self.assertTrue(all("--output-parity" in c["argv"] and "fast" in c["argv"] for c in mtp_commands))
        self.assertEqual(q.expand_manifest_samples(plan), manifest)

    def test_pins_reject_scope_placeholders_and_duplicates(self) -> None:
        plan = q.build_plan()
        pins = make_pins()
        q.validate_pins(pins, plan)
        bad_chip = copy.deepcopy(pins)
        bad_chip["chip"] = "Apple M5"
        with self.assertRaises(q.AbbaError):
            q.validate_pins(bad_chip, plan)
        for field in ("bench_binary_sha256", "weights_sha256", "sdk_commit", "mlx_swift_commit", "model_revision"):
            placeholder = copy.deepcopy(pins)
            placeholder[field] = "0" * len(pins[field])
            with self.subTest(field=field), self.assertRaises(q.AbbaError):
                q.validate_pins(placeholder, plan)
        duplicate = copy.deepcopy(pins)
        duplicate["bench_binary_sha256"] = duplicate["metallib_sha256"]
        with self.assertRaises(q.AbbaError):
            q.validate_pins(duplicate, plan)
        bad_bounds = copy.deepcopy(pins)
        bad_bounds["prompts"]["4k"]["max_tokens"] = 99999
        with self.assertRaises(q.AbbaError):
            q.validate_pins(bad_bounds, plan)
        with self.assertRaises(q.AbbaError):
            q.validate_env_overrides({"DYLD_INSERT_LIBRARIES": "x"}, "test")
        with self.assertRaises(q.AbbaError):
            q.validate_env_overrides({"DARKBLOOM_API_KEY": "x"}, "test")
        with self.assertRaises(q.AbbaError):
            q.validate_env_overrides({"OTHER_FLAG": "1"}, "test")
        q.validate_env_overrides({"DARKBLOOM_QWEN4_MTP_PRIME_TOKENS": "512"}, "real qwen4 key")


class ReceiptValidationTests(unittest.TestCase):
    def test_campaign_receipt_accepts_valid_and_rejects_mutations(self) -> None:
        plan = q.build_plan()
        cell = next(c for c in plan["throughput_cells"] if c["id"] == "q4-4k-decode-mtp3")
        pins = make_pins()
        receipt = make_bench_receipt(cell, pins)
        checked = q.validate_bench_receipt(receipt, cell, pins, "valid")
        self.assertAlmostEqual(checked["metrics"]["decode_tps"], 100.0, places=6)
        self.assertGreater(checked["metrics"]["prefill_tps"], 0)
        self.assertEqual(checked["prompt_token_count"], len(receipt["promptTokenIDs"]))

        mutations = []
        mutated = copy.deepcopy(receipt)
        mutated["promptTokenIDs"] = mutated["promptTokenIDs"][:100]
        mutated["phaseMetrics"]["promptTokens"] = 100
        mutations.append(("prompt outside bucket", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["profile"] = "stock"
        mutations.append(("profile mismatch", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["routeSummary"]["mtp"] = "inline-fixed-k3,verify=rectangular,rounds=0,proposed=0,accepted=0,emitted=0"
        mutations.append(("mtp not observed", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["outputParity"] = "byte-exact"
        mutations.append(("parity mismatch", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["promptSHA256"] = fake_hex("other-prompt", 64)
        mutations.append(("prompt sha mismatch", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["sourceRevision"] = fake_hex("other-sdk", 12)
        mutations.append(("source revision mismatch", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["peakMemoryBytes"] = 0
        mutations.append(("memory zero", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["phaseMetrics"]["lastTokenAt"] = mutated["phaseMetrics"]["firstTokenAt"]
        mutations.append(("timestamps", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["routeSummary"]["decode"] = "pinned-default"
        mutations.append(("route decode mismatch", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["mtpDepth"] = 2
        mutations.append(("mtp depth mismatch", mutated))
        mutated = copy.deepcopy(receipt)
        mutated["gpuLockOwner"] = "someone-else"
        mutations.append(("gpuLockOwner mismatch", mutated))
        for label, value in mutations:
            with self.subTest(label=label):
                with self.assertRaises(q.AbbaError):
                    q.validate_bench_receipt(value, cell, pins, label)

    def test_non_mtp_receipt_requires_disabled_mtp_route(self) -> None:
        plan = q.build_plan()
        cell = next(c for c in plan["throughput_cells"] if c["id"] == "q4-4k-decode-plain")
        pins = make_pins()
        receipt = make_bench_receipt(cell, pins)
        q.validate_bench_receipt(receipt, cell, pins, "valid")
        mutated = copy.deepcopy(receipt)
        mutated["routeSummary"]["mtp"] = "inline-fixed-k1,verify=rectangular,rounds=1,proposed=1,accepted=1,emitted=1"
        with self.assertRaises(q.AbbaError):
            q.validate_bench_receipt(mutated, cell, pins, "mutated")
        mutated = copy.deepcopy(receipt)
        mutated["outputParity"] = "fast"
        with self.assertRaises(q.AbbaError):
            q.validate_bench_receipt(mutated, cell, pins, "mutated")


class ThroughputEvaluationTests(unittest.TestCase):
    def test_no_receipts_is_unrun(self) -> None:
        plan = q.build_plan()
        result = q.evaluate_throughput(plan, None)
        self.assertEqual(result["status"], "UNRUN")
        self.assertTrue(all(c["status"] == "UNRUN" for c in result["comparisons"]))
        self.assertEqual(len(result["comparisons"]), 36)

    def test_abba_evaluation_validates_with_six_blocks(self) -> None:
        plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
        pins = make_pins()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            run_dir = write_run(tmp, plan, pins, factors={i: 1.10 for i in range(6)})
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "VALIDATED")
            row = result["comparisons"][0]
            self.assertEqual(row["status"], "VALIDATED")
            self.assertEqual(len(row["blocks"]), 6)
            self.assertAlmostEqual(row["stats"]["geomean"], 1.10, places=6)
            self.assertGreater(row["stats"]["ci_lower"], 1.02)
            self.assertLessEqual(row["max_peak_memory_ratio"], 1.05)
            self.assertIsNotNone(row["stats"]["mde_ratio_80"])
            self.assertEqual(row["noise_band"], 0.0)
            self.assertEqual(row["max_block_drift"], 0.0)
            self.assertIn("ttft_ms", row["percentiles"]["A"])
            for percentile_key in ("p50", "p95", "p99"):
                self.assertIn(percentile_key, row["percentiles"]["A"]["ttft_ms"])
                self.assertIn(percentile_key, row["percentiles"]["B"]["decode_tps"])
            self.assertTrue(row["gate_results"]["multiplicity"])
            self.assertTrue(row["gate_results"]["sign_test"])
            self.assertTrue(row["gate_results"]["noise_band"])
            self.assertEqual(row["token_sha256"], q.sha256_int_list([2000 + i for i in range(1024)]))

    def test_three_block_primary_claim_is_inconclusive_but_guard_validates(self) -> None:
        pins = make_pins()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=3)
            run_dir = write_run(tmp / "primary", plan, pins, factors={0: 1.10, 1: 1.10, 2: 1.10})
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "INCONCLUSIVE")
            self.assertEqual(result["comparisons"][0]["status"], "INCONCLUSIVE")
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-prefill", blocks=3)
            run_dir = write_run(tmp / "guard", plan, pins, factors={0: 1.05, 1: 1.05, 2: 1.05})
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "VALIDATED")
            self.assertFalse(result["comparisons"][0]["primary_claim"])

    def test_failed_point_memory_and_token_mismatch(self) -> None:
        pins = make_pins()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "slow", plan, pins, factors={i: 0.95 for i in range(6)})
            self.assertEqual(q.evaluate_throughput(plan, run_dir)["status"], "FAILED")
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "mem", plan, pins, factors={i: 1.10 for i in range(6)}, memory_factor=1.20)
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "FAILED")
            self.assertFalse(result["comparisons"][0]["gate_results"]["peak_memory"])
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "tokens", plan, pins, factors={i: 1.10 for i in range(6)}, token_divergence=(5, 17))
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "FAILED")
            self.assertIn("index 17", " ".join(result["comparisons"][0]["issues"]))

    def test_inconclusive_noise_band_and_multiplicity(self) -> None:
        pins = make_pins()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            factors = {0: 1.095, 1: 1.095, 2: 1.095, 3: 1.005, 4: 1.005, 5: 1.005}
            run_dir = write_run(tmp / "ci", plan, pins, factors=factors)
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "INCONCLUSIVE")
            self.assertLess(result["comparisons"][0]["stats"]["ci_lower"], 1.02)
            self.assertGreater(result["comparisons"][0]["stats"]["geomean"], 1.02)
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "noise", plan, pins, factors={i: 1.03 for i in range(6)}, repeat_spread=0.04)
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "INCONCLUSIVE")
            self.assertGreater(result["comparisons"][0]["noise_band"], 0.05)
            self.assertFalse(result["comparisons"][0]["gate_results"]["noise_band"])

    def test_holm_multiplicity_across_primary_family(self) -> None:
        pins = make_pins()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan, comparison = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            copies = []
            for index in range(3):
                item = copy.deepcopy(comparison)
                item["id"] = f"{comparison['id']}-copy{index}"
                copies.append(item)
            plan["throughput_comparisons"] = copies
            delta = 0.03
            d = 2.72 * delta / math.sqrt(5)
            hi = 1.02 * math.exp(d + delta)
            lo = 1.02 * math.exp(d - delta)
            factors = {0: hi, 1: hi, 2: hi, 3: lo, 4: lo, 5: lo}
            run_dir = write_run(tmp / "multiplicity", plan, pins, factors=factors)
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["comparisons"][0]["multiplicity"]["family_size"], 3)
            self.assertFalse(result["comparisons"][0]["multiplicity"]["significant"])
            self.assertTrue(result["comparisons"][0]["gate_results"]["ci_lower"])
            self.assertEqual(result["comparisons"][0]["status"], "INCONCLUSIVE")
            self.assertEqual(result["status"], "INCONCLUSIVE")

    def test_drift_and_load_confounds(self) -> None:
        pins = make_pins()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "drift", plan, pins, baseline_factors={i: 1.0 for i in range(6)})
            # Rewrite baseline factors via a custom run: baseline drift across blocks.
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            factors = {0: 1.10, 1: 1.10, 2: 1.10, 3: 1.10, 4: 1.10, 5: 1.40}
            run_dir = write_run(tmp / "drift2", plan, pins, factors=factors)
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "CONFOUNDED")
            self.assertIn("drift", " ".join(result["comparisons"][0]["issues"]))
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "confound", plan, pins, factors={i: 1.10 for i in range(6)},
                                load_by_arm={"A": 0.10, "B": 0.18})
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "CONFOUNDED")

    def test_host_guards_contamination_fresh_process_and_missing(self) -> None:
        pins = make_pins()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "provider", plan, pins, factors={i: 1.1 for i in range(6)}, providers_running=True)
            self.assertEqual(q.evaluate_throughput(plan, run_dir)["status"], "INVALID_RUN")
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "env", plan, pins, factors={i: 1.1 for i in range(6)},
                                env_override={"DARKBLOOM_QWEN4_EXACT_PACKAGE": "1"})
            self.assertEqual(q.evaluate_throughput(plan, run_dir)["status"], "INVALID")
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "missing", plan, pins, factors={i: 1.1 for i in range(6)}, missing_index=3)
            self.assertEqual(q.evaluate_throughput(plan, run_dir)["status"], "UNRUN")
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "contaminated", plan, pins, factors={i: 1.1 for i in range(6)},
                                contaminated_indices={3})
            result = q.evaluate_throughput(plan, run_dir)
            self.assertEqual(result["status"], "UNRUN")
            self.assertEqual(len(result["comparisons"][0]["excluded_samples"]), 1)
            for name, overrides, expected in (
                ("load", {"load_per_core": 0.8}, "INVALID"),
                ("disk", {"disk_free_gib": 5.0}, "INVALID"),
                ("lease", {"gpu_lease_acquired": False}, "INVALID"),
                ("build", {"heavy_build_running": True}, "INVALID"),
                ("quiet", {"quiet_host": False}, "INVALID"),
                ("thermal", {"thermal_pressure": "serious"}, "INVALID"),
            ):
                with self.subTest(name=name):
                    plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
                    run_dir = write_run(tmp / name, plan, pins, factors={i: 1.1 for i in range(6)},
                                        host_overrides=overrides)
                    self.assertEqual(q.evaluate_throughput(plan, run_dir)["status"], expected)
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "drop", plan, pins, factors={i: 1.1 for i in range(6)},
                                drop_host_key="quiet_host")
            self.assertEqual(q.evaluate_throughput(plan, run_dir)["status"], "INVALID")
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "reuse", plan, pins, factors={i: 1.1 for i in range(6)}, duplicate_pid=True)
            self.assertEqual(q.evaluate_throughput(plan, run_dir)["status"], "INVALID_RUN")
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            run_dir = write_run(tmp / "stale", plan, pins, factors={i: 1.1 for i in range(6)}, fresh_process=False)
            self.assertEqual(q.evaluate_throughput(plan, run_dir)["status"], "INVALID_RUN")


class StatsTests(unittest.TestCase):
    def test_student_t_critical_values(self) -> None:
        expected = {1: 12.7062, 2: 4.3027, 3: 3.1824, 5: 2.5706, 10: 2.2281, 30: 2.0423}
        for df, value in expected.items():
            with self.subTest(df=df):
                self.assertAlmostEqual(q.t_critical_975(df), value, places=3)
        self.assertAlmostEqual(q.student_t_cdf(0.0, 5), 0.5, places=8)
        self.assertAlmostEqual(q.student_t_cdf(-2.5706, 5), 0.025, places=4)

    def test_paired_stats_percentiles_sign_test_and_mde(self) -> None:
        ratios = [1.10, 1.12, 1.11]
        stats = q.paired_stats(ratios)
        self.assertEqual(stats["n_blocks"], 3)
        self.assertAlmostEqual(stats["geomean"], 1.10996, places=4)
        self.assertLess(stats["ci_lower"], stats["geomean"])
        self.assertGreater(stats["ci_upper"], stats["geomean"])
        self.assertIsNone(stats["mde_ratio_80"])
        self.assertAlmostEqual(stats["sign_test_p"], 0.25, places=8)
        stats6 = q.paired_stats([1.1, 1.2, 1.15, 1.12, 1.18, 1.09])
        self.assertIsNotNone(stats6["mde_ratio_80"])
        self.assertAlmostEqual(stats6["sign_test_p"], 2 / 64, places=8)
        self.assertEqual(q.sign_test_p([1.0, 1.0]), 1.0)
        self.assertEqual(q.paired_stats([1.1, 1.1])["ci_lower"], 1.1)
        self.assertEqual(q.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50), 5)
        self.assertEqual(q.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95), 10)
        self.assertEqual(q.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 99), 10)
        self.assertEqual(q.mean_test_p_value([1.1, 1.1, 1.1], 1.02), 0.0)
        self.assertGreater(q.mean_test_p_value([1.05, 1.02, 1.01], 1.02), 0.0)
        with self.assertRaises(q.AbbaError):
            q.paired_stats([])
        with self.assertRaises(q.AbbaError):
            q.paired_stats([0.0, 1.0])


class ParityEvaluationTests(unittest.TestCase):
    def test_parity_unrun_without_receipts(self) -> None:
        plan = q.build_plan()
        result = q.evaluate_parity(plan, None)
        self.assertEqual(result["status"], "UNRUN")
        self.assertEqual(result["required_receipts"], 886)
        self.assertEqual(result["receipts_present"], 0)

    def test_parity_validates_exact_arms_and_repeats(self) -> None:
        plan, scenario = narrow_parity_plan(arms=["A", "B"], min_repeats=2)
        row = scenario["grid"][0]
        receipts = [
            make_parity_receipt(scenario, row, arm, repeat=repeat, tokens=[5, 6, 7])
            for arm in ("A", "B") for repeat in (1, 2)
        ]
        with tempfile.TemporaryDirectory() as raw:
            parity = write_parity_dir(Path(raw), receipts)
            result = q.evaluate_parity(plan, parity)
            self.assertEqual(result["status"], "VALIDATED")
            self.assertEqual(result["receipts_present"], 4)
            self.assertEqual(result["scenario_results"][0]["status"], "VALIDATED")

    def test_parity_token_mismatch_reports_first_divergence(self) -> None:
        plan, scenario = narrow_parity_plan(arms=["A", "B"], min_repeats=1)
        row = scenario["grid"][0]
        receipts = [
            make_parity_receipt(scenario, row, "A", tokens=[5, 6, 7, 8]),
            make_parity_receipt(scenario, row, "B", tokens=[5, 6, 99, 8]),
        ]
        with tempfile.TemporaryDirectory() as raw:
            result = q.evaluate_parity(plan, write_parity_dir(Path(raw), receipts))
            self.assertEqual(result["status"], "FAILED")
            self.assertIn("index 2", " ".join(result["issues"]))

    def test_parity_invalid_receipt_marks_scenario_failed(self) -> None:
        plan, scenario = narrow_parity_plan(arms=["A", "B"], min_repeats=1)
        row = scenario["grid"][0]
        receipts = [
            make_parity_receipt(scenario, row, "A"),
            make_parity_receipt(scenario, row, "B", env={"DARKBLOOM_QWEN4_EXACT_PACKAGE": "1",
                                                         "DARKBLOOM_EXTRA": "1"}),
        ]
        with tempfile.TemporaryDirectory() as raw:
            result = q.evaluate_parity(plan, write_parity_dir(Path(raw), receipts))
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(result["scenario_results"][0]["status"], "FAILED")

    def test_parity_digest_only_mismatch_fails(self) -> None:
        plan, scenario = narrow_parity_plan(arms=["A", "B"], min_repeats=1)
        row = scenario["grid"][0]
        receipts = [
            make_parity_receipt(scenario, row, "A", tokens=None, token_sha=fake_hex("a", 64)),
            make_parity_receipt(scenario, row, "B", tokens=None, token_sha=fake_hex("b", 64)),
        ]
        with tempfile.TemporaryDirectory() as raw:
            result = q.evaluate_parity(plan, write_parity_dir(Path(raw), receipts))
            self.assertEqual(result["status"], "FAILED")
            self.assertIn("token_sha256 differs", " ".join(result["issues"]))

    def test_parity_route_summary_required_and_strict(self) -> None:
        plan, scenario = narrow_parity_plan("decode-plain-greedy", row_index=0, arms=["A", "B"], min_repeats=1)
        row = scenario["grid"][0]
        valid = make_parity_receipt(scenario, row, "B")
        q.validate_parity_receipt(valid, scenario, plan, "valid")
        missing = copy.deepcopy(valid)
        missing.pop("route_summary")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(missing, scenario, plan, "no route")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt({**valid, "route_summary": None}, scenario, plan, "null route")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", route_summary={"decode": "inline-mtp", "mtp": "disabled"}), scenario, plan, "wrong decode")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", route_summary={"decode": "pinned-default", "mtp": "inline-fixed-k1,verify=rectangular,rounds=1,proposed=1,accepted=1,emitted=1"}), scenario, plan, "mtp shown")
        mtp_plan, mtp_scenario = narrow_parity_plan("decode-mtp-greedy", row_index=2, arms=["A", "B"], min_repeats=1)
        mtp_row = mtp_scenario["grid"][0]
        mtp_valid = make_parity_receipt(mtp_scenario, mtp_row, "B")
        q.validate_parity_receipt(mtp_valid, mtp_scenario, mtp_plan, "valid mtp")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(mtp_scenario, mtp_row, "B", route_summary={"decode": "inline-mtp", "mtp": "disabled"}), mtp_scenario, mtp_plan, "mtp disabled route")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(mtp_scenario, mtp_row, "B", route_summary=None), mtp_scenario, mtp_plan, "mtp null route")

    def test_parity_missing_receipts_incomplete_or_unrun_and_env_witness_validation(self) -> None:
        plan, scenario = narrow_parity_plan(arms=["A", "B"], min_repeats=2)
        row = scenario["grid"][0]
        with tempfile.TemporaryDirectory() as raw:
            parity = write_parity_dir(Path(raw), [make_parity_receipt(scenario, row, "A", repeat=1)])
            result = q.evaluate_parity(plan, parity)
            self.assertEqual(result["status"], "INCOMPLETE")
            self.assertEqual(result["scenario_results"][0]["status"], "INCOMPLETE")
        base = make_parity_receipt(scenario, row, "B")
        q.validate_parity_receipt(base, scenario, plan, "valid")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", env={"DARKBLOOM_EXTRA": "1"}), scenario, plan, "bad env")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", witnesses={}), scenario, plan, "missing witness")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", witnesses={"DARKBLOOM_QWEN4_EXACT_PACKAGE": ""}), scenario, plan, "empty witness")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", mtp_activity={"rounds": 0, "proposed": 0, "accepted": 0, "emitted": 0}), scenario, plan, "zero mtp")
        bad_chip_identity = make_identity()
        bad_chip_identity["chip"] = "Apple M5"
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", identity=bad_chip_identity), scenario, plan, "bad chip")
        placeholder_identity = make_identity()
        placeholder_identity["sdk_commit"] = "0" * 64
        placeholder_identity["source_revision"] = "0" * 12
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", identity=placeholder_identity), scenario, plan, "placeholder identity")
        bad_config = copy.deepcopy(row)
        bad_config["mtp_depth"] = 9
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt({**base, "config": bad_config}, scenario, plan, "bad config")

    def test_parity_identity_must_be_global_across_rows_and_scenarios(self) -> None:
        plan, scenario = narrow_parity_plan("decode-plain-greedy", row_index=0, arms=["A", "B"], min_repeats=1)
        scenario["grid"] = [
            {"mode": "greedy", "seed": None, "batch_size": 1, "mtp_depth": 0, "output_parity": None,
             "prompt_bucket": "4k", "prefill_chunk": 512},
            {"mode": "greedy", "seed": None, "batch_size": 1, "mtp_depth": 0, "output_parity": None,
             "prompt_bucket": "16k", "prefill_chunk": 512},
        ]
        sync_coverage(plan)
        identity_a = make_identity()
        identity_b = make_identity()
        identity_b["sdk_commit"] = fake_hex("other-sdk", 64)
        identity_b["source_revision"] = identity_b["sdk_commit"][:12]
        identity_b["weights_sha256"] = fake_hex("other-weights", 64)
        receipts = []
        for row_index, identity in enumerate((identity_a, identity_b)):
            row = scenario["grid"][row_index]
            for arm in ("A", "B"):
                receipts.append(make_parity_receipt(
                    scenario, row, arm, identity=identity,
                    prompt_sha=fake_hex(f"prompt-row-{row_index}", 64),
                ))
        with tempfile.TemporaryDirectory() as raw:
            result = q.evaluate_parity(plan, write_parity_dir(Path(raw), receipts))
            self.assertEqual(result["status"], "FAILED")
            self.assertIn("identity differs across parity receipts", " ".join(result["issues"]))
            self.assertEqual(result["scenario_results"][0]["status"], "FAILED")

    def test_parity_fast_mtp_divergence_not_masked_by_byte_exact(self) -> None:
        plan = q.build_plan()
        ids = ["decode-plain-greedy", "decode-mtp-greedy", "decode-mtp-byte-exact"]
        scenarios = [copy.deepcopy(next(s for s in plan["parity_scenarios"] if s["id"] == scenario_id)) for scenario_id in ids]
        scenarios[0]["grid"] = [next(row for row in scenarios[0]["grid"] if row["prompt_bucket"] == "4k")]
        scenarios[1]["grid"] = [next(row for row in scenarios[1]["grid"] if row["prompt_bucket"] == "4k" and row["mtp_depth"] == 3)]
        scenarios[2]["grid"] = [next(row for row in scenarios[2]["grid"] if row["prompt_bucket"] == "4k")]
        for scenario in scenarios:
            scenario["arms"] = ["A"]
            scenario["min_repeats"] = 1
        plan["parity_scenarios"] = scenarios
        plan["parity_equivalence_groups"] = [q.build_equivalence_groups()[0]]
        sync_coverage(plan)
        prompt_sha = fake_hex("p", 64)
        plain = make_parity_receipt(scenarios[0], scenarios[0]["grid"][0], "A", tokens=[1, 2, 3], prompt_sha=prompt_sha)
        fast = make_parity_receipt(scenarios[1], scenarios[1]["grid"][0], "A", tokens=[9, 9, 9], prompt_sha=prompt_sha)
        exact = make_parity_receipt(scenarios[2], scenarios[2]["grid"][0], "A", tokens=[1, 2, 3], prompt_sha=prompt_sha)
        with tempfile.TemporaryDirectory() as raw:
            result = q.evaluate_parity(plan, write_parity_dir(Path(raw), [plain, fast, exact]))
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(result["equivalence_results"][0]["status"], "FAILED")
            self.assertEqual(result["equivalence_results"][0]["checks"], 1)
        fast_same = make_parity_receipt(scenarios[1], scenarios[1]["grid"][0], "A", tokens=[1, 2, 3], prompt_sha=prompt_sha)
        with tempfile.TemporaryDirectory() as raw:
            result = q.evaluate_parity(plan, write_parity_dir(Path(raw), [plain, fast_same, exact]))
            self.assertEqual(result["status"], "VALIDATED")
            self.assertEqual(result["equivalence_results"][0]["status"], "VALIDATED")

    def test_parity_non_mtp_requires_null_activity(self) -> None:
        plan, scenario = narrow_parity_plan("decode-plain-greedy", row_index=0, arms=["A", "B"], min_repeats=1)
        row = scenario["grid"][0]
        valid = make_parity_receipt(scenario, row, "B")
        q.validate_parity_receipt(valid, scenario, plan, "valid")
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(make_parity_receipt(scenario, row, "B", mtp_activity={"rounds": 1, "proposed": 1, "accepted": 1, "emitted": 1}), scenario, plan, "nonzero")

    def test_parity_rollback_envs(self) -> None:
        plan = q.build_plan()
        all_off = next(s for s in plan["parity_scenarios"] if s["id"] == "rollback-all-off")
        row = all_off["grid"][1]
        receipt = make_parity_receipt(all_off, row, "ALL-OFF")
        self.assertEqual(receipt["env"], q.ROLLBACK_ALL_ENV)
        q.validate_parity_receipt(receipt, all_off, plan, "all off")
        key_scenario = next(s for s in plan["parity_scenarios"] if s["id"] == "rollback-GDN_STEP_ROWS")
        row = key_scenario["grid"][0]
        receipt = make_parity_receipt(key_scenario, row, "B-rollback")
        self.assertEqual(receipt["env"], {q.EXACT_PACKAGE_KEY: "1", "DARKBLOOM_QWEN4_GDN_STEP_ROWS": "4"})
        q.validate_parity_receipt(receipt, key_scenario, plan, "per key")

    def test_parity_wide_mtp_route_witness_required(self) -> None:
        plan = q.build_plan()
        scenario = next(s for s in plan["parity_scenarios"] if s["id"] == "wide-mtp-route-witness")
        row = scenario["grid"][0]
        valid = make_parity_receipt(scenario, row, "A")
        q.validate_parity_receipt(valid, scenario, plan, "valid witness")
        without = make_parity_receipt(scenario, row, "A", witnesses={})
        with self.assertRaises(q.AbbaError):
            q.validate_parity_receipt(without, scenario, plan, "missing route witness")
        with_route = make_parity_receipt(
            scenario, row, "A", witnesses={}, route_summary={
                "decode": "inline-mtp",
                "mtp": "inline-fixed-k3,verify=rectangular,rounds=4,proposed=9,accepted=5,emitted=7",
                "outputParity": "fast",
                "verificationRoute": q.VERIFICATION_ROUTE["fast"],
                "wideRoute": "qmv_wide",
            },
        )
        q.validate_parity_receipt(with_route, scenario, plan, "route witness")

    def test_parity_equivalence_groups(self) -> None:
        plan, scenario = narrow_parity_plan("chunked-continuation", row_index=0, arms=["A"], min_repeats=1,
                                            equivalence_groups=[q.build_equivalence_groups()[2]])
        scenario["grid"] = [
            {"mode": "greedy", "seed": None, "batch_size": 1, "mtp_depth": 0, "output_parity": None,
             "prompt_bucket": "16k", "prefill_chunk": 512},
            {"mode": "greedy", "seed": None, "batch_size": 1, "mtp_depth": 0, "output_parity": None,
             "prompt_bucket": "16k", "prefill_chunk": 4096},
        ]
        sync_coverage(plan)
        receipts = [
            make_parity_receipt(scenario, row, "A", tokens=[1, 2, 3], prompt_sha=fake_hex("same-prompt", 64))
            for row in scenario["grid"]
        ]
        with tempfile.TemporaryDirectory() as raw:
            result = q.evaluate_parity(plan, write_parity_dir(Path(raw), receipts))
            self.assertEqual(result["status"], "VALIDATED")
            self.assertEqual(result["equivalence_results"][0]["status"], "VALIDATED")
            self.assertEqual(result["equivalence_results"][0]["checks"], 1)
        receipts[1]["tokens"] = [1, 2, 4]
        receipts[1]["token_sha256"] = q.sha256_int_list(receipts[1]["tokens"])
        with tempfile.TemporaryDirectory() as raw:
            result = q.evaluate_parity(plan, write_parity_dir(Path(raw), receipts))
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(result["equivalence_results"][0]["status"], "FAILED")


class CliAndSafetyTests(unittest.TestCase):
    def _prepare(self, tmp: Path, blocks: int = 3) -> tuple[Path, Path, Path]:
        plan_path = tmp / "plan.json"
        manifest_path = tmp / "manifest.jsonl"
        pins_path = tmp / "pins.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(q.main(["plan", "--blocks", str(blocks), "--out", str(plan_path)]), 0)
        q.write_json(pins_path, make_pins())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(q.main(["manifest", "--plan", str(plan_path), "--out", str(manifest_path)]), 0)
        return plan_path, manifest_path, pins_path

    def test_cli_plan_manifest_commands_evaluate_unrun(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan_path, manifest_path, pins_path = self._prepare(tmp)
            plan = q.read_json(plan_path)
            self.assertEqual(len(plan["throughput_comparisons"]), 36)
            self.assertEqual(plan["throughput_comparisons"][0]["blocks"], 3)
            self.assertEqual(len(q.expand_manifest_samples(plan)), 36 * 14)
            commands_path = tmp / "commands.jsonl"
            summary_json = tmp / "summary.json"
            summary_md = tmp / "summary.md"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(q.main(["commands", "--plan", str(plan_path), "--manifest", str(manifest_path),
                                         "--pins", str(pins_path), "--out", str(commands_path)]), 0)
            lines = [json.loads(line) for line in commands_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 36 * 14)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = q.main(["evaluate", "--plan", str(plan_path), "--out-json", str(summary_json),
                               "--out-md", str(summary_md)])
            self.assertEqual(code, 1)
            summary = q.read_json(summary_json)
            self.assertEqual(summary["overall_status"], "UNRUN")
            self.assertIn("UNRUN", summary_md.read_text(encoding="utf-8"))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(q.main(["validate-plan", "--plan", str(tmp / "missing.json")]), 2)
                self.assertEqual(q.main(["plan", "--blocks", "2", "--out", str(tmp / "bad.json")]), 2)

    def test_cli_commands_rejects_tampered_truncated_duplicate_and_malformed_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan_path, manifest_path, pins_path = self._prepare(tmp)
            commands_path = tmp / "commands.jsonl"
            original = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]

            tampered = copy.deepcopy(original)
            tampered[0]["env"] = {"DARKBLOOM_QWEN4_EXACT_PACKAGE": "1"}
            q.dump_jsonl(manifest_path, tampered)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(q.main(["commands", "--plan", str(plan_path), "--manifest", str(manifest_path),
                                         "--pins", str(pins_path), "--out", str(commands_path)]), 2)

            q.dump_jsonl(manifest_path, original[:-3])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(q.main(["commands", "--plan", str(plan_path), "--manifest", str(manifest_path),
                                         "--pins", str(pins_path), "--out", str(commands_path)]), 2)

            q.dump_jsonl(manifest_path, original + [original[0]])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(q.main(["commands", "--plan", str(plan_path), "--manifest", str(manifest_path),
                                         "--pins", str(pins_path), "--out", str(commands_path)]), 2)

            manifest_path.write_text("{not json\n", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(q.main(["commands", "--plan", str(plan_path), "--manifest", str(manifest_path),
                                         "--pins", str(pins_path), "--out", str(commands_path)]), 2)

    def test_cli_evaluate_reports_confounded_overall(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            plan, _ = narrow_throughput_plan("A-to-B/q4-4k-decode-plain", blocks=6)
            plan_path = tmp / "plan.json"
            q.write_json(plan_path, plan)
            pins = make_pins()
            run_dir = write_run(tmp, plan, pins, factors={i: 1.10 for i in range(6)}, load_by_arm={"A": 0.10, "B": 0.18})
            summary_json = tmp / "summary.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = q.main(["evaluate", "--plan", str(plan_path), "--run-dir", str(run_dir),
                               "--out-json", str(summary_json)])
            self.assertEqual(code, 1)
            summary = q.read_json(summary_json)
            self.assertEqual(summary["throughput"]["status"], "CONFOUNDED")
            self.assertEqual(summary["overall_status"], "CONFOUNDED")

    def test_cli_evaluate_malformed_plan_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            bad_plan = tmp / "plan.json"
            bad_plan.write_text("{bad", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(q.main(["evaluate", "--plan", str(bad_plan)]), 2)

    def test_harness_is_offline_pure_stdlib(self) -> None:
        source = (Path(__file__).resolve().parent / "qwen4_abba.py").read_text(encoding="utf-8")
        for forbidden in ("subprocess", "os.system", "urllib", "socket", "http.client",
                          "requests", "xcodebuild", "BenchCBv2 --"):
            self.assertNotIn(forbidden, source)
        self.assertIn("def validate_bench_receipt", source)
        self.assertIn("def evaluate_parity", source)


if __name__ == "__main__":
    unittest.main()
