#!/usr/bin/env python3
"""Tests for scripts/mtp_kv_chunk_search.py (stdlib unittest only)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_kv_chunk_search as search  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FIXTURE = (
    REPO
    / "docs/benchmarks/mtp-kv-chunk-combination-plan-2026-12-16"
    / "benchcbv2_example_commands.json"
)


def parse_benchcbv2_argv(arguments: list[str]) -> dict:
    """Mirror the subset of BenchOptions.parse guards used by emitted examples."""
    options: dict = {
        "modelPath": "",
        "mode": "all",
        "profile": "stock",
        "prefillChunk": 512,
        "soloStripe": None,
        "mtpDepth": 0,
        "outputParityWasSpecified": False,
        "promptFile": None,
        "receiptPath": None,
        "steps": 128,
        "modelRevision": "",
        "mlxSwiftRevision": "",
        "gpuLockOwner": "",
    }
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if not argument.startswith("--"):
            raise AssertionError(f"unexpected value {argument!r}")
        if index + 1 >= len(arguments):
            raise AssertionError(f"missing value for {argument}")
        value = arguments[index + 1]
        index += 2
        if argument == "--model":
            options["modelPath"] = value
        elif argument == "--mode":
            if value not in ("all", "correctness", "perf", "profile"):
                raise AssertionError(f"invalid mode {value}")
            options["mode"] = value
        elif argument == "--profile":
            if value not in ("stock", "prefill", "decode", "full"):
                raise AssertionError(f"invalid profile {value}")
            options["profile"] = value
        elif argument == "--prefill-chunk":
            options["prefillChunk"] = int(value)
            if options["prefillChunk"] <= 0:
                raise AssertionError("prefill-chunk must be positive")
        elif argument == "--solo-stripe":
            options["soloStripe"] = int(value)
            if options["soloStripe"] <= 0:
                raise AssertionError("solo-stripe must be positive")
        elif argument == "--mtp-depth":
            options["mtpDepth"] = int(value)
            if not 0 <= options["mtpDepth"] <= 4:
                raise AssertionError("mtp-depth must be 0...4")
        elif argument == "--output-parity":
            if value not in ("fast", "byte-exact"):
                raise AssertionError("invalid output-parity")
            options["outputParityWasSpecified"] = True
        elif argument == "--prompt-file":
            options["promptFile"] = value
        elif argument == "--receipt":
            options["receiptPath"] = value
        elif argument == "--steps":
            options["steps"] = int(value)
            if options["steps"] <= 0:
                raise AssertionError("steps must be positive")
        elif argument == "--model-revision":
            options["modelRevision"] = value
        elif argument == "--mlx-swift-revision":
            options["mlxSwiftRevision"] = value
        elif argument == "--gpu-lock-owner":
            options["gpuLockOwner"] = value
        else:
            raise AssertionError(f"unknown option {argument}")
    if not options["modelPath"]:
        raise AssertionError("missing --model")
    if options["outputParityWasSpecified"]:
        if options["profile"] not in ("decode", "full"):
            raise AssertionError("--output-parity requires profile decode or full")
        if options["mtpDepth"] <= 0:
            raise AssertionError("--output-parity requires --mtp-depth > 0")
    if options["promptFile"] is None and (
        options["profile"] != "stock"
        or options["mtpDepth"] > 0
        or options["outputParityWasSpecified"]
    ):
        raise AssertionError("optimization/MTP flags require campaign --prompt-file")
    if options["promptFile"] is not None and options["receiptPath"] is None:
        raise AssertionError("--prompt-file requires --receipt")
    if options["receiptPath"] is not None:
        if options["promptFile"] is None:
            raise AssertionError("--receipt requires --prompt-file")
        if options["steps"] != 1024:
            raise AssertionError("campaign receipts require --steps 1024")
        for field in ("modelRevision", "mlxSwiftRevision", "gpuLockOwner"):
            if not options[field]:
                raise AssertionError(f"missing provenance field {field}")
        if options["profile"] == "stock":
            if (
                options["prefillChunk"] != 512
                or options["soloStripe"] is not None
                or options["mtpDepth"] != 0
            ):
                raise AssertionError("stock receipt requires 512/no stripe/no MTP")
        elif options["profile"] == "prefill":
            if options["mtpDepth"] != 0:
                raise AssertionError("prefill profile has no decode drafter")
        elif options["profile"] == "decode":
            if options["prefillChunk"] != 512 or options["soloStripe"] is not None:
                raise AssertionError("decode receipt keeps stock prefill route")
    return options


class QuantizationTests(unittest.TestCase):
    def test_identities_match_sdk_profile_names(self) -> None:
        self.assertIsNone(search.QUANT_PROFILES["native"].identity())
        self.assertEqual(
            search.QUANT_PROFILES["balanced"].identity(),
            "affine-v2-k4v4-g64-f32-h128-s1-r128",
        )
        self.assertEqual(
            search.QUANT_PROFILES["k8v4"].identity(),
            "affine-v2-k8v4-g64-f32-h128-s1-r128",
        )
        self.assertEqual(
            search.QUANT_PROFILES["k8v8"].identity(),
            "affine-v2-k8v8-g64-f32-h128-s1-r128",
        )

    def test_packed_ratios_are_head_dim_independent(self) -> None:
        expected = {"balanced": 0.3125, "k8v4": 0.4375, "k8v8": 0.5625}
        for head_dim in (64, 128, 256, 512):
            native = search.native_bytes_per_token_per_layer(1, head_dim)
            for name, ratio in expected.items():
                packed = search.packed_bytes_per_token_per_layer(
                    search.QUANT_PROFILES[name], head_dim, 1
                )
                self.assertAlmostEqual(packed / native, ratio, places=12)

    def test_invalid_geometry_is_rejected(self) -> None:
        for head_dim in (0, -64, 32, 96, 576, 1024):
            with self.assertRaises(ValueError):
                search.packed_bytes_per_token_per_layer(
                    search.QUANT_PROFILES["balanced"], head_dim, 1
                )

    def test_recent_band_and_long_context_memory(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        balanced = search.QUANT_PROFILES["balanced"]
        short = search.kv_memory_for_sequence(profile, balanced, 64)
        self.assertGreater(short["ratio_effective_vs_native"], 1.0)
        self.assertAlmostEqual(short["ratio_effective_vs_native"], 1.3125, places=12)
        mid = search.kv_memory_for_sequence(profile, balanced, 1024)
        self.assertAlmostEqual(mid["ratio_effective_vs_native"], 0.4375, places=12)
        long = search.kv_memory_for_sequence(profile, balanced, 32768)
        self.assertAlmostEqual(long["native_bytes"], 640 * (1 << 20))
        self.assertAlmostEqual(long["ratio_effective_vs_native"], 202.5 / 640.0, places=6)
        self.assertLess(long["ratio_effective_vs_native"], mid["ratio_effective_vs_native"])

    def test_sliding_window_geometry_caps_sliding_rows(self) -> None:
        profile = search.MODEL_PROFILES["gemma4-26b-a4b"]
        balanced = search.QUANT_PROFILES["balanced"]
        at_2k = search.kv_memory_for_sequence(profile, balanced, 2048)
        at_128k = search.kv_memory_for_sequence(profile, balanced, 131072)
        self.assertEqual(at_2k["native_bytes"], 240 * (1 << 20))
        self.assertGreater(at_128k["native_bytes"], at_2k["native_bytes"] * 10)
        self.assertLess(at_128k["native_bytes"], at_2k["native_bytes"] * 13)
        self.assertLess(at_128k["ratio_effective_vs_native"], 0.35)
        self.assertGreater(at_128k["ratio_effective_vs_native"], 0.31)


class MTPModelTests(unittest.TestCase):
    def test_expected_committed_tokens_and_monotonic_round_cost(self) -> None:
        scenario = search.BASE_SCENARIO
        self.assertEqual(
            search.mtp_round_speedup(0, search.MTPConfig("off", max_drafts=3), scenario), 1.0
        )
        p = scenario.acceptance_p
        for depth in (1, 2, 3):
            speedup = search.mtp_round_speedup(
                depth, search.MTPConfig("fixed", depth=depth), scenario
            )
            committed = sum(p**i for i in range(depth + 1))
            cost = 1.0 + depth * scenario.draft_ratio + depth * scenario.verify_marginal_ratio
            self.assertAlmostEqual(speedup, committed / cost, places=12)

    def test_exact_switches_only_reduce_round_cost(self) -> None:
        scenario = search.BASE_SCENARIO
        plain = search.mtp_round_speedup(2, search.MTPConfig("fixed", depth=2), scenario)
        early = search.mtp_round_speedup(
            2, search.MTPConfig("fixed", depth=2, early_drafts=True), scenario
        )
        columns = search.mtp_round_speedup(
            2, search.MTPConfig("fixed", depth=2, columns_as_rows=True), scenario
        )
        self.assertGreater(early, plain)
        self.assertGreater(columns, plain)
        zero = search.MTPConfig("off", max_drafts=3)
        self.assertEqual(search.mtp_speedup(zero, scenario), 1.0)

    def test_adaptive_tracks_best_depth_with_width_learning_bonus(self) -> None:
        scenario = search.BASE_SCENARIO
        adaptive = search.MTPConfig("adaptive", max_drafts=3)
        adaptive_wl = search.MTPConfig("adaptive", max_drafts=3, width_learning=True)
        best_fixed = max(
            search.mtp_round_speedup(k, search.MTPConfig("fixed", depth=k), scenario)
            for k in range(1, 4)
        )
        self.assertAlmostEqual(
            search.mtp_speedup(adaptive, scenario),
            best_fixed * scenario.adaptive_tracking,
            places=12,
        )
        self.assertAlmostEqual(
            search.mtp_speedup(adaptive_wl, scenario),
            best_fixed * scenario.adaptive_tracking * scenario.width_learning_gain,
            places=12,
        )

    def test_quantized_storage_chaining_penalty_applies_with_mtp(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        workload = search.WORKLOADS[0]
        chunk = profile.baseline_chunk
        quant = search.QUANT_PROFILES["balanced"]
        mtp = search.MTPConfig("fixed", depth=2)
        plain = search.decode_relative(
            profile, search.QUANT_PROFILES["native"], mtp, chunk, workload, search.BASE_SCENARIO
        )
        quantized = search.decode_relative(
            profile, quant, mtp, chunk, workload, search.BASE_SCENARIO
        )
        self.assertAlmostEqual(
            quantized / plain,
            search.BASE_SCENARIO.quant_decode_factor * search.BASE_SCENARIO.chaining_penalty,
        )
        no_mtp = search.decode_relative(
            profile,
            quant,
            search.MTPConfig("off", max_drafts=3),
            chunk,
            workload,
            search.BASE_SCENARIO,
        )
        self.assertAlmostEqual(
            no_mtp / 1.0,
            search.BASE_SCENARIO.quant_decode_factor,
            places=12,
        )


class ChunkGeometryTests(unittest.TestCase):
    def test_historical_prefill_prior_shape(self) -> None:
        self.assertLess(search.prefill_prior_ms(8192, 8192), search.prefill_prior_ms(2048, 8192))
        self.assertLess(search.prefill_prior_ms(2048, 8192), search.prefill_prior_ms(512, 8192))
        self.assertLess(search.prefill_prior_ms(8192, 32768), search.prefill_prior_ms(2048, 32768))
        self.assertGreater(
            search.prefill_prior_ms(16384, 32768), search.prefill_prior_ms(8192, 32768)
        )
        mid = search.prefill_prior_ms(8192, 16384)
        self.assertGreater(mid, search.prefill_prior_ms(8192, 8192))
        self.assertLess(mid, search.prefill_prior_ms(8192, 32768))

    def test_gemma_solo_stripe_differs_from_company_chunk(self) -> None:
        profile = search.MODEL_PROFILES["gemma4-26b-a4b"]
        chunk = search.ChunkGeometry("c512-s8192", 512, 8192)
        self.assertEqual(chunk.solo_effective, 8192)
        self.assertEqual(chunk.company_effective, 512)
        solo = search.WORKLOADS[0]
        mixed = search.WORKLOADS[2]
        quant = search.QUANT_PROFILES["native"]
        solo_gain = search.prefill_relative(profile, quant, chunk, solo, search.BASE_SCENARIO)
        mixed_gain = search.prefill_relative(profile, quant, chunk, mixed, search.BASE_SCENARIO)
        self.assertGreater(solo_gain, 1.0)
        self.assertEqual(mixed_gain, 1.0)

    def test_qwen4_company_grid_uses_same_grid_for_both(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        chunk = search.ChunkGeometry("grid-8192", 8192, 8192)
        self.assertEqual(chunk.solo_effective, chunk.company_effective)
        solo_gain = search.prefill_relative(
            profile, search.QUANT_PROFILES["native"], chunk, search.WORKLOADS[0], search.BASE_SCENARIO
        )
        mixed_gain = search.prefill_relative(
            profile, search.QUANT_PROFILES["native"], chunk, search.WORKLOADS[2], search.BASE_SCENARIO
        )
        self.assertGreater(solo_gain, 1.0)
        self.assertGreater(mixed_gain, 1.0)

    def test_mixed_decode_penalty_grows_with_chunk_doublings(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        workload = search.WORKLOADS[2]
        mtp = search.MTPConfig("adaptive", max_drafts=3)
        small = search.decode_relative(
            profile,
            search.QUANT_PROFILES["native"],
            mtp,
            search.ChunkGeometry("grid-4096", 4096, 4096),
            workload,
            search.BASE_SCENARIO,
        )
        large = search.decode_relative(
            profile,
            search.QUANT_PROFILES["native"],
            mtp,
            search.ChunkGeometry("grid-8192", 8192, 8192),
            workload,
            search.BASE_SCENARIO,
        )
        self.assertGreater(small, large)


class SearchAndPlanTests(unittest.TestCase):
    def test_combination_counts_and_gates(self) -> None:
        qwen = search.MODEL_PROFILES["qwen4-35b-a3b"]
        gemma = search.MODEL_PROFILES["gemma4-26b-a4b"]
        self.assertEqual(len(search.combinations_for(qwen)), 4 * 5 * 5)
        self.assertEqual(len(search.combinations_for(gemma)), 4 * 8 * 4)
        self.assertEqual(len(search.combinations_for(qwen, include_conditional=True)), 4 * 5 * 6)
        self.assertEqual(len(search.combinations_for(gemma, include_conditional=True)), 4 * 8 * 17)
        for combo in search.combinations_for(gemma):
            self.assertEqual(combo.mtp.conditional_prs(), [])
            gates = search.required_gates(gemma, combo)
            self.assertIn("G0_rollback_all_off", gates)
            self.assertNotIn("G0b_unmerged_pr_required", gates)
            if combo.quant != "native":
                self.assertIn("G2_kv_quality_teacher_forced", gates)
            if combo.mtp.enabled:
                self.assertIn("G1_token_parity_and_mtp_witness", gates)

    def test_conditional_switches_are_absent_on_base_and_labeled(self) -> None:
        qwen = search.MODEL_PROFILES["qwen4-35b-a3b"]
        base_result = search.search_profile(qwen)
        self.assertFalse(base_result["assumptions"]["include_conditional_switches"])
        for rows in base_result["rankings"].values():
            for row in rows:
                self.assertEqual(row["combo"]["availability"], "on_base_70a1522f")
                self.assertEqual(row["combo"]["required_unmerged_prs"], [])
        conditional = search.search_profile(qwen, include_conditional=True)
        self.assertTrue(conditional["assumptions"]["include_conditional_switches"])
        labels = {
            row["combo"]["mtp_label"]
            for row in conditional["one_factor"]
            if row["combo"]["availability"] == "conditional_unmerged"
        }
        self.assertIn("adaptive(max=3)+width-learning", labels)
        row = next(
            row for row in conditional["one_factor"] if row["family"] == "mtp_exact_switch_conditional"
        )
        self.assertIn("PR #628 (SW-23)", row["combo"]["required_unmerged_prs"])
        self.assertIn("G0b_unmerged_pr_required", row["combo"]["gates"])
        gemma = search.MODEL_PROFILES["gemma4-26b-a4b"]
        gemma_conditional = search.search_profile(gemma, include_conditional=True)
        gemma_cond_row = next(
            row for row in gemma_conditional["one_factor"]
            if row["family"] == "mtp_exact_switch_conditional"
            and "early-drafts" in row["knob"]
        )
        prs = gemma_cond_row["combo"]["required_unmerged_prs"]
        self.assertIn("PR #628 (SW-23)", prs)
        self.assertTrue(any("PR #630 (SW-27)" in pr for pr in prs) or "early-drafts" in gemma_cond_row["knob"])

    def test_qwen4_token_parity_hypothesis_is_native_baseline_chunk_only(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        for combo in search.combinations_for(profile):
            gates = search.required_gates(profile, combo)
            exact = not any(g.startswith("G2_") for g in gates)
            self.assertEqual(exact, combo.quant == "native" and combo.chunk == profile.baseline_chunk)

    def test_search_rankings_are_sorted_and_deterministic(self) -> None:
        first = search.search_profile(search.MODEL_PROFILES["qwen4-35b-a3b"])
        second = search.search_profile(search.MODEL_PROFILES["qwen4-35b-a3b"])
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        robust = first["robust"]
        values = [row["combined_median_lift_vs_default"] for row in robust]
        self.assertEqual(values, sorted(values, reverse=True))
        for rows in first["rankings"].values():
            medians = [row["median_lift_vs_default"] for row in rows]
            self.assertEqual(medians, sorted(medians, reverse=True))
            for row in rows:
                self.assertGreater(row["median_lift_vs_parent"], 0.0)
                self.assertGreaterEqual(row["win_rate_vs_default"], 0.0)
        for row in first["token_parity_rankings"]["solo_decode"]:
            self.assertEqual(
                row["combo"]["quality_class"], "token_parity_hypothesis_g1"
            )
        self.assertEqual(first["assumptions"]["gpu_evidence"], "UNRUN")
        self.assertIn("quant_memory", first)
        self.assertIn("one_factor", first)

    def test_scenario_axes_document_base_point_outside_grid(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        axes = search.search_profile(profile)["scenario_axes"]
        self.assertEqual(axes["base_point"]["chaining_penalty"], 0.93)
        self.assertNotIn(axes["base_point"]["chaining_penalty"], axes["chaining_penalty"])
        self.assertIn("outside the 216-scenario grid", axes["base_point_note"])
        self.assertEqual(axes["fixed"]["mixed_penalty_per_doubling"], 0.02)

    def test_qwen4_baseline_grid_is_assumption_and_parameterized(self) -> None:
        qwen = search.MODEL_PROFILES["qwen4-35b-a3b"]
        default = search.search_profile(qwen)
        self.assertEqual(default["assumptions"]["baseline_chunk"], "chunk=2048,stripe=2048")
        self.assertIn("512", default["assumptions"]["baseline_assumption"])
        self.assertIn("assumption", default["assumptions"]["baseline_assumption"].lower())
        sensitivity = default["baseline_sensitivity"]
        self.assertIn("512", sensitivity)
        self.assertIn("2048", sensitivity)
        self.assertGreater(sensitivity["512"]["8192"], sensitivity["2048"]["8192"])
        self.assertGreater(sensitivity["512"]["4096"], sensitivity["2048"]["4096"])
        at_512 = search.search_profile(qwen, baseline_grid=512)
        self.assertEqual(at_512["assumptions"]["baseline_chunk"], "chunk=512,stripe=512")
        arm_2048 = next(
            row for row in default["one_factor"]
            if row["family"] == "chunk_geometry" and "chunk=8192" in row["knob"]
        )
        arm_512 = next(
            row for row in at_512["one_factor"]
            if row["family"] == "chunk_geometry" and "chunk=8192" in row["knob"]
        )
        self.assertGreater(
            arm_512["e2e_lift_vs_default"]["solo_long_prefill"],
            arm_2048["e2e_lift_vs_default"]["solo_long_prefill"],
        )
        with self.assertRaises(ValueError):
            search.search_profile(qwen, baseline_grid=1234)
        with self.assertRaises(ValueError):
            search.search_profile(search.MODEL_PROFILES["gemma4-26b-a4b"], baseline_grid=512)

    def test_gemma4_mtp_configs_base_and_conditional(self) -> None:
        profile = search.MODEL_PROFILES["gemma4-26b-a4b"]
        base_labels = [c.label() for c in search.mtp_configs(profile)]
        self.assertEqual(
            base_labels, ["off", "adaptive(max=2)", "fixed-k1", "fixed-k2"]
        )
        conditional_labels = {c.label() for c in search.mtp_configs(profile, include_conditional=True)}
        self.assertIn("adaptive(max=2)+width-learning+early-drafts+columns-as-rows", conditional_labels)
        self.assertIn("fixed-k2+early-drafts+columns-as-rows", conditional_labels)
        self.assertEqual(len(conditional_labels), 17)

    def test_tf32_serving_posture_is_documented_default_on(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        combo = search.production_default_combo(profile)
        env = search.arm_env(profile, combo)
        self.assertEqual(env["MLX_ENABLE_TF32"], "1")
        result = search.search_profile(profile)
        plan = search.build_abba_plan(profile, result)
        self.assertEqual(plan["serving_posture"]["MLX_ENABLE_TF32"], "1")
        self.assertIn("M5 serving", plan["serving_posture"]["source"])
        for arm in plan["gates"]["G3_abba_performance"]["arms"]:
            self.assertEqual(arm["env"]["MLX_ENABLE_TF32"], "1")

    def test_abba_plan_arms_gates_and_schedules(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        result = search.search_profile(profile)
        plan = search.build_abba_plan(profile, result)
        arms = {arm["arm"]: arm for arm in plan["gates"]["G3_abba_performance"]["arms"]}
        self.assertIn("prod_default", arms)
        self.assertIn("parent_all_off", arms)
        self.assertIn("quant_balanced", arms)
        self.assertIn("robust_best_with_quality_first_quant", arms)
        for gate in (
            "G0_rollback_all_off",
            "G1_token_parity_and_mtp_witness",
            "G1b_switch_witness_and_rollback",
            "G2_quality",
            "G3_abba_performance",
            "G4_contention_capacity_memory",
        ):
            self.assertIn(gate, plan["gates"])
        self.assertTrue(plan["gates"]["G1b_switch_witness_and_rollback"])
        self.assertTrue(plan["gates"]["G4_contention_capacity_memory"])
        for arm in arms.values():
            self.assertEqual(arm["env"]["MLX_ENABLE_TF32"], "1")
            roles = [s["role"] for s in arm["abba_schedule"]]
            self.assertEqual(roles, ["A", "B", "B", "A", "B", "A", "A", "B"])
            self.assertEqual(arm["requires_unmerged_prs"], [])
            for slot in arm["abba_schedule"]:
                if slot["role"] == "A":
                    self.assertEqual(slot["arm"], "prod_default")
                else:
                    self.assertEqual(slot["arm"], arm["arm"])
            if arm["example_arguments"] is not None:
                self.assertEqual(arm["runner"], "BenchCBv2+env")
                parsed = parse_benchcbv2_argv(arm["example_arguments"])
                self.assertEqual(parsed["steps"], 1024)
                self.assertEqual(parsed["promptFile"], "/path/to/prompt.json")
                self.assertEqual(parsed["receiptPath"], "/path/to/receipt.json")
                self.assertIn("swift run -c release BenchCBv2", arm["example_command"])
            else:
                self.assertTrue(arm["runner"].startswith("provider-serving"))
                self.assertIsNone(arm["example_command"])
        self.assertTrue(any("chaining" in site for site in plan["dispatch_sites"]))

    def test_example_commands_fixture_matches_generated_plan_and_parses(self) -> None:
        plans = {}
        for model in search.MODEL_PROFILES:
            result = search.search_profile(search.MODEL_PROFILES[model])
            plans[model] = search.build_abba_plan(search.MODEL_PROFILES[model], result)
        generated = search.example_commands_fixture(plans)
        checked_in = json.loads(FIXTURE.read_text())
        self.assertEqual(generated, checked_in)
        self.assertTrue(generated["arms"])
        saw_profiles = set()
        for arm in generated["arms"]:
            saw_profiles.add(arm["profile"])
            parsed = parse_benchcbv2_argv(arm["exampleArguments"])
            self.assertEqual(parsed["steps"], 1024)
            self.assertEqual(parsed["gpuLockOwner"], "sw59-bench")
        self.assertIn("qwen4-35b-a3b", saw_profiles)
        self.assertIn("gemma4-26b-a4b", saw_profiles)
        self.assertIn("gemma4-31b", saw_profiles)
        swift_test = REPO / "Tests/BenchCBv2Tests/BenchCBv2SearchPlanTests.swift"
        self.assertTrue(swift_test.exists())
        swift_text = swift_test.read_text()
        self.assertIn("BenchOptions.parse", swift_text)
        self.assertIn("benchcbv2_example_commands.json", swift_text)

    def test_quality_gate_covers_all_quant_profiles(self) -> None:
        thresholds = search.QUALITY_GATE["proposed_thresholds"]
        for name in ("k8v8", "k8v4", "balanced"):
            self.assertIn(name, thresholds)
            self.assertIn("ppl_delta_upper_95_ci", thresholds[name])
        self.assertIn("teacher-forced", " ".join(search.QUALITY_GATE["required_measurements"]))

    def test_cli_plan_and_search_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            script = Path(__file__).resolve().parent / "mtp_kv_chunk_search.py"
            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "plan",
                    "--model",
                    "qwen4-35b-a3b",
                    "--qwen4-baseline-grid",
                    "512",
                    "--json-out",
                    str(work / "plan.json"),
                    "--markdown-out",
                    str(work / "plan.md"),
                    "--fixture-out",
                    str(work / "fixture.json"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads((work / "plan.json").read_text())
            self.assertEqual(data["schema"], search.SCHEMA)
            self.assertEqual(data["gpu_evidence"], "UNRUN")
            self.assertEqual(data["qwen4_baseline_grid"], 512)
            self.assertEqual(data["results"]["qwen4-35b-a3b"]["assumptions"]["baseline_chunk"], "chunk=512,stripe=512")
            self.assertIn("qwen4-35b-a3b", data["plans"])
            plan_md = (work / "plan.md").read_text()
            self.assertIn("GPU/M5 UNRUN", plan_md)
            self.assertIn("G1b_switch_witness_and_rollback", plan_md)
            self.assertIn("G4_contention_capacity_memory", plan_md)
            self.assertIn("MLX_ENABLE_TF32=1", plan_md)
            fixture = json.loads((work / "fixture.json").read_text())
            self.assertTrue(fixture["arms"])
            search_result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "search",
                    "--model",
                    "qwen4-35b-a3b",
                    "--qwen4-baseline-grid",
                    "512",
                    "--json-out",
                    str(work / "search.json"),
                    "--markdown-out",
                    str(work / "search.md"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(search_result.returncode, 0, search_result.stderr)
            search_data = json.loads((work / "search.json").read_text())
            self.assertEqual(search_data["qwen4_baseline_grid"], 512)
            qwen = search_data["results"]["qwen4-35b-a3b"]
            self.assertEqual(qwen["combo_count"], 100)
            self.assertEqual(qwen["assumptions"]["baseline_chunk"], "chunk=512,stripe=512")
            self.assertIn("outside the 216-scenario grid", qwen["scenario_axes"]["base_point_note"])
            self.assertIn("Token-parity hypothesis combos", (work / "search.md").read_text())

    def test_cli_conditional_flag_marks_off_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            script = Path(__file__).resolve().parent / "mtp_kv_chunk_search.py"
            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "search",
                    "--model",
                    "gemma4-26b-a4b",
                    "--include-conditional",
                    "--json-out",
                    str(work / "search.json"),
                    "--markdown-out",
                    str(work / "search.md"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads((work / "search.json").read_text())
            self.assertTrue(data["include_conditional_switches"])
            result_json = data["results"]["gemma4-26b-a4b"]
            self.assertTrue(result_json["assumptions"]["include_conditional_switches"])
            self.assertIn("conditional_unmerged", (work / "search.md").read_text())

    def test_calibrate_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "receipt.json").write_text(
                json.dumps(
                    {
                        "mtpDepth": 2,
                        "prefillChunk": 512,
                        "profile": "decode",
                        "peakMemoryBytes": 100,
                        "phaseMetrics": {
                            "submittedAt": 1.0,
                            "firstTokenAt": 1.1,
                            "lastTokenAt": 2.0,
                            "promptTokens": 10,
                            "generatedTokens": 100,
                        },
                    }
                )
            )
            (root / "single.json").write_text(
                json.dumps(
                    {
                        "mtpDepth": 0,
                        "prefillChunk": 512,
                        "profile": "decode",
                        "phaseMetrics": {
                            "submittedAt": 1.0,
                            "firstTokenAt": 1.1,
                            "lastTokenAt": 2.0,
                            "promptTokens": 10,
                            "generatedTokens": 1,
                        },
                    }
                )
            )
            (root / "ignore.json").write_text("{}")
            rows = search.calibrate_receipts(list(root.rglob("*.json")))
            self.assertEqual(len(rows), 2)
            by_file = {Path(row["file"]).name: row for row in rows}
            self.assertAlmostEqual(by_file["receipt.json"]["ttftMs"], 100.0)
            self.assertAlmostEqual(by_file["receipt.json"]["decodeTokensPerSecond"], 99 / 0.9)
            self.assertEqual(by_file["single.json"]["decodeTokensPerSecond"], 0.0)
            script = Path(__file__).resolve().parent / "mtp_kv_chunk_search.py"
            missing = subprocess.run(
                [sys.executable, str(script), "calibrate", "--receipts", str(root / "missing")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("does not exist", missing.stderr)


if __name__ == "__main__":
    unittest.main()
