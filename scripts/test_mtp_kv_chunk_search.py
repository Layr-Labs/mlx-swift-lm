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
        with self.assertRaises(ValueError):
            search.packed_bytes_per_token_per_layer(search.QUANT_PROFILES["balanced"], 32, 1)
        with self.assertRaises(ValueError):
            search.packed_bytes_per_token_per_layer(search.QUANT_PROFILES["balanced"], 96, 1)

    def test_recent_band_and_long_context_memory(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        balanced = search.QUANT_PROFILES["balanced"]
        short = search.kv_memory_for_sequence(profile, balanced, 64)
        # Packed mirror + exact native recent band both exist below the 128-token band.
        self.assertGreater(short["ratio_effective_vs_native"], 1.0)
        self.assertAlmostEqual(short["ratio_effective_vs_native"], 1.3125, places=12)
        mid = search.kv_memory_for_sequence(profile, balanced, 1024)
        self.assertAlmostEqual(mid["ratio_effective_vs_native"], 0.4375, places=12)
        long = search.kv_memory_for_sequence(profile, balanced, 32768)
        self.assertAlmostEqual(long["native_bytes"], 640 * (1 << 20))
        self.assertAlmostEqual(long["ratio_effective_vs_native"], 202.5 / 640.0, places=6)
        self.assertLess(
            long["ratio_effective_vs_native"], mid["ratio_effective_vs_native"]
        )

    def test_sliding_window_geometry_caps_sliding_rows(self) -> None:
        profile = search.MODEL_PROFILES["gemma4-26b-a4b"]
        balanced = search.QUANT_PROFILES["balanced"]
        at_2k = search.kv_memory_for_sequence(profile, balanced, 2048)
        at_128k = search.kv_memory_for_sequence(profile, balanced, 131072)
        self.assertEqual(at_2k["native_bytes"], 240 * (1 << 20))
        # Full layers keep growing while sliding layers stay at their 1024-token window.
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
        zero = search.MTPConfig("off", max_drafts=2)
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
        ratio = quantized / plain
        self.assertAlmostEqual(
            ratio, search.BASE_SCENARIO.quant_decode_factor * search.BASE_SCENARIO.chaining_penalty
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
        # 16K stripe was rejected at 32K in the historical ledger.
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
        qwen_combos = search.combinations_for(qwen)
        gemma_combos = search.combinations_for(gemma)
        self.assertEqual(len(qwen_combos), 4 * 5 * 6)
        self.assertEqual(len(gemma_combos), 4 * 8 * 17)
        for combo in qwen_combos + gemma_combos:
            gates = search.required_gates(qwen if combo.profile_key == qwen.key else gemma, combo)
            self.assertIn("G0_rollback_all_off", gates)
            if combo.quant != "native":
                self.assertIn("G2_kv_quality_teacher_forced", gates)
            if combo.mtp.enabled:
                self.assertIn("G1_token_parity_and_mtp_witness", gates)

    def test_qwen4_exact_token_class_is_native_baseline_chunk_only(self) -> None:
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
        for row in first["exact_token_rankings"]["solo_decode"]:
            self.assertEqual(row["combo"]["quality_class"], "exact_tokens")
        self.assertEqual(first["assumptions"]["gpu_evidence"], "UNRUN")
        self.assertIn("quant_memory", first)
        self.assertIn("one_factor", first)

    def test_gemma4_off_exact_switch_combinations_are_enumerated(self) -> None:
        profile = search.MODEL_PROFILES["gemma4-26b-a4b"]
        configs = search.mtp_configs(profile)
        labels = {c.label() for c in configs}
        self.assertIn("adaptive(max=2)+width-learning+early-drafts+columns-as-rows", labels)
        self.assertIn("fixed-k2+early-drafts+columns-as-rows", labels)
        self.assertNotIn("adaptive(max=2)+width-learning", {c.label() for c in configs if c.early_drafts})

    def test_abba_plan_arms_and_schedules(self) -> None:
        profile = search.MODEL_PROFILES["qwen4-35b-a3b"]
        result = search.search_profile(profile)
        plan = search.build_abba_plan(profile, result)
        arms = {arm["arm"]: arm for arm in plan["gates"]["G3_abba_performance"]["arms"]}
        self.assertIn("prod_default", arms)
        self.assertIn("parent_all_off", arms)
        self.assertIn("quant_balanced", arms)
        self.assertIn("robust_best_with_quality_first_quant", arms)
        for arm in arms.values():
            self.assertEqual(arm["env"]["MLX_ENABLE_TF32"], "0")
            roles = [s["role"] for s in arm["abba_schedule"]]
            self.assertEqual(roles, ["A", "B", "B", "A", "B", "A", "A", "B"])
            for slot in arm["abba_schedule"]:
                if slot["role"] == "A":
                    self.assertEqual(slot["arm"], "prod_default")
                else:
                    self.assertEqual(slot["arm"], arm["arm"])
            if arm["combo"]["quant"] != "native" or arm["combo"]["mtp"]["mode"] == "adaptive":
                self.assertTrue(arm["runner"].startswith("provider-serving"))
                self.assertIsNone(arm["example_command"])
            else:
                self.assertEqual(arm["runner"], "BenchCBv2+env")
                self.assertIn("BenchCBv2", arm["example_command"])
        self.assertIn("G0_rollback_all_off", plan["gates"])
        self.assertIn("G3_abba_performance", plan["gates"])
        self.assertTrue(any("chaining" in site for site in plan["dispatch_sites"]))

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
                    "--json-out",
                    str(work / "plan.json"),
                    "--markdown-out",
                    str(work / "plan.md"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads((work / "plan.json").read_text())
            self.assertEqual(data["schema"], search.SCHEMA)
            self.assertEqual(data["gpu_evidence"], "UNRUN")
            self.assertIn("qwen4-35b-a3b", data["plans"])
            self.assertIn("ABBA benchmark plan", (work / "plan.md").read_text())
            self.assertIn("GPU/M5 UNRUN", (work / "plan.md").read_text())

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
            (root / "ignore.json").write_text("{}")
            rows = search.calibrate_receipts(list(root.rglob("*.json")))
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]["ttftMs"], 100.0)
            self.assertAlmostEqual(rows[0]["decodeTokensPerSecond"], 99 / 0.9)


if __name__ == "__main__":
    unittest.main()
