#!/usr/bin/env python3
"""Self-test for gemma4_report_v2.py (pure Python, no GPU, no model)."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gemma4_report_v2 as rep  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PARSER = os.path.join(HERE, "gemma4_report_v2.py")

CONFIGS = {
    "greedy-r1": dict(rows=1, bench_temperature=0, multi_row=0, treatment="certified"),
    "greedy-r2": dict(rows=2, bench_temperature=0, multi_row=1, treatment="certified"),
    "greedy-r3": dict(rows=3, bench_temperature=0, multi_row=1, treatment="certified"),
    "temp-r3": dict(rows=3, bench_temperature=1, multi_row=1, treatment="certified"),
    "greedy-r4": dict(rows=4, bench_temperature=0, multi_row=1, treatment="certified"),
    "greedy-r8": dict(rows=8, bench_temperature=0, multi_row=1, treatment="certified"),
    "temp-r1": dict(rows=1, bench_temperature=1, multi_row=0, treatment="certified"),
    "temp-r4": dict(rows=4, bench_temperature=1, multi_row=1, treatment="certified"),
    "fallback-r1": dict(rows=1, bench_temperature=0, multi_row=0, treatment="fallback"),
}


def row_tokens(rows, kind, seed=1729, length=8):
    out = []
    for r in range(rows):
        base = 1000 * (r + 1) + (0 if kind == "greedy" else 500)
        out.append([base + seed % 97 + i for i in range(length)])
    return out


def make_receipt(cfg_name, cell, order=1, repetition=1, steps=16, seed=1729):
    cfg = CONFIGS[cfg_name]
    rows = cfg["rows"]
    temp = cfg["bench_temperature"]
    multi = cfg["multi_row"]
    sampled_steps = min(steps, 64)
    greedy_tokens = row_tokens(rows, "greedy", seed, steps)
    sampled_tokens = row_tokens(rows, "sampled", seed, sampled_steps)
    r = {
        "schema_version": 2,
        "config": cfg_name,
        "cell": cell,
        "mode": cell,
        "order": order,
        "repetition": repetition,
        "label": f"{cfg_name}:{cell}",
        "rows": rows,
        "bench_temperature": bool(temp),
        "multi_row": bool(multi),
        "seed": seed,
        "prompt_tokens": 64,
        "steps": steps,
        "sampled_steps": sampled_steps,
        "gate_enabled": cell in ("certified", "fallback"),
        "force_fallback": cell == "fallback",
        "certified_support": cell in ("certified", "fallback"),
        "embedding_quantized": True,
        "embedding_bits": 8,
        "embedding_group_size": 64,
        "head_geometry_supported": True,
        "multi_row_enabled": cell == "certified" and bool(multi),
        "temperature_enabled": cell == "certified" and bool(temp),
        "greedy_rows_tokens": greedy_tokens,
        "sampled_rows_tokens": sampled_tokens,
        "greedy_token_count": sum(len(t) for t in greedy_tokens),
        "sampled_token_count": sum(len(t) for t in sampled_tokens),
        "greedy_decode_tps": 100.0 * rows,
        "sampled_decode_tps": 80.0 * rows,
        "greedy_per_row_decode_tps": 100.0,
        "sampled_per_row_decode_tps": 80.0,
        "greedy_decode_steps_per_second": 100.0 / (steps - 1),
        "sampled_decode_steps_per_second": 80.0 / (steps - 1),
        "greedy_certified_steps": 0,
        "greedy_certified_rows": 0,
        "sampled_certified_steps": 0,
        "sampled_certified_rows": 0,
        "greedy_offers": 0,
        "greedy_certified": 0,
        "greedy_fallbacks": 0,
        "sampled_offers": 0,
        "sampled_certified": 0,
        "sampled_fallbacks": 0,
        "certified_steps": 0,
        "certified_rows": 0,
        "offers": 0,
        "certified": 0,
        "fallbacks": 0,
        "head_builds": 0,
        "mlx_peak_memory_bytes": 20 << 30,
        "candidate_rows_last": 0,
        "candidate_rows_sum": 0,
    }
    if cell == "certified":
        gs = steps - 2
        gcells = gs
        gfall = steps - 2 - gcells
        r.update({
            "greedy_certified_steps": gs,
            "greedy_certified_rows": gs * rows,
            "greedy_offers": steps - 2,
            "greedy_certified": gcells,
            "greedy_fallbacks": gfall,
            "head_builds": 1,
            "candidate_rows_last": 500 * rows,
            "candidate_rows_sum": 500 * rows * gs,
        })
        if temp:
            ss = steps - 3
            scells = ss
            r.update({
                "sampled_certified_steps": ss,
                "sampled_certified_rows": ss * rows,
                "sampled_offers": steps - 3,
                "sampled_certified": scells,
                "sampled_fallbacks": ss - scells,
            })
        else:
            r.update({
                "sampled_offers": steps - 2,
                "sampled_fallbacks": steps - 2,
            })
        r["certified_steps"] = r["greedy_certified_steps"] + r["sampled_certified_steps"]
        r["certified_rows"] = r["greedy_certified_rows"] + r["sampled_certified_rows"]
        r["offers"] = r["greedy_offers"] + r["sampled_offers"]
        r["certified"] = r["greedy_certified"] + r["sampled_certified"]
        r["fallbacks"] = r["greedy_fallbacks"] + r["sampled_fallbacks"]
    elif cell == "fallback":
        r.update({
            "greedy_offers": steps - 2,
            "greedy_fallbacks": steps - 2,
            "sampled_offers": steps - 2,
            "sampled_fallbacks": steps - 2,
            "offers": 2 * (steps - 2),
            "fallbacks": 2 * (steps - 2),
        })
    return r


def make_matrix(reps=1, configs=None):
    rows = []
    for cfg_name, cfg in CONFIGS.items():
        if configs is not None and cfg_name not in configs:
            continue
        treatment = cfg["treatment"]
        for r in range(1, reps + 1):
            for order, cell in enumerate(
                ["baseline", treatment, treatment, "baseline"], start=1
            ):
                receipt = make_receipt(cfg_name, cell, order=order, repetition=r)
                if cell != "baseline":
                    receipt["greedy_decode_tps"] *= 1.1
                    receipt["sampled_decode_tps"] *= 1.05
                rows.append(receipt)
    return rows


META = {
    "timestamp": "20261216T052000Z",
    "chip": "Apple M5 Ultra",
    "gpu_cores": "80",
    "ram_gb": "256",
    "os_version": "macOS 27.2.1 (26B131)",
    "swift_version": "Swift 6.4",
    "git_rev": "90cc6e3f",
    "git_dirty": "0",
    "git_branch": "feat/w6n-gemma4-certified-head-v2-20261216",
    "load": "0.5",
    "model_dir": "/models/gemma-4-26b-8bit",
    "weights_hash": "a" * 64,
    "weights_files": "8",
    "metallib_sha": "49145a2c" + "0" * 56,
    "pins": "seed PINS.txt",
    "steps": "128",
    "prompt_tokens": "64",
    "repeats": 1,
    "filter": "Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2",
    "dry_run": False,
    "configs": sorted(CONFIGS),
}


def meta_for(configs=None, repeats=1):
    return dict(META, configs=list(configs or CONFIGS), repeats=repeats)


class ParserTests(unittest.TestCase):
    def test_b3_rejects_fallback_or_smaller_shape(self):
        for kind in ("greedy", "sampled"):
            for failure in ("fallback", "smaller"):
                r = make_receipt("temp-r3", "certified")
                if failure == "fallback":
                    for field in ("offers", "fallbacks"):
                        r[f"{kind}_{field}"] += 1
                        r[field] += 1
                else:
                    r[f"{kind}_certified_rows"] -= 1
                    r["certified_rows"] -= 1
                errors = rep.validate_cell(r, {})
                self.assertIn(f"{kind} requires full-batch certification without fallback", errors)

    def test_b3_rejects_ineligible_weights(self):
        r = make_receipt("greedy-r3", "certified")
        r.update(embedding_bits=4, head_geometry_supported=False, certified_support=False)
        for key in rep.EXPECT_INELIGIBLE_ZERO_KEYS:
            r[key] = 0
        self.assertIn("B3 qualification requires certified support", rep.validate_cell(r, {}))

    def test_valid_matrix_passes(self):
        rows = make_matrix(reps=2)
        report, errors, mismatches = rep.build_report(rows, meta_for(repeats=2))
        self.assertEqual(errors, [])
        self.assertEqual(mismatches, [])
        self.assertIn("**PASS**", report)
        self.assertNotIn("Not an M5 measurement", report)
        self.assertIn("greedy-r4", report)
        self.assertIn("temp-r4", report)
        self.assertIn("fallback-r1", report)

    def test_non_m5_and_dry_run_banners(self):
        meta = dict(META, chip="Apple M3 Ultra", dry_run=True)
        report, errors, mismatches = rep.build_report(make_matrix(), meta)
        self.assertEqual(errors, [])
        self.assertEqual(mismatches, [])
        self.assertIn("Not an M5 measurement", report)
        self.assertIn("DRY RUN / SELF-TEST", report)

    def test_greedy_token_mismatch_detected(self):
        rows = make_matrix()
        target = next(r for r in rows if r["config"] == "greedy-r2" and r["cell"] == "certified"
                      and r["order"] == 2)
        target["greedy_rows_tokens"][1][3] += 1
        _, errors, mismatches = rep.build_report(rows, META)
        self.assertEqual(errors, [])
        self.assertTrue(any("greedy-row1" in m[4] for m in mismatches))

    def test_sampled_token_mismatch_detected(self):
        rows = make_matrix()
        target = next(r for r in rows if r["config"] == "temp-r1" and r["cell"] == "certified"
                      and r["order"] == 3)
        target["sampled_rows_tokens"][0][0] += 7
        _, errors, mismatches = rep.build_report(rows, META)
        self.assertEqual(errors, [])
        self.assertTrue(any("sampled-row0" in m[4] for m in mismatches))

    def test_baseline_receipt_that_certified_rejected(self):
        rows = make_matrix()
        target = next(r for r in rows if r["cell"] == "baseline")
        target["certified_steps"] = 1
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("baseline cell took certified" in e for e in errors))

    def test_certified_cell_without_certification_rejected(self):
        rows = make_matrix()
        target = next(r for r in rows if r["config"] == "greedy-r4" and r["cell"] == "certified")
        target["greedy_certified_steps"] = 0
        target["greedy_certified"] = 0
        target["greedy_certified_rows"] = 0
        target["certified_steps"] = target["sampled_certified_steps"]
        target["certified_rows"] = target["sampled_certified_rows"]
        target["certified"] = target["sampled_certified"]
        target["fallbacks"] = target["offers"] - target["certified"]
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("greedy path did not certify" in e for e in errors))

    def test_temperature_cell_without_sampled_certification_rejected(self):
        rows = make_matrix()
        target = next(r for r in rows if r["config"] == "temp-r1" and r["cell"] == "certified")
        target["sampled_certified_steps"] = 0
        target["sampled_certified_rows"] = 0
        target["sampled_offers"] = target["sampled_fallbacks"] = 4
        target["sampled_certified"] = 0
        target["certified_steps"] = target["greedy_certified_steps"]
        target["certified_rows"] = target["greedy_certified_rows"]
        target["offers"] = target["greedy_offers"] + target["sampled_offers"]
        target["certified"] = target["greedy_certified"]
        target["fallbacks"] = target["offers"] - target["certified"]
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("temperature-only path did not certify" in e for e in errors))

    def test_fallback_contract_checked(self):
        rows = make_matrix()
        target = next(r for r in rows if r["cell"] == "fallback")
        target["head_builds"] = 1
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("fallback cell built a certified head" in e for e in errors))
        rows2 = make_matrix()
        target2 = next(r for r in rows2 if r["cell"] == "fallback")
        target2["fallbacks"] -= 1
        _, errors2, _ = rep.build_report(rows2, META)
        self.assertTrue(any("offers == fallbacks" in e for e in errors2))
        rows3 = make_matrix()
        target3 = next(r for r in rows3 if r["cell"] == "fallback")
        target3["greedy_certified_steps"] = 1
        _, errors3, _ = rep.build_report(rows3, META)
        self.assertTrue(any("fallback cell greedy_certified_steps must be 0" in e for e in errors3))

    def test_non_mirrored_order_rejected(self):
        rows = make_matrix()
        rows[0]["cell"], rows[3]["cell"] = rows[3]["cell"], rows[0]["cell"]
        # Ensure a syntactically valid but non-mirrored sequence is rejected.
        bad = make_matrix(configs=["greedy-r1"])
        bad[0]["cell"], bad[1]["cell"] = "certified", "baseline"
        _, errors, _ = rep.build_report(bad, meta_for(["greedy-r1"]))
        self.assertTrue(any("mirrored" in e or "orders" in e for e in errors))

    def test_row_count_mismatch_rejected(self):
        rows = make_matrix()
        target = next(r for r in rows if r["config"] == "greedy-r4" and r["cell"] == "baseline")
        target["greedy_rows_tokens"] = target["greedy_rows_tokens"][:2]
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("expected 4" in e for e in errors))

    def test_legacy_single_row_tokens_accepted(self):
        rows = [make_receipt("greedy-r1", "baseline")]
        del rows[0]["greedy_rows_tokens"]
        del rows[0]["sampled_rows_tokens"]
        rows[0]["greedy_tokens"] = row_tokens(1, "greedy")[0]
        rows[0]["sampled_tokens"] = row_tokens(1, "sampled")[0]
        rows_ok, err = rep.token_rows(rows[0], "greedy")
        self.assertIsNone(err)
        self.assertEqual(rows_ok, [rows[0]["greedy_tokens"]])

    def test_unknown_config_and_config_geometry_rejected(self):
        rows = make_matrix()
        target = next(r for r in rows if r["config"] == "greedy-r4" and r["cell"] == "baseline")
        target["config"] = "bogus-r9"
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("unknown config" in e for e in errors))
        rows = make_matrix()
        target = next(r for r in rows if r["config"] == "greedy-r4" and r["cell"] == "baseline")
        target["rows"] = 2
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("requires rows=4" in e for e in errors))

    def test_mode_and_types_rejected(self):
        rows = make_matrix()
        rows[0]["mode"] = "certified"
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("mode" in e for e in errors))
        rows = make_matrix()
        rows[0]["bench_temperature"] = 0
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("JSON booleans" in e for e in errors))
        rows = make_matrix()
        rows[0]["greedy_decode_tps"] = float("inf")
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("finite non-negative" in e for e in errors))

    def test_sampled_steps_and_token_counts_rejected(self):
        rows = make_matrix()
        rows[0]["sampled_steps"] -= 1
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("sampled_steps" in e for e in errors))
        rows = make_matrix()
        rows[0]["greedy_token_count"] += 1
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("greedy_token_count" in e for e in errors))

    def test_multi_row_certification_coverage_checked(self):
        rows = make_matrix()
        target = next(r for r in rows if r["config"] == "greedy-r4" and r["cell"] == "certified")
        target["greedy_certified_rows"] = target["greedy_certified_steps"]
        target["certified_rows"] = target["greedy_certified_rows"] + target["sampled_certified_rows"]
        _, errors, _ = rep.build_report(rows, META)
        self.assertTrue(any("multi-row greedy" in e for e in errors))

    def test_cli_exit_codes_and_output(self):
        with tempfile.TemporaryDirectory() as td:
            results = os.path.join(td, "results.jsonl")
            meta_path = os.path.join(td, "meta.json")
            out = os.path.join(td, "report.md")
            with open(results, "w", encoding="utf-8") as fh:
                for r in make_matrix():
                    fh.write(json.dumps(r) + "\n")
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(META, fh)
            proc = subprocess.run(
                [sys.executable, PARSER, "--results", results, "--out", out, "--meta", meta_path],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(os.path.exists(out))
            with open(out, encoding="utf-8") as fh:
                self.assertIn("**PASS**", fh.read())
            bad_rows = make_matrix()
            bad_rows[5]["sampled_rows_tokens"][0][0] += 1
            with open(results, "w", encoding="utf-8") as fh:
                for r in bad_rows:
                    fh.write(json.dumps(r) + "\n")
            proc = subprocess.run(
                [sys.executable, PARSER, "--results", results, "--out", out, "--meta", meta_path],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertIn("token mismatch", proc.stderr)


    def test_incomplete_matrix_and_meta_repeats_rejected(self):
        rows = make_matrix(reps=2)
        rows = [r for r in rows if not (r["config"] == "greedy-r4" and r["repetition"] == 2)]
        _, errors, _ = rep.build_report(rows, meta_for(repeats=2))
        self.assertTrue(any("missing complete ABBA group" in e for e in errors))
        rows2 = make_matrix()
        rows2 = [
            r for r in rows2
            if not (r["config"] == "greedy-r1" and r["repetition"] == 1 and r["order"] in (2, 3))
        ]
        _, errors2, _ = rep.build_report(rows2, META)
        self.assertTrue(any("expected 4 cells" in e for e in errors2))
        _, errors3, _ = rep.build_report(make_matrix(), dict(META, repeats=2))
        self.assertTrue(any("missing complete ABBA group" in e for e in errors3))
        _, errors4, _ = rep.build_report(make_matrix(), dict(META, configs=[]))
        self.assertTrue(any("meta configs" in e for e in errors4))

    def test_missing_matrix_keys_rejected_without_crash(self):
        for key in ("config", "cell", "order", "repetition"):
            rows = make_matrix()
            del rows[0][key]
            report, errors, _ = rep.build_report(rows, META)
            self.assertTrue(errors, f"missing {key} must produce validity errors")
            self.assertIn("omitted", report)

    def test_baseline_equality_is_per_repetition(self):
        rows = make_matrix(reps=2)
        target = next(
            r for r in rows
            if r["config"] == "greedy-r1" and r["repetition"] == 2
            and r["cell"] == "certified" and r["order"] == 2)
        target["greedy_rows_tokens"][0][0] += 1
        _, errors, mismatches = rep.build_report(rows, meta_for(repeats=2))
        self.assertEqual(errors, [])
        self.assertTrue(any(m[1] == 2 and m[3] == "certified" for m in mismatches))
        rows2 = make_matrix(reps=2)
        base2 = next(
            r for r in rows2
            if r["config"] == "greedy-r1" and r["repetition"] == 2
            and r["cell"] == "baseline" and r["order"] == 4)
        base2["sampled_rows_tokens"][0][0] += 3
        _, errors2, mismatches2 = rep.build_report(rows2, meta_for(repeats=2))
        self.assertEqual(errors2, [])
        self.assertTrue(any(m[1] == 2 and m[3] == "baseline" for m in mismatches2))

    def test_expected_ineligible_four_bit_matrix_passes(self):
        rows = make_matrix(configs=["greedy-r2", "temp-r4", "fallback-r1"])
        for r in rows:
            r["embedding_bits"] = 4
            r["head_geometry_supported"] = False
            if r["cell"] != "baseline":
                r["certified_support"] = False
                for key in rep.EXPECT_INELIGIBLE_ZERO_KEYS:
                    r[key] = 0
        _, errors, mismatches = rep.build_report(rows, meta_for(["greedy-r2", "temp-r4", "fallback-r1"]))
        self.assertEqual(errors, [])
        self.assertEqual(mismatches, [])

    def test_embedding_geometry_and_support_inconsistency_rejected(self):
        rows = make_matrix(configs=["greedy-r1"])
        target = next(r for r in rows if r["cell"] == "certified")
        target["certified_support"] = False
        _, errors, _ = rep.build_report(rows, meta_for(["greedy-r1"]))
        self.assertTrue(any("gate-on 8-bit geometry" in e for e in errors))
        rows2 = make_matrix(configs=["greedy-r1"])
        target2 = next(r for r in rows2 if r["cell"] == "certified")
        target2["embedding_bits"] = 4
        _, errors2, _ = rep.build_report(rows2, meta_for(["greedy-r1"]))
        self.assertTrue(any("head_geometry_supported" in e for e in errors2))
        rows3 = make_matrix(configs=["greedy-r1"])
        target3 = next(r for r in rows3 if r["cell"] == "certified")
        target3["certified_support"] = False
        target3["embedding_bits"] = 4
        target3["head_geometry_supported"] = False
        _, errors3, _ = rep.build_report(rows3, meta_for(["greedy-r1"]))
        self.assertTrue(any("expected-ineligible certified cell" in e for e in errors3))

    def test_legacy_single_row_receipt_passes_full_matrix(self):
        rows = make_matrix(configs=["greedy-r1"])
        target = next(r for r in rows if r["cell"] == "certified")
        target["greedy_tokens"] = target["greedy_rows_tokens"][0]
        target["sampled_tokens"] = target["sampled_rows_tokens"][0]
        del target["greedy_rows_tokens"]
        del target["sampled_rows_tokens"]
        _, errors, mismatches = rep.build_report(rows, meta_for(["greedy-r1"]))
        self.assertEqual(errors, [])
        self.assertEqual(mismatches, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
