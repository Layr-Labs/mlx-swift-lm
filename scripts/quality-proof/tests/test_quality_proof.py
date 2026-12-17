"""Offline tests for the inexact-candidate quality-proof harness.

All rounds here are generated deterministic synthetic fixtures. No model
weights, GPU, network, or production service is used.
"""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from proof.common import (  # noqa: E402
    ProofError,
    bits_to_f32,
    canonical_sha256,
    f32_to_bits,
    read_json,
    round_f32,
    write_json,
)
from proof.fixtures import make_synthetic_round  # noqa: E402
from proof.pins import compute_pins, metallib_digest, weights_digest  # noqa: E402
from proof.pipeline import prove_round, verify_receipt  # noqa: E402
from proof.plan import load_plan, validate_plan  # noqa: E402
from proof.registry import REGISTERED_MODEL_TYPES, validate_scope  # noqa: E402

RAW_TOKEN_ID_KEYS = {
    "ids",
    "forced_token",
    "forced_tokens",
    "legacy_argmax",
    "candidate_argmax",
    "logit_argmax",
    "record_argmax",
    "arg_max_ids",
    "top_two_ids",
}


def _all_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _all_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_keys(item)


def _doc(raw, name="doc-0"):
    for document in raw["documents"]:
        if document["name"] == name:
            return document
    raise AssertionError(name)


class QualityProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="quality-proof-tests-"))
        cls.base_round = cls.tmp_root / "base"
        cls.reject_round = cls.tmp_root / "reject"
        make_synthetic_round(cls.base_round, variant="pass")
        make_synthetic_round(cls.reject_round, variant="reject")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def copy_round(self, source=None):
        source = Path(source or self.base_round)
        target = Path(tempfile.mkdtemp(dir=str(self.tmp_root))) / "round"
        shutil.copytree(source, target)
        return target

    def edit_json(self, path, mutate, indent=None):
        raw = read_json(path)
        mutate(raw)
        write_json(path, raw, indent=indent)

    def edit_arm(self, round_dir, arm, mutate):
        self.edit_json(round_dir / f"{arm}.json", mutate)

    def edit_plan(self, round_dir, mutate):
        self.edit_json(round_dir / "plan.json", mutate, indent=2)

    def prove(self, round_dir):
        return prove_round(round_dir / "plan.json", round_dir)

    def assert_no_raw_token_ids(self, value):
        leaked = sorted(set(_all_keys(value)) & RAW_TOKEN_ID_KEYS)
        self.assertEqual(leaked, [])

    # ---- pass / reject / receipt integrity ----

    def test_synthetic_pass_round_all_gates_and_receipt_verifies(self):
        receipt = self.prove(self.base_round)
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_PASS")
        self.assertTrue(all(gate["passed"] for gate in receipt["gates"]))
        self.assertEqual(len(receipt["gates"]), 14)
        self.assertFalse(receipt["quality_proven"])
        self.assertFalse(receipt["on_ready"])
        self.assertFalse(receipt["qualifies_real_weights"])
        self.assertTrue(receipt["synthetic_harness_only"])
        self.assertEqual(receipt["evidence_kind"], "synthetic")
        self.assertEqual(receipt["corpus"]["scored_tokens"], 32769)
        self.assertEqual(set(receipt["corpus"]["bucket_tokens"]), {"early", "mid", "late"})
        self.assertTrue(verify_receipt(receipt, self.base_round / "plan.json", self.base_round))
        self.assert_no_raw_token_ids(receipt)

    def test_synthetic_reject_round_reports_failed_gates(self):
        receipt = self.prove(self.reject_round)
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_REJECT")
        failed = {gate["name"] for gate in receipt["gates"] if not gate["passed"]}
        self.assertIn("mean_nll_delta", failed)
        self.assertIn("max_logit_error", failed)
        self.assertFalse(receipt["quality_proven"])
        self.assertTrue(verify_receipt(receipt, self.reject_round / "plan.json", self.reject_round))
        self.assert_no_raw_token_ids(receipt)

    def test_receipt_tamper_is_detected(self):
        receipt = self.prove(self.base_round)
        tampered = copy.deepcopy(receipt)
        tampered["metrics"]["arms"]["candidate"]["mean_nll"] += 1.0
        with self.assertRaisesRegex(ProofError, "receipt_sha256"):
            verify_receipt(tampered, self.base_round / "plan.json", self.base_round)
        body = dict(tampered)
        body.pop("receipt_sha256")
        tampered["receipt_sha256"] = canonical_sha256(body)
        with self.assertRaisesRegex(ProofError, "fresh proof"):
            verify_receipt(tampered, self.base_round / "plan.json", self.base_round)

    def test_receipt_without_plan_and_round_is_refused(self):
        receipt = self.prove(self.base_round)
        with self.assertRaisesRegex(ProofError, "requires both --plan and --round"):
            verify_receipt(receipt, None, None)
        receipt_path = self.tmp_root / "receipt-for-cli.json"
        write_json(receipt_path, receipt)
        cli = subprocess.run([
            sys.executable, str(ROOT / "quality_proof.py"), "verify-receipt",
            "--receipt", str(receipt_path),
        ], capture_output=True, text=True)
        self.assertNotEqual(cli.returncode, 0)
        self.assertIn("required", cli.stderr)
        self.assertNotIn("OK", cli.stdout)

    def test_fake_minimal_real_receipt_forged_synthetic_and_extra_field_refused(self):
        plan_path = self.base_round / "plan.json"
        fake = {
            "schema": "inexact-quality-proof-receipt-v1",
            "synthetic": False,
            "evidence_kind": "real_model",
            "synthetic_harness_only": False,
            "verdict": "QUALITY_NEUTRAL",
            "quality_proven": True,
            "qualifies_real_weights": False,
            "on_ready": False,
            "gates": [{"name": "control_exact", "passed": True}],
        }
        fake["receipt_sha256"] = canonical_sha256(fake)
        with self.assertRaisesRegex(ProofError, "receipt keys must be exactly"):
            verify_receipt(fake, plan_path, self.base_round)
        fake_path = self.tmp_root / "fake-real-receipt.json"
        write_json(fake_path, fake)
        cli = subprocess.run([
            sys.executable, str(ROOT / "quality_proof.py"), "verify-receipt",
            "--receipt", str(fake_path), "--plan", str(plan_path),
            "--round", str(self.base_round),
        ], capture_output=True, text=True)
        self.assertEqual(cli.returncode, 2)
        self.assertIn("REFUSE:", cli.stderr)
        self.assertNotIn("OK", cli.stdout)

        passed = self.prove(self.base_round)
        one_gate = copy.deepcopy(passed)
        one_gate["gates"] = [gate for gate in one_gate["gates"] if gate["name"] == "control_exact"]
        body = dict(one_gate)
        body.pop("receipt_sha256")
        one_gate["receipt_sha256"] = canonical_sha256(body)
        with self.assertRaisesRegex(ProofError, "wrong length"):
            verify_receipt(one_gate, plan_path, self.base_round)

        forged = copy.deepcopy(passed)
        forged.update({
            "synthetic": False,
            "evidence_kind": "real_model",
            "synthetic_harness_only": False,
            "verdict": "QUALITY_NEUTRAL",
            "quality_proven": True,
        })
        body = dict(forged)
        body.pop("receipt_sha256")
        forged["receipt_sha256"] = canonical_sha256(body)
        with self.assertRaisesRegex(ProofError, "fresh proof"):
            verify_receipt(forged, plan_path, self.base_round)

        extra = copy.deepcopy(passed)
        extra["unexpected"] = "field"
        body = dict(extra)
        body.pop("receipt_sha256")
        extra["receipt_sha256"] = canonical_sha256(body)
        with self.assertRaisesRegex(ProofError, "receipt keys must be exactly"):
            verify_receipt(extra, plan_path, self.base_round)

    def test_large_thresholds_are_echoed_for_reviewer_policy_check(self):
        round_dir = self.copy_round()
        self.edit_plan(round_dir, lambda plan: plan["thresholds"].__setitem__("max_abs_logit_error", 1e9))
        receipt = self.prove(round_dir)
        self.assertEqual(receipt["thresholds"]["max_abs_logit_error"], 1e9)
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_PASS")

    def test_plan_and_arm_extra_and_missing_keys_refused(self):
        plan = read_json(self.base_round / "plan.json")
        plan_mutations = [
            ("top-extra", lambda raw: raw.__setitem__("extra", 1)),
            ("top-missing", lambda raw: raw.pop("plan_id")),
            ("candidate-extra", lambda raw: raw["candidate"].__setitem__("extra", 1)),
            ("candidate-missing", lambda raw: raw["candidate"].pop("name")),
            ("machine-extra", lambda raw: raw["machine"].__setitem__("extra", 1)),
            ("machine-missing", lambda raw: raw["machine"].pop("gpu_lock_owner")),
        ]
        for label, mutate in plan_mutations:
            bad = copy.deepcopy(plan)
            mutate(bad)
            with self.subTest(label=label), self.assertRaisesRegex(ProofError, "keys must be exactly"):
                validate_plan(bad)
        arm_mutations = [
            ("arm-top-extra", lambda arm: arm.__setitem__("extra", 1)),
            ("arm-top-missing", lambda arm: arm.pop("host")),
            ("arm-host-extra", lambda arm: arm["host"].__setitem__("extra", 1)),
            ("arm-host-missing", lambda arm: arm["host"].pop("os")),
        ]
        for label, mutate in arm_mutations:
            round_dir = self.copy_round()
            self.edit_arm(round_dir, "candidate", mutate)
            with self.subTest(label=label), self.assertRaisesRegex(ProofError, "keys must be exactly"):
                self.prove(round_dir)

    # ---- corpus and plan gates ----

    def test_short_corpus_refused(self):
        round_dir = self.copy_round()

        def mutate(tokens):
            doc = _doc(tokens, "doc-2")
            doc["ids"] = doc["ids"][:-10]

        self.edit_json(round_dir / "tokens.json", mutate)
        with self.assertRaisesRegex(ProofError, "scored tokens"):
            self.prove(round_dir)

    def test_missing_late_context_bucket_refused(self):
        round_dir = self.copy_round()

        def mutate(tokens):
            docs = []
            for index in range(5):
                docs.append({
                    "name": f"short-{index}",
                    "kind": "prose",
                    "prefix_tokens": 16,
                    "ids": [1 + ((i * 7 + index) % 7) for i in range(7000)],
                })
            tokens["documents"] = docs

        self.edit_json(round_dir / "tokens.json", mutate)
        with self.assertRaisesRegex(ProofError, "bucket late"):
            self.prove(round_dir)

    def test_corpus_min_documents_refused(self):
        round_dir = self.copy_round()
        self.edit_json(round_dir / "tokens.json", lambda tokens: tokens["documents"].__delitem__(slice(2, None)))
        with self.assertRaisesRegex(ProofError, "fewer documents"):
            self.prove(round_dir)

    def test_plan_floors_cannot_be_lowered_or_unknown_flag(self):
        plan = read_json(self.base_round / "plan.json")
        lowered = copy.deepcopy(plan)
        lowered["corpus"]["min_scored_tokens"] = 1024
        with self.assertRaisesRegex(ProofError, "min_scored_tokens"):
            validate_plan(lowered)
        unknown = copy.deepcopy(plan)
        unknown["candidate"]["flags"].append("DARKBLOOM_QWEN4_UNREGISTERED")
        with self.assertRaisesRegex(ProofError, "unknown inexact candidate flag"):
            validate_plan(unknown)

    def test_scope_gates_model_type_and_chip(self):
        plan = read_json(self.base_round / "plan.json")
        wrong_model = copy.deepcopy(plan)
        wrong_model["candidate"]["model_type"] = "qwen4_exp"
        wrong_model["pins"]["model_type"] = "qwen4_exp"
        with self.assertRaisesRegex(ProofError, "scoped to models"):
            validate_plan(wrong_model)
        wrong_chip = copy.deepcopy(plan)
        wrong_chip["machine"]["chip"] = "Apple M3 Ultra"
        with self.assertRaisesRegex(ProofError, "scoped to chips"):
            validate_plan(wrong_chip)

    def test_real_model_plan_requires_t3_hw_lane(self):
        plan = read_json(self.base_round / "plan.json")
        plan["evidence_kind"] = "real_model"
        with self.assertRaisesRegex(ProofError, "T3-HW"):
            validate_plan(plan)
        plan["machine"]["lane"] = "T3-HW IMP-568"
        normalized = validate_plan(plan)
        self.assertFalse(normalized["synthetic"])
        self.assertEqual(normalized["machine"]["lane"], "T3-HW IMP-568")

    def test_plan_logit_sample_bucket_coverage_refused(self):
        round_dir = self.copy_round()

        def mutate(plan):
            plan["logit_samples"] = [
                {"doc": "doc-0", "index": 500},
                {"doc": "doc-0", "index": 600},
                {"doc": "doc-0", "index": 700},
            ]

        self.edit_plan(round_dir, mutate)
        with self.assertRaisesRegex(ProofError, "cover mid 0 times"):
            self.prove(round_dir)

    def test_arm_missing_or_extra_logit_sample_refused(self):
        round_dir = self.copy_round()

        def mutate(arm):
            _doc(arm, "doc-2")["logit_samples"] = []

        self.edit_arm(round_dir, "candidate", mutate)
        with self.assertRaisesRegex(ProofError, "do not match plan.logit_samples"):
            self.prove(round_dir)

    def test_synthetic_flag_mismatch_refused(self):
        round_dir = self.copy_round()

        def mutate(arm):
            arm["synthetic"] = False

        self.edit_arm(round_dir, "legacy", mutate)
        with self.assertRaisesRegex(ProofError, "synthetic must match plan.evidence_kind"):
            self.prove(round_dir)

    # ---- rollback / flags / counters / pins ----

    def test_legacy_flag_not_rolled_off_refused(self):
        round_dir = self.copy_round()

        def mutate(arm):
            arm["flags"]["DARKBLOOM_QWEN4_QSA_NAX"] = "1"

        self.edit_arm(round_dir, "legacy", mutate)
        with self.assertRaisesRegex(ProofError, "exact parent rollback"):
            self.prove(round_dir)

    def test_candidate_flag_off_refused(self):
        round_dir = self.copy_round()

        def mutate(arm):
            arm["flags"]["DARKBLOOM_QWEN4_GDN_PIPELINED"] = "0"

        self.edit_arm(round_dir, "candidate", mutate)
        with self.assertRaisesRegex(ProofError, "must enable"):
            self.prove(round_dir)

    def test_candidate_unrelated_inexact_flag_on_refused(self):
        round_dir = self.copy_round()

        def mutate(plan):
            plan["candidate"]["flags"] = ["DARKBLOOM_QWEN4_QSA_NAX"]

        self.edit_plan(round_dir, mutate)
        with self.assertRaisesRegex(ProofError, "unrelated inexact flag"):
            self.prove(round_dir)

    def test_weight_pin_mismatch_refused(self):
        round_dir = self.copy_round()

        def mutate(arm):
            arm["pins"]["weights_sha256"] = "a" * 64

        self.edit_arm(round_dir, "candidate", mutate)
        with self.assertRaisesRegex(ProofError, "pins do not match"):
            self.prove(round_dir)

    def test_logit_sample_file_tamper_refused(self):
        round_dir = self.copy_round()
        target = round_dir / "logits/candidate/doc-0-1000.f32"
        data = bytearray(target.read_bytes())
        data[0] ^= 0x01
        target.write_bytes(bytes(data))
        with self.assertRaisesRegex(ProofError, "SHA-256 mismatch"):
            self.prove(round_dir)

    def test_candidate_counter_not_executed_rejected(self):
        round_dir = self.copy_round()

        def mutate(arm):
            arm["route_counters"]["qsa_nax"] = 0

        self.edit_arm(round_dir, "candidate", mutate)
        receipt = self.prove(round_dir)
        gates = {gate["name"]: gate for gate in receipt["gates"]}
        self.assertFalse(gates["route_counters_executed"]["passed"])
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_REJECT")
        self.assertTrue(verify_receipt(receipt, round_dir / "plan.json", round_dir))

    def test_legacy_counter_nonzero_rejected(self):
        round_dir = self.copy_round()

        def mutate(arm):
            arm["route_counters"]["gdn_pipelined"] = 2

        self.edit_arm(round_dir, "legacy", mutate)
        receipt = self.prove(round_dir)
        gates = {gate["name"]: gate for gate in receipt["gates"]}
        self.assertFalse(gates["route_counters_executed"]["passed"])
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_REJECT")

    # ---- metrics gates and invalid evidence ----

    def test_control_drift_inconclusive(self):
        round_dir = self.copy_round()

        def mutate(arm):
            cols = _doc(arm)["columns"]
            cols["nll_bits"][0] ^= 1

        self.edit_arm(round_dir, "control", mutate)
        receipt = self.prove(round_dir)
        gates = {gate["name"]: gate for gate in receipt["gates"]}
        self.assertFalse(gates["control_exact"]["passed"])
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_INCONCLUSIVE")
        self.assertTrue(verify_receipt(receipt, round_dir / "plan.json", round_dir))

    def test_nonfinite_record_rejected(self):
        round_dir = self.copy_round()

        def mutate(arm):
            _doc(arm)["columns"]["nan_counts"][0] = 1

        self.edit_arm(round_dir, "candidate", mutate)
        receipt = self.prove(round_dir)
        gates = {gate["name"]: gate for gate in receipt["gates"]}
        self.assertFalse(gates["nonfinite_free"]["passed"])
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_REJECT")

    def test_logit_sample_nll_inconsistency_rejected(self):
        round_dir = self.copy_round()

        def mutate(arm):
            doc = _doc(arm)
            offset = 1000 - doc["columns"]["first_index"]
            doc["columns"]["nll_bits"][offset] = f32_to_bits(5.0)

        self.edit_arm(round_dir, "candidate", mutate)
        receipt = self.prove(round_dir)
        gates = {gate["name"]: gate for gate in receipt["gates"]}
        self.assertFalse(gates["logit_recompute_consistent"]["passed"])
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_REJECT")
        self.assertTrue(verify_receipt(receipt, round_dir / "plan.json", round_dir))

    def _flip_argmax(self, arm):
        doc = _doc(arm)
        offset = 500 - doc["columns"]["first_index"]
        cols = doc["columns"]
        first, second = cols["top_two_ids"][offset]
        value_bits = cols["top_two_value_bits"][offset]
        cols["arg_max_ids"][offset] = second
        cols["top_two_ids"][offset] = [second, first]
        cols["arg_max_value_bits"][offset] = value_bits[1]
        cols["top_two_value_bits"][offset] = [value_bits[1], value_bits[0]]
        cols["top_two_margin_bits"][offset] = f32_to_bits(
            round_f32(bits_to_f32(value_bits[1]) - bits_to_f32(value_bits[0])))

    def test_near_tie_argmax_mismatch_allowed_within_rate(self):
        round_dir = self.copy_round()

        def mutate(plan):
            plan["thresholds"]["near_tie_margin"] = 10.0
            plan["thresholds"]["max_argmax_mismatch_rate"] = 0.001

        self.edit_plan(round_dir, mutate)
        self.edit_arm(round_dir, "candidate", self._flip_argmax)
        receipt = self.prove(round_dir)
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_PASS")
        delta = receipt["metrics"]["candidate_vs_legacy"]["nll"]
        self.assertEqual(delta["argmax_mismatch_count"], 1)
        self.assertEqual(delta["near_tie_argmax_mismatches"], 1)
        self.assertEqual(delta["non_near_tie_argmax_mismatches"], 0)
        self.assertEqual(delta["first_greedy_divergence"]["doc"], "doc-0")
        self.assertEqual(delta["first_greedy_divergence"]["index"], 500)
        self.assertAlmostEqual(delta["top1_agreement_rate"], 32768 / 32769, places=12)
        divergence = delta["first_greedy_divergence"]
        self.assertEqual(set(divergence), {
            "doc", "index", "context_length", "scored_position", "bucket",
            "legacy_top_two_margin", "near_tie", "detail_sha256",
        })
        self.assertEqual(len(divergence["detail_sha256"]), 64)
        self.assert_no_raw_token_ids(receipt)
        self.assertEqual(delta["mismatch_examples"], [divergence])

    def test_non_near_tie_argmax_mismatch_rejected(self):
        round_dir = self.copy_round()

        def mutate(plan):
            plan["thresholds"]["near_tie_margin"] = 0.0

        self.edit_plan(round_dir, mutate)
        self.edit_arm(round_dir, "candidate", self._flip_argmax)
        receipt = self.prove(round_dir)
        gates = {gate["name"]: gate for gate in receipt["gates"]}
        self.assertFalse(gates["non_near_tie_argmax_mismatches"]["passed"])
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_REJECT")

    def test_logit_error_threshold_breach_rejected(self):
        round_dir = self.copy_round()

        def mutate(plan):
            plan["thresholds"]["max_abs_logit_error"] = 0.0001

        self.edit_plan(round_dir, mutate)
        receipt = self.prove(round_dir)
        failed = [gate["name"] for gate in receipt["gates"] if not gate["passed"]]
        self.assertEqual(failed, ["max_logit_error"])
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_REJECT")

    def test_zero_nll_delta_threshold_breach_rejected(self):
        round_dir = self.copy_round()

        def mutate(plan):
            plan["thresholds"]["max_abs_mean_nll_delta"] = 0.0

        self.edit_plan(round_dir, mutate)
        receipt = self.prove(round_dir)
        failed = [gate["name"] for gate in receipt["gates"] if not gate["passed"]]
        self.assertEqual(failed, ["mean_nll_delta"])
        self.assertEqual(receipt["verdict"], "SYNTHETIC_HARNESS_REJECT")

    def test_real_model_plan_accepts_a3b_text_effective_type(self):
        plan = read_json(self.base_round / "plan.json")
        plan["evidence_kind"] = "real_model"
        plan["machine"] = {
            "chip": "Apple M5 Ultra",
            "lane": "T3-HW IMP-568",
            "gpu_lock_owner": "tester",
        }
        plan["candidate"]["model_type"] = "qwen4_moe_text"
        plan["pins"]["model_type"] = "qwen4_moe_text"
        normalized = validate_plan(plan)
        self.assertEqual(normalized["candidate"]["model_type"], "qwen4_moe_text")
        self.assertEqual(normalized["pins"]["model_type"], "qwen4_moe_text")

    def _pins_fixture(self, config):
        root = Path(tempfile.mkdtemp(dir=str(self.tmp_root)))
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (model / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "a.safetensors"}}), encoding="utf-8")
        (model / "a.safetensors").write_bytes(b"weights")
        (model / "tokenizer.json").write_bytes(b"{}")
        tokens = root / "tokens.json"
        tokens.write_text("[]", encoding="utf-8")
        test_binary = root / "qwen4-tests"
        test_binary.write_bytes(b"binary")
        metallib = root / "default.metallib"
        metallib.write_bytes(b"metallib")
        return root, model, tokens, test_binary, metallib

    def test_compute_pins_uses_effective_text_model_type_and_registry(self):
        accepted = [
            ({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}, "qwen4_moe_text"),
            ({"model_type": "qwen4_moe_text"}, "qwen4_moe_text"),
            ({"model_type": "qwen4_moe"}, "qwen4_moe"),
        ]
        for config, expected in accepted:
            root, model, tokens, test_binary, metallib = self._pins_fixture(config)
            with mock.patch("proof.pins.git_head_and_dirty", return_value=("a" * 40, False)):
                pins, extras = compute_pins(
                    root, model, tokens, test_binary, [metallib], "b" * 40, "rev-1")
            self.assertEqual(pins["model_type"], expected)
            self.assertEqual(pins["mlx_swift_commit"], "b" * 40)
            self.assertFalse(pins["sdk_dirty"])
            self.assertEqual(extras["weights_shards"], 1)
        refused = [
            {"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text"}},
            {"model_type": "qwen4_exp", "text_config": {}},
            {"model_type": "qwen4_exp"},
        ]
        for config in refused:
            root, model, tokens, test_binary, metallib = self._pins_fixture(config)
            with mock.patch("proof.pins.git_head_and_dirty", return_value=("a" * 40, False)):
                with self.assertRaisesRegex(ProofError, "registered inexact models"):
                    compute_pins(root, model, tokens, test_binary, [metallib], "b" * 40, "rev-1")

    def test_probe_fixture_registry_target_alignment_static(self):
        self.assertEqual(REGISTERED_MODEL_TYPES, ("qwen4_moe", "qwen4_moe_text"))
        with self.assertRaisesRegex(ProofError, "scoped to models"):
            validate_scope("qwen4_exp_text", "Apple M5 Ultra", ["DARKBLOOM_QWEN4_QSA_NAX"])
        repo = ROOT.parents[1]
        probe = (repo / "Tests/MLXLMTests/Qwen4InexactQualityProofProbeTests.swift").read_text(encoding="utf-8")
        fixture = (repo / "Tests/MLXLMTests/Qwen4RealStateFixture.swift").read_text(encoding="utf-8")
        for needle in (
            "artifactKind: .moeA3B",
            "fixture.effectiveModelType",
            "Qwen4ExpInexactOptIn.qualified",
        ):
            self.assertIn(needle, probe)
        for needle in (
            "case moeA3B",
            "qwen4_moe",
            "qwen4_moe_text",
            "Qwen4ExpInexactOptIn.qualified(modelType: text.modelType)",
            "Qwen4ExpPLEResidency.resolvedMode(forModelType: configuration.modelType) == .memory",
        ):
            self.assertIn(needle, fixture)

    # ---- CLI and pin helpers ----

    def test_cli_prove_verify_and_exit_codes(self):
        out = self.tmp_root / "cli-receipt.json"
        command = [sys.executable, str(ROOT / "quality_proof.py"), "prove",
                   "--plan", str(self.base_round / "plan.json"),
                   "--round", str(self.base_round), "--out", str(out)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SYNTHETIC_HARNESS_PASS", result.stdout)
        receipt = read_json(out)
        self.assertEqual(receipt, self.prove(self.base_round))
        verify = subprocess.run([
            sys.executable, str(ROOT / "quality_proof.py"), "verify-receipt",
            "--receipt", str(out), "--plan", str(self.base_round / "plan.json"),
            "--round", str(self.base_round),
        ], capture_output=True, text=True)
        self.assertEqual(verify.returncode, 0, verify.stderr)
        reject_out = self.tmp_root / "cli-reject.json"
        rejected = subprocess.run([
            sys.executable, str(ROOT / "quality_proof.py"), "prove",
            "--plan", str(self.reject_round / "plan.json"),
            "--round", str(self.reject_round), "--out", str(reject_out),
        ], capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 3, rejected.stderr)

    def test_cli_validate_plan_refuses_bad_plan(self):
        result = subprocess.run([
            sys.executable, str(ROOT / "quality_proof.py"), "validate-plan",
            "--plan", str(self.base_round / "plan.json"),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK plan=", result.stdout)

    def test_weights_and_metallib_digests_are_deterministic(self):
        model = Path(tempfile.mkdtemp(dir=str(self.tmp_root)))
        (model / "b.safetensors").write_bytes(b"second")
        (model / "a.safetensors").write_bytes(b"first")
        first = weights_digest(model)
        self.assertEqual(first["shard_count"], 2)
        self.assertEqual(first["total_bytes"], 11)
        self.assertEqual(weights_digest(model)["digest"], first["digest"])
        (model / "a.safetensors").write_bytes(b"changed")
        self.assertNotEqual(weights_digest(model)["digest"], first["digest"])
        metal = Path(tempfile.mkdtemp(dir=str(self.tmp_root)))
        (metal / "b.metallib").write_bytes(b"b")
        (metal / "a.metallib").write_bytes(b"a")
        one = metallib_digest([metal / "b.metallib", metal / "a.metallib"])
        two = metallib_digest([metal / "a.metallib", metal / "b.metallib"])
        self.assertEqual(one["digest"], two["digest"])
        self.assertEqual([item["name"] for item in one["files"]], ["a.metallib", "b.metallib"])


if __name__ == "__main__":
    unittest.main()
