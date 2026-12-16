"""Offline tests for the paged KV / SSD checkpoint qualification harness."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from pcq import checks, cli, common, identity, plan, receipts, registry, runner  # noqa: E402


def suite_pass_cell(reg_cell):
    env = {"MLX_ENABLE_TF32": "0"}
    if reg_cell.get("gpu", False):
        env["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] = "1"
    env.update(reg_cell.get("env", {}))
    return {
        "id": reg_cell["id"],
        "kind": "suite",
        "requirement": "lane",
        "scenarios": list(reg_cell["scenarios"]),
        "status": "PASS",
        "reason": "all selected tests passed",
        "command": ["swift", "test", "--build-system", "native", "--skip-build", "--no-parallel",
                    "--filter", "|".join(reg_cell["filters"])],
        "env": env,
        "exit_code": 0,
        "duration_ms": 12,
        "tests": {"executed": 3, "passed": 3, "failed": 0, "skipped": 0, "unexpected_failures": 0},
        "log_sha256": "a" * 64,
        "log_tail": "passed",
        "hardware_scope": reg_cell["hardware_scope"],
        "required_pins": list(reg_cell["required_pins"]),
    }


def clean_receipt(reg, reg_cell_id=None, chip="Apple M3 Ultra"):
    reg_cell = next(cell for cell in reg["cells"] if cell["id"] == reg_cell_id) if reg_cell_id else None
    head = "1" * 40
    provenance = {
        "repo": "Layr-Labs/mlx-swift-lm", "base_branch": reg["base_branch"],
        "base_sha": reg["base_sha"], "head_sha": head, "head_branch": "feat/test",
        "git_tree": "2" * 40, "commits_ahead": 1, "base_is_ancestor": True,
        "changed_files": ["fork.yaml"], "diff_sha256": "3" * 64,
        "worktree_clean": True, "dirty_paths": [],
    }
    lane_assigned = reg_cell_id is not None
    pins = {
        "head_sha": head,
        "test_bundle_sha256": "b" * 64 if lane_assigned else None,
        "mlx_metallib_sha256": "c" * 64 if lane_assigned else None,
        "weights_sha256": "d" * 64 if reg_cell and "weights_sha256" in reg_cell["required_pins"] else None,
        "model_revision": "rev-1" if reg_cell and "model_revision" in reg_cell["required_pins"] else None,
    }
    environment = {
        "captured_at": common.utc_now(), "chip": chip, "cpu_cores": 28,
        "memory_bytes": 274877906944, "os": "macOS 27.3", "system": "Darwin",
        "machine": "arm64", "python": "3.11", "load_1": 0.2, "load_5": 0.2,
        "load_15": 0.2, "load_per_core": 0.01, "provider_services": [],
    }
    lane = {
        "assigned": lane_assigned,
        "lane_id": "T3-HW-TEST" if lane_assigned else None,
        "authorization": {"unit": "W2-08", "lane_id": "T3-HW-TEST", "authorized_by": "T3-HW",
                          "expires_at": "2099-01-01T00:00:00Z"} if lane_assigned else None,
        "doctor": {"ok": lane_assigned, "failures": [] if lane_assigned else ["no assigned lane id"]},
    }
    cells = []
    for cell in reg["cells"]:
        if cell["kind"] == "offline":
            cells.append({
                "id": cell["id"], "kind": "offline", "requirement": "offline",
                "scenarios": list(cell["scenarios"]), "status": "PASS",
                "reason": "offline check passed", "details": {},
            })
        elif cell["kind"] == "driver":
            cells.append(receipts.unrun_cell(cell, cell["blocker"]))
        elif cell["id"] == reg_cell_id:
            cells.append(suite_pass_cell(cell))
        else:
            cells.append(receipts.unrun_cell(cell, "lane not run in this test"))
    return receipts.build_receipt(reg, provenance, pins, environment, lane, cells)


class BaseCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = registry.load_registry(BASE)


class RegistryTests(BaseCase):
    def test_registry_valid_and_files_exist(self):
        registry.validate_registry(self.registry)
        self.assertEqual(registry.validate_suite_files(self.registry, REPO), [])
        self.assertGreaterEqual(len(self.registry["cells"]), 25)
        self.assertEqual(self.registry["base_sha"], "70a1522f847e706f9e9bb7052df9cfe4f2cb2d48")
        self.assertFalse(self.registry["runtime_impact"]["runtime_code_changed"])

    def test_required_scenarios_are_covered(self):
        covered = {s for cell in self.registry["cells"] for s in cell["scenarios"]}
        self.assertEqual(covered, set(self.registry["required_scenarios"]))

    def test_switch_audit_matches_checkpoint_sources(self):
        details = checks.check_switch_surface_audit(self.registry, REPO, BASE)
        self.assertEqual(details["switches"], len(self.registry["switches"]))
        self.assertEqual(set(details["discovered"]), {s["key"] for s in self.registry["switches"]})
        for key in ("DARKBLOOM_CBV2_CHECKPOINT_QUANTIZATION", "DARKBLOOM_CBV2_KV_QUANTIZATION",
                    "DARKBLOOM_PREFIX_CHECKPOINT_STRIDE", "DARKBLOOM_PREFIX_CACHE_PARALLEL_STAGE"):
            self.assertIn(key, details["discovered"])

    def test_fork_yaml_covers_harness_paths(self):
        details = checks.check_fork_yaml_coverage(self.registry, REPO, BASE)
        self.assertEqual(details["harness_files"], details["covered"])
        self.assertGreaterEqual(details["harness_files"], 8)
        self.assertTrue(any("paged-checkpoint-qualification/**" in g for g in details["owned_globs"]))

    def test_scenario_coverage_and_lane_env(self):
        details = checks.check_scenario_coverage(self.registry, REPO, BASE)
        self.assertEqual(details["driver_only_scenarios"],
                         ["peak_memory_coresidency", "provider_ssd_durability", "restore_speed_abba"])
        suite_cells = [c for c in self.registry["cells"] if c["kind"] == "suite"]
        self.assertEqual(details["suite_cells_env_checked"], len(suite_cells))
        self.assertGreater(details["pins_checked"], len(suite_cells))

    def test_plan_commands_and_switch_clearing(self):
        payload = plan.build_plan(self.registry, str(REPO))
        self.assertEqual(len(payload["cells"]), len(self.registry["cells"]))
        self.assertIn("--build-tests", payload["build"]["command"])
        self.assertIn("taskpolicy", payload["build"]["command"])
        self.assertEqual(payload["cells"][5]["env"]["MLX_ENABLE_TF32"], "0")
        drivers = [c for c in payload["cells"] if c["kind"] == "driver"]
        self.assertTrue(all(c["status"] == "BLOCKED" and c["blocker"] for c in drivers))
        reg_cell = next(c for c in self.registry["cells"] if c["id"] == "lane.paged_storage")
        polluted = {s["key"]: "junk" for s in self.registry["switches"]}
        polluted["MLX_ENABLE_TF32"] = "1"
        polluted["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] = "0"
        env = plan.cell_environment(self.registry, reg_cell, base_env=polluted)
        self.assertEqual(env["MLX_ENABLE_TF32"], "0")
        self.assertEqual(env["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"], "1")
        for switch in self.registry["switches"]:
            self.assertNotIn(switch["key"], env)
        rollback_cell = next(c for c in self.registry["cells"] if c["id"] == "lane.rollback_policy_explicit_off")
        rollback_env = plan.cell_environment(self.registry, rollback_cell, base_env=polluted)
        for key, value in rollback_cell["env"].items():
            self.assertEqual(rollback_env[key], value)


class ParserTests(unittest.TestCase):
    def test_xctest_counts_and_skips(self):
        parsed = runner.parse_test_output("Executed 8 tests, with 0 failures (0 unexpected) in 0.004 (0.005) seconds\n")
        self.assertEqual((parsed["executed"], parsed["passed"], parsed["failed"], parsed["skipped"]), (8, 8, 0, 0))
        parsed = runner.parse_test_output("Executed 3 tests, with 1 test skipped and 0 failures (0 unexpected) in 2.9 (2.9) seconds\n")
        self.assertEqual((parsed["executed"], parsed["skipped"], parsed["failed"]), (3, 1, 0))
        self.assertEqual(runner.evaluate_test_result(0, "Executed 3 tests, with 1 test skipped and 0 failures (0 unexpected)")["status"], "FAIL")

    def test_swift_testing_pass_fail_and_skip_symbols(self):
        text = "✔ Test run with 4 tests in 1 suite passed after 0.001 seconds.\n"
        parsed = runner.parse_test_output(text)
        self.assertEqual((parsed["executed"], parsed["failed"], parsed["skipped"]), (4, 0, 0))
        failed = "✘ Test run with 4 tests in 1 suite failed after 0.001 seconds with 2 issues.\n"
        result = runner.evaluate_test_result(0, failed)
        self.assertEqual(result["status"], "FAIL")
        self.assertGreaterEqual(result["tests"]["failed"], 1)
        self.assertEqual(result["tests"]["passed"] + result["tests"]["failed"] + result["tests"]["skipped"], 4)
        for symbol in ("✘", "➜", ""):
            skip_text = f"{symbol} Test skip() skipped: \"missing fixture\"\n✔ Test run with 4 tests in 1 suite passed after 0.001 seconds.\n"
            self.assertEqual(runner.evaluate_test_result(0, skip_text)["status"], "FAIL")

    def test_dark_and_garbage_outputs_never_pass(self):
        for text in ("", "garbage\n", "✔ Test run with 0 tests in 0 suites passed after 0.001 seconds.\n",
                     "Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds\n"):
            self.assertEqual(runner.evaluate_test_result(0, text)["status"], "FAIL")
        self.assertEqual(runner.evaluate_test_result(1, "Executed 3 tests, with 0 failures (0 unexpected)")["status"], "FAIL")

    def test_skipped_word_in_ordinary_log_is_not_a_skip(self):
        text = '◇ Test "scaled tensors on explicitly skipped paths are rejected" started.\n' \
               '[cbv2-query-block] window=1024 dVsAbsolute=skipped\n' \
               '✔ Test run with 4 tests in 1 suite passed after 0.001 seconds.\n'
        result = runner.evaluate_test_result(0, text)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["tests"]["skipped"], 0)

    def test_multiple_summaries_choose_largest_xctest_block(self):
        text = ("Executed 1 test, with 0 failures (0 unexpected) in 0.1 (0.1) seconds\n"
                "Executed 5 tests, with 0 failures (0 unexpected) in 0.2 (0.2) seconds\n")
        parsed = runner.parse_test_output(text)
        self.assertEqual(parsed["executed"], 5)


class DoctorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = registry.load_registry(BASE)

    def snapshot(self, chip="Apple M3 Ultra", load=0.1, services=None):
        return {
            "captured_at": common.utc_now(), "chip": chip, "cpu_cores": 28,
            "memory_bytes": 274877906944, "os": "macOS 27.3", "system": "Darwin",
            "machine": "arm64", "python": "3.11", "load_1": load, "load_5": load,
            "load_15": load, "load_per_core": load, "provider_services": services or [],
        }

    def assignment(self, **overrides):
        payload = {"unit": "W2-08", "lane_id": "T3-HW-M5", "authorized_by": "T3-HW",
                   "expires_at": "2099-01-01T00:00:00Z"}
        payload.update(overrides)
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(payload, handle)
        handle.close()
        return Path(handle.name)

    def test_process_scan_identifies_services_only(self):
        table = " 10 omlx-server omlx-server --port 1\n 11 darkbloom darkbloom cluster service\n" \
                " 12 /Applications/Darkbloom.app/Contents/MacOS/darkbloom --serve\n" \
                " 13 git git -C /Users/me/darkbloom/mlx-swift-lm status\n 14 python3 python3 script.py\n"
        found = identity.parse_process_table(table, own_pid=99)
        self.assertEqual({item["pid"] for item in found}, {10, 11, 12})
        names = {item["pid"]: item["name"] for item in found}
        self.assertEqual(names, {10: "omlx-server", 11: "darkbloom", 12: "darkbloom"})

    def test_doctor_requires_lane_clean_host_and_scope(self):
        snap = self.snapshot()
        self.assertFalse(identity.hardware_doctor(snap, self.registry)["ok"])
        assignment = self.assignment()
        item = identity.hardware_doctor(snap, self.registry, lane_id="T3-HW-M5", lane_assignment_path=assignment)
        self.assertTrue(item["ok"], item["failures"])
        busy = self.snapshot(services=[{"pid": 10, "name": "omlx-server"}])
        self.assertFalse(identity.hardware_doctor(busy, self.registry, lane_id="T3-HW-M5", lane_assignment_path=assignment)["ok"])
        loaded = self.snapshot(load=1.5)
        self.assertFalse(identity.hardware_doctor(loaded, self.registry, lane_id="T3-HW-M5", lane_assignment_path=assignment)["ok"])
        scoped = identity.hardware_doctor(snap, self.registry, lane_id="T3-HW-M5", lane_assignment_path=assignment,
                                          require_chip="Apple M5")
        self.assertFalse(scoped["ok"])
        dirty = {"worktree_clean": False, "base_is_ancestor": True, "head_sha": "1" * 40}
        self.assertFalse(identity.hardware_doctor(snap, self.registry, lane_id="T3-HW-M5",
                                                  lane_assignment_path=assignment, provenance=dirty)["ok"])
        mismatched = identity.hardware_doctor(snap, self.registry, lane_id="OTHER", lane_assignment_path=assignment)
        self.assertFalse(mismatched["ok"])
        expired = self.assignment(expires_at="2020-01-01T00:00:00Z")
        self.assertFalse(identity.hardware_doctor(snap, self.registry, lane_id="T3-HW-M5", lane_assignment_path=expired)["ok"])
        wrong_unit = self.assignment(unit="W2-99")
        self.assertFalse(identity.hardware_doctor(snap, self.registry, lane_id="T3-HW-M5", lane_assignment_path=wrong_unit)["ok"])
        wrong_chip = self.assignment(chip_prefix="Apple M5")
        self.assertFalse(identity.hardware_doctor(snap, self.registry, lane_id="T3-HW-M5", lane_assignment_path=wrong_chip)["ok"])
        linux = self.snapshot()
        linux["system"] = "Linux"
        self.assertFalse(identity.hardware_doctor(linux, self.registry, lane_id="T3-HW-M5", lane_assignment_path=assignment)["ok"])


class ReceiptTests(BaseCase):
    def test_template_validates_only_as_template(self):
        template = receipts.template_receipt(self.registry)
        receipts.validate_receipt(template, self.registry, template=True)
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(template, self.registry, template=False)

    def test_offline_receipt_is_partial_and_validates(self):
        receipt = clean_receipt(self.registry)
        receipts.validate_receipt(receipt, self.registry)
        self.assertEqual(receipt["status"], "PARTIAL")
        self.assertEqual(receipt["evidence_class"], "offline")
        self.assertEqual(receipt["measurements"]["scenario_coverage"]["status"], "PASS")
        self.assertEqual(receipt["measurements"]["restore_ttft_ms"]["status"], "BLOCKED")
        self.assertEqual(receipt["summary"]["lane_unrun"],
                         sum(1 for c in self.registry["cells"] if c["kind"] == "suite"))

    def test_lane_policy_pass_accepted_and_mutations_rejected(self):
        receipt = clean_receipt(self.registry, "lane.unit_policy")
        receipts.validate_receipt(receipt, self.registry)
        self.assertEqual(receipt["status"], "PARTIAL")
        self.assertEqual(receipt["evidence_class"], "lab-apple-silicon")
        mutations = []
        m = copy.deepcopy(receipt); m["provenance"]["head_branch"] = "<placeholder>"; mutations.append(m)
        m = copy.deepcopy(receipt); m["cells"].pop(); mutations.append(m)
        m = copy.deepcopy(receipt); m["status"] = "PASS"; mutations.append(m)
        m = copy.deepcopy(receipt)
        cell = next(c for c in m["cells"] if c["id"] == "lane.unit_policy")
        cell["env"]["MLX_ENABLE_TF32"] = "1"; mutations.append(m)
        m = copy.deepcopy(receipt)
        cell = next(c for c in m["cells"] if c["id"] == "lane.unit_policy")
        cell["tests"] = {"executed": 3, "passed": 2, "failed": 0, "skipped": 1, "unexpected_failures": 0}; mutations.append(m)
        m = copy.deepcopy(receipt)
        cell = next(c for c in m["cells"] if c["id"] == "lane.unit_policy")
        cell["command"] = ["echo", "hi"]; mutations.append(m)
        for candidate in mutations:
            with self.assertRaises(common.ValidationError):
                receipts.validate_receipt(candidate, self.registry)

    def test_gpu_cell_requires_gpu_env_and_pins(self):
        reg_cell = next(c for c in self.registry["cells"] if c["id"] == "lane.paged_storage")
        receipt = clean_receipt(self.registry, "lane.paged_storage")
        receipts.validate_receipt(receipt, self.registry)
        bad_env = copy.deepcopy(receipt)
        cell = next(c for c in bad_env["cells"] if c["id"] == "lane.paged_storage")
        cell["env"].pop("DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST")
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(bad_env, self.registry)
        no_pins = copy.deepcopy(receipt)
        no_pins["pins"]["mlx_metallib_sha256"] = None
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(no_pins, self.registry)
        dirty = copy.deepcopy(receipt)
        dirty["provenance"]["worktree_clean"] = False
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(dirty, self.registry)
        busy = copy.deepcopy(receipt)
        busy["environment"]["provider_services"] = [{"pid": 10, "name": "omlx-server"}]
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(busy, self.registry)
        loaded = copy.deepcopy(receipt)
        loaded["environment"]["load_per_core"] = 5.0
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(loaded, self.registry)
        tampered = copy.deepcopy(receipt)
        tampered["measurements"]["ssd_roundtrip_byte_exact"]["status"] = "FAIL"
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(tampered, self.registry)
        self.assertEqual(reg_cell["hardware_scope"], "any-apple-silicon")

    def test_m5_scope_rejects_m3_chip(self):
        variant = copy.deepcopy(self.registry)
        cell = next(c for c in variant["cells"] if c["id"] == "lane.unit_policy")
        cell["hardware_scope"] = "m5"
        receipt = clean_receipt(variant, "lane.unit_policy", chip="Apple M3 Ultra")
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(receipt, variant)
        m5_receipt = clean_receipt(variant, "lane.unit_policy", chip="Apple M5 Ultra")
        receipts.validate_receipt(m5_receipt, variant)
        self.assertEqual(m5_receipt["evidence_class"], "m5")

    def test_driver_cannot_claim_pass(self):
        receipt = clean_receipt(self.registry)
        cell = next(c for c in receipt["cells"] if c["kind"] == "driver")
        cell["status"] = "PASS"
        with self.assertRaises(common.ValidationError):
            receipts.validate_receipt(receipt, self.registry)

    def test_summary_renders_blockers_and_switches(self):
        receipt = clean_receipt(self.registry)
        markdown = receipts.render_summary(receipt, self.registry)
        self.assertIn("**PARTIAL**", markdown)
        self.assertIn("restore_ttft_ms", markdown)
        self.assertIn("DARKBLOOM_CBV2_CHECKPOINT_QUANTIZATION", markdown)
        self.assertIn("BLOCKED", markdown)

    def test_committed_template_matches_code(self):
        template = common.read_json(BASE / "receipt.template.json")
        self.assertEqual(template, receipts.template_receipt(self.registry))
        receipts.validate_receipt(template, self.registry, template=True)


class RunnerTests(BaseCase):
    def fake_executor(self, outputs=None, calls=None, build_ok=True):
        outputs = outputs or {}

        def execute(argv, env, cwd, timeout, log_path):
            if calls is not None:
                calls.append({"argv": list(argv), "env": dict(env), "log_path": str(log_path)})
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if "build" in argv or "taskpolicy" in argv:
                text = "build ok\n" if build_ok else "build failed\n"
                code = 0 if build_ok else 1
            else:
                idx = len(calls) - 1 if calls is not None else 0
                text = outputs.get(idx, "✔ Test run with 3 tests in 1 suite passed after 0.01 seconds.\n")
                code = 0
                if isinstance(text, tuple):
                    text, code = text
            data = text.encode("utf-8")
            log_path.write_bytes(data)
            return {"exit_code": code, "timed_out": False, "duration_ms": 5, "output": text,
                    "log_sha256": common.sha256_bytes(data), "log_tail": text[-200:], "log_path": str(log_path)}
        return execute

    def make_assignment(self):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump({"unit": "W2-08", "lane_id": "T3-HW-TEST", "authorized_by": "T3-HW",
                   "expires_at": "2099-01-01T00:00:00Z"}, handle)
        handle.close()
        return handle.name

    def clean_provenance(self):
        return {
            "repo": "Layr-Labs/mlx-swift-lm", "base_branch": self.registry["base_branch"],
            "base_sha": self.registry["base_sha"], "head_sha": "1" * 40,
            "head_branch": "feat/w2-08-test", "git_tree": "2" * 40,
            "commits_ahead": 1, "base_is_ancestor": True,
            "changed_files": ["fork.yaml"], "diff_sha256": "3" * 64,
            "worktree_clean": True, "dirty_paths": [],
        }

    def clean_host(self):
        return {
            "captured_at": common.utc_now(), "chip": "Apple M3 Ultra", "cpu_cores": 28,
            "memory_bytes": 274877906944, "os": "macOS 27.3", "system": "Darwin",
            "machine": "arm64", "python": "3.11", "load_1": 0.2, "load_5": 0.2,
            "load_15": 0.2, "load_per_core": 0.01, "provider_services": [],
        }

    def test_offline_run_writes_valid_partial_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "receipt.json"
            receipt = cli.run_qualification(
                self.registry, REPO, BASE, out, provenance=self.clean_provenance(), host=self.clean_host(),
                build=False, executor=self.fake_executor())
            receipts.validate_receipt(receipt, self.registry)
            self.assertEqual(receipt["status"], "PARTIAL")
            self.assertEqual(receipt["summary"]["offline_passed"], 5)
            self.assertEqual(receipt["summary"]["offline_failed"], 0)
            self.assertEqual(receipt["summary"]["lane_passed"], 0)
            self.assertTrue(out.is_file())

    def test_lane_run_executes_all_suites_with_clean_environment(self):
        calls = []
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "receipt.json"
            receipt = cli.run_qualification(
                self.registry, REPO, BASE, out, lane_id="T3-HW-TEST",
                lane_assignment=self.make_assignment(), expect_head="1" * 40,
                metallib_sha="c" * 64, test_bundle_sha="b" * 64,
                provenance=self.clean_provenance(), host=self.clean_host(),
                executor=self.fake_executor(calls=calls), log_dir=str(Path(directory) / "logs"))
            receipts.validate_receipt(receipt, self.registry)
            suite_cells = [c for c in self.registry["cells"] if c["kind"] == "suite"]
            self.assertEqual(len(calls), len(suite_cells) + 1)
            self.assertIn("taskpolicy", calls[0]["argv"])
            self.assertEqual(calls[0]["env"]["MLX_ENABLE_TF32"], "0")
            for switch in self.registry["switches"]:
                self.assertNotIn(switch["key"], calls[0]["env"])
            for reg_cell, call in zip(suite_cells, calls[1:]):
                self.assertEqual(call["env"]["MLX_ENABLE_TF32"], "0")
                overrides = reg_cell.get("env", {})
                for switch in self.registry["switches"]:
                    if switch["key"] in overrides:
                        self.assertEqual(call["env"][switch["key"]], overrides[switch["key"]])
                    else:
                        self.assertNotIn(switch["key"], call["env"])
            self.assertEqual(receipt["summary"]["lane_passed"], len(suite_cells))
            self.assertEqual(receipt["status"], "PARTIAL")
            self.assertEqual(receipt["evidence_class"], "lab-apple-silicon")
            self.assertEqual(receipt["measurements"]["ssd_roundtrip_byte_exact"]["status"], "PASS")
            self.assertEqual(receipt["measurements"]["restore_ttft_ms"]["status"], "BLOCKED")

    def test_lane_gate_refusals_leave_lane_cells_unrun(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "receipt.json"
            receipt = cli.run_qualification(
                self.registry, REPO, BASE, out, lane_id="T3-HW-TEST",
                lane_assignment=self.make_assignment(), expect_head="1" * 40,
                provenance=self.clean_provenance(), host=self.clean_host(),
                executor=self.fake_executor(), log_dir=str(Path(directory) / "logs"))
            receipts.validate_receipt(receipt, self.registry)
            self.assertEqual(receipt["summary"]["lane_passed"], 0)
            reasons = {c["id"]: c["reason"] for c in receipt["cells"] if c["kind"] == "suite"}
            self.assertTrue(all("missing required pin" in r for r in reasons.values()))
            calls = []
            busy_host = self.clean_host()
            busy_host["provider_services"] = [{"pid": 10, "name": "omlx-server"}]
            receipt = cli.run_qualification(
                self.registry, REPO, BASE, out, lane_id="T3-HW-TEST",
                lane_assignment=self.make_assignment(), expect_head="1" * 40,
                metallib_sha="c" * 64, test_bundle_sha="b" * 64,
                provenance=self.clean_provenance(), host=busy_host,
                executor=self.fake_executor(calls=calls), log_dir=str(Path(directory) / "logs2"))
            receipts.validate_receipt(receipt, self.registry)
            self.assertEqual(calls, [])
            self.assertEqual(receipt["summary"]["lane_passed"], 0)
            self.assertFalse(receipt["lane"]["assigned"])

    def test_skipped_and_failing_tests_fail_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "receipt.json"
            skipped = "Executed 1 test, with 1 test skipped and 0 failures (0 unexpected) in 0.1 (0.1) seconds\n"
            calls = []
            receipt = cli.run_qualification(
                self.registry, REPO, BASE, out, lane_id="T3-HW-TEST",
                lane_assignment=self.make_assignment(), expect_head="1" * 40,
                metallib_sha="c" * 64, test_bundle_sha="b" * 64,
                provenance=self.clean_provenance(), host=self.clean_host(),
                executor=self.fake_executor(outputs={1: skipped}, calls=calls),
                log_dir=str(Path(directory) / "logs"))
            receipts.validate_receipt(receipt, self.registry)
            self.assertEqual(receipt["status"], "FAIL")
            failed_cell = next(c for c in receipt["cells"] if c["kind"] == "suite" and c["status"] == "FAIL")
            self.assertIn("skipped", failed_cell["reason"])

    def test_build_failure_fails_pending_lane_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "receipt.json"
            calls = []
            receipt = cli.run_qualification(
                self.registry, REPO, BASE, out, lane_id="T3-HW-TEST",
                lane_assignment=self.make_assignment(), expect_head="1" * 40,
                metallib_sha="c" * 64, test_bundle_sha="b" * 64,
                provenance=self.clean_provenance(), host=self.clean_host(),
                executor=self.fake_executor(calls=calls, build_ok=False),
                log_dir=str(Path(directory) / "logs"))
            receipts.validate_receipt(receipt, self.registry)
            self.assertEqual(len(calls), 1)
            self.assertEqual(receipt["status"], "FAIL")
            self.assertEqual(receipt["summary"]["lane_failed"],
                             sum(1 for c in self.registry["cells"] if c["kind"] == "suite"))

    def test_cli_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "receipt.json"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = cli.main(["--repo", str(REPO), "run", "--out", str(out)])
            self.assertEqual(code, 0)
            receipt = common.read_json(out)
            receipts.validate_receipt(receipt, self.registry)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--repo", str(REPO), "validate-receipt", str(out)]), 0)
            template = BASE / "receipt.template.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--repo", str(REPO), "validate-receipt", str(template), "--template"]), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["--repo", str(REPO), "validate-receipt", str(template)]), 2)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--repo", str(REPO), "summarize", str(out)]), 0)
                self.assertEqual(cli.main(["--repo", str(REPO), "plan"]), 0)
            with contextlib.redirect_stdout(io.StringIO()):
                code = cli.main(["--repo", str(REPO), "doctor", "--lane-id", "T3-HW-TEST"])
            self.assertEqual(code, 3)


if __name__ == "__main__":
    unittest.main()
