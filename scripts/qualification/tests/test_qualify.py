import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qualify.common import (  # noqa: E402
    GuardError,
    IdentityError,
    QualifyError,
    canonical_sha256,
    sha256_file,
    token_list_sha256,
    write_json,
)
from qualify import cli  # noqa: E402
from qualify.identity import (  # noqa: E402
    identity_digest,
    metallib_digest,
    model_artifact_digest,
    recheck_identity,
    verify_identity,
)
from qualify.matrix import build_matrix, load_registry, render_matrix_markdown, write_matrix  # noqa: E402
from qualify.plan import abba_schedule, load_plan, validate_plan  # noqa: E402
from qualify.receipts import validate_campaign_receipt  # noqa: E402
from qualify.runner import run_plan  # noqa: E402
from qualify.stats import ratio_stats, summarize_run, t_critical, t_two_sided_p  # noqa: E402

FAKE_BENCH = r'''#!/usr/bin/env python3
import json, os, sys
cfg = json.load(open(__file__ + ".cfg"))
argv = sys.argv[1:]
if "--print-revision" in argv:
    print(cfg["revision"])
    sys.exit(0)
def val(flag):
    return argv[argv.index(flag) + 1] if flag in argv else None
arm = os.environ.get("DARKBLOOM_FAKE_ARM", "A")
with open(cfg["calls_log"], "a") as handle:
    handle.write(arm + "\n")
if os.environ.get("DARKBLOOM_FAKE_FAIL") == arm:
    sys.exit(9)
controls = cfg.get("arms", {}).get(arm, {})
tps = float(controls.get("tps", 10.0))
tokens = list(range(10, 10 + 1024))
if controls.get("tokens_shift"):
    tokens = [value + 1 for value in tokens]
submitted = 1700000000.0
ttft = float(controls.get("ttft", 0.05))
last = submitted + ttft + (1023.0 / tps)
mtp = int(val("--mtp-depth") or 0)
parity = val("--output-parity")
profile = val("--profile")
feature = "on" if os.environ.get("DARKBLOOM_FAKE_FEATURE") == "1" else "off"
route = {
    "engine": "v2-contiguous",
    "target": "pinned-default",
    "prefill": "chunk=%s,solo-stripe=off" % (val("--prefill-chunk") or 512),
    "decode": "inline-mtp" if mtp > 0 else "pinned-default",
    "mtp": "disabled",
    "modelOptimizations": "feature=" + feature,
}
receipt = {
    "schemaVersion": 2,
    "modelPath": val("--model"),
    "modelRevision": val("--model-revision"),
    "sourceRevision": cfg["revision"],
    "mlxSwiftRevision": val("--mlx-swift-revision"),
    "profile": profile,
    "promptSHA256": cfg["prompt_sha256"],
    "promptTokenIDs": list(range(100, 100 + 120)),
    "generatedTokenIDs": tokens,
    "requestedGeneratedTokens": 1024,
    "generatedText": "synthetic harness test",
    "phaseMetrics": {
        "promptTokens": 120,
        "submittedAt": submitted,
        "firstTokenAt": submitted + ttft,
        "lastTokenAt": last,
        "generatedTokens": 1024,
    },
    "prefillChunk": int(val("--prefill-chunk") or 512),
    "mtpDepth": mtp,
    "routeSummary": route,
    "gpuLockOwner": val("--gpu-lock-owner"),
    "peakMemoryBytes": int(controls.get("peak", 1000000)),
}
solo = val("--solo-stripe")
if solo is not None:
    receipt["soloStripe"] = int(solo)
if mtp > 0:
    verify = {"fast": "rectangular", "byte-exact": "rectangular_exact"}[parity]
    route["mtp"] = "inline-fixed-k%d,verify=%s,rounds=64,proposed=256,accepted=128,emitted=1024" % (mtp, verify)
    route["outputParity"] = parity
    route["verificationRoute"] = {"fast": "rectangular-target-authoritative", "byte-exact": "rectangular-timewise-byte-exact"}[parity]
    receipt["outputParity"] = parity
    receipt["verificationRoute"] = route["verificationRoute"]
json.dump(receipt, open(val("--receipt"), "w"))
print("synthetic bench ok")
'''

FAKE_COMMAND = r'''#!/usr/bin/env python3
import hashlib, json, os, sys
cfg = json.load(open(__file__ + ".cfg"))
context_path, out_path = sys.argv[1], sys.argv[2]
context_bytes = open(context_path, "rb").read()
context = json.loads(context_bytes)
arm = os.environ.get("DARKBLOOM_FAKE_ARM", "A")
controls = cfg.get("arms", {}).get(arm, {})
kind = context["kind"]
def digest(label):
    return hashlib.sha256(label.encode()).hexdigest()
if kind in ("throughput", "parity"):
    metrics = {
        "decode_tps": float(controls.get("decode_tps", 10.0)),
        "prefill_tps": float(controls.get("prefill_tps", 1000.0)),
        "ttft_ms": float(controls.get("ttft_ms", 50.0)),
        "peak_memory_bytes": int(controls.get("peak", 1000000)),
        "prompt_tokens": 120,
        "generated_tokens": 64,
        "token_sha256": digest(controls.get("token", "same")),
        "prompt_token_sha256": digest("prompt"),
    }
elif kind == "cache-hit":
    cold = controls.get("cold_ttft_ms", 200.0)
    hit = controls.get("hit_ttft_ms", 40.0)
    metrics = {
        "cold_ttft_ms": float(cold),
        "hit_ttft_ms": float(hit),
        "hit_tokens": int(controls.get("hit_tokens", 900)),
        "prefix_tokens": int(controls.get("prefix_tokens", 1000)),
        "token_sha256_cold": digest(controls.get("token", "same")),
        "token_sha256_hit": digest(controls.get("hit_token", controls.get("token", "same"))),
        "prompt_token_sha256": digest("prompt"),
        "peak_memory_bytes": int(controls.get("peak", 1000000)),
        "hit_observed": bool(controls.get("hit_observed", True)),
        "first_divergence": controls.get("first_divergence"),
    }
elif kind == "contention":
    prompts = list(controls.get("arrivals", [320, 2048, 32768]))
    gap = float(controls.get("worst_token_gap_ms", 80.0))
    solo_tps = float(controls.get("solo_decode_tps", 70.0))
    arrivals = []
    for prompt in prompts:
        arrivals.append({
            "prompt_tokens": prompt,
            "new_ttft_ms": float(controls.get("new_ttft_ms", 120.0)),
            "overlap_decode_tps": float(controls.get("overlap_decode_tps", 60.0)),
            "worst_token_gap_ms": gap,
            "e2e_tps": float(controls.get("e2e_tps", 55.0)),
            "aggregate_output_tps": float(controls.get("aggregate_output_tps", 100.0)),
            "token_sha256": digest(controls.get("token", "same") + str(prompt)),
        })
    metrics = {
        "incumbents": int(controls.get("incumbents", 1)),
        "solo_decode_tps": solo_tps,
        "solo_ttft_ms": float(controls.get("solo_ttft_ms", 50.0)),
        "peak_memory_bytes": int(controls.get("peak", 1000000)),
        "arrivals": arrivals,
    }
else:
    raise SystemExit(3)
output = {
    "schema_version": 1,
    "cell": context["cell"],
    "arm": context["arm"],
    "kind": kind,
    "context_sha256": hashlib.sha256(context_bytes).hexdigest(),
    "route_summary": controls.get("route", "feature=on"),
    "metrics": metrics,
}
json.dump(output, open(out_path, "w"))
print("synthetic command ok")
'''


def clean_host():
    return {
        "captured_at": "2026-12-16T00:00:00Z",
        "platform": "Darwin",
        "machine": "arm64",
        "chip": "Test-Chip",
        "cores": 28,
        "load1": 1.0,
        "load5": 1.0,
        "load15": 1.0,
        "load_per_core": 0.036,
        "free_disk_gb": 200.0,
        "power_source": "ac",
        "provider_blockers": [],
        "other_builds": [],
    }


def git(repo, *args):
    subprocess.run(["/usr/bin/git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


class Fixture:
    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qualify-test-"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.name", "Test User")
        git(self.repo, "config", "user.email", "test@example.com")
        (self.repo / "README").write_text("fixture\n")
        git(self.repo, "add", "README")
        git(self.repo, "commit", "-q", "-m", "fixture")
        self.head = subprocess.run(
            ["/usr/bin/git", "-C", str(self.repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip()
        self.model = self.tmp / "model"
        self.model.mkdir()
        (self.model / "model.safetensors").write_bytes(b"weights bytes")
        self.metallib = self.tmp / "mlx.metallib"
        self.metallib.write_bytes(b"metallib bytes")
        self.prompt = self.tmp / "prompt.txt"
        self.prompt.write_text("qualification prompt text " * 20)
        self.bench = self.tmp / "fake-bench"
        self.base_bench = self.tmp / "fake-bench.base"
        self.calls_log = self.tmp / "calls.log"
        self.command = self.tmp / "fake-command"
        self.base_command = self.tmp / "fake-command.base"
        self.bench_base_cfg = {
            "revision": self.head[:7],
            "calls_log": str(self.calls_log),
            "prompt_sha256": sha256_file(self.prompt),
            "arms": {
                "A": {"tps": 10.0},
                "B": {"tps": 12.0},
            },
        }
        self.command_base_cfg = {
            "arms": {
                "A": {"decode_tps": 10.0, "token": "same"},
                "B": {"decode_tps": 12.0, "token": "same"},
            }
        }
        self.write_bench(self.bench_base_cfg)
        self.write_command(self.command_base_cfg)

    def write_bench(self, cfg):
        self.base_bench.write_text(FAKE_BENCH)
        self.base_bench.chmod(0o755)
        write_json(Path(str(self.bench) + ".cfg"), cfg)
        shutil.copyfile(self.base_bench, self.bench)
        self.bench.chmod(0o755)

    def write_command(self, cfg):
        self.base_command.write_text(FAKE_COMMAND)
        self.base_command.chmod(0o755)
        write_json(Path(str(self.command) + ".cfg"), cfg)
        shutil.copyfile(self.base_command, self.command)
        self.command.chmod(0o755)

    def plan(self, cells):
        return {
            "schema_version": 1,
            "plan_id": "test-plan",
            "description": "synthetic harness test plan",
            "sdk": {
                "repo": "Layr-Labs/mlx-swift-lm",
                "commit": self.head,
                "mlx_swift_commit": "b" * 40,
                "bench_binary": str(self.bench),
                "bench_binary_sha256": sha256_file(self.bench),
                "metallib_paths": [str(self.metallib)],
                "metallib_sha256": metallib_digest([str(self.metallib)])["digest"],
                "build_configuration": "release",
            },
            "model": {
                "path": str(self.model),
                "revision": "c" * 40,
                "weights_sha256": model_artifact_digest(self.model)["digest"],
            },
            "prompt": {"path": str(self.prompt), "sha256": sha256_file(self.prompt)},
            "cells": cells,
        }

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def campaign_cell(cell_id="qwen4-campaign-abba", **overrides):
    cell = {
        "id": cell_id,
        "bet": "qwen4-throughput",
        "kind": "throughput",
        "driver": "benchcbv2-campaign",
        "blocks": 2,
        "warmup_samples": 1,
        "primary_metric": "decode_tps",
        "gates": {"min_speedup": 1.15, "require_ci_lower": False},
        "arms": {
            "A": {"profile": "stock", "env": {"DARKBLOOM_FAKE_ARM": "A"}},
            "B": {
                "profile": "stock",
                "env": {"DARKBLOOM_FAKE_ARM": "B", "DARKBLOOM_FAKE_FEATURE": "1"},
                "expect_route_contains": ["feature=on"],
            },
        },
    }
    cell.update(overrides)
    return cell


def command_cell(kind, cell_id, **overrides):
    cell = {
        "id": cell_id,
        "bet": "gemma-cache-hit" if kind == "cache-hit" else "contention-ttft",
        "kind": kind,
        "driver": "command",
        "blocks": 2,
        "primary_metric": "cold_over_hit_ttft" if kind == "cache-hit" else "aggregate_tps",
        "gates": (
            {"min_speedup": 1.1, "require_ci_lower": False, "min_hit_ratio": 0.8, "min_cache_speedup": 3.0}
            if kind == "cache-hit" else
            {"min_speedup": 1.05, "require_ci_lower": False, "max_worst_token_gap_ms": 120.0,
             "min_overlap_ratio": 0.8, "min_solo_regression": 0.98}
        ),
        "arms": {
            "A": {
                "command": [
                    sys.executable,
                    "PLACEHOLDER",
                    "{context}",
                    "{out}",
                ],
                "env": {"DARKBLOOM_FAKE_ARM": "A"},
                "incumbents": 1,
            },
            "B": {
                "command": [
                    sys.executable,
                    "PLACEHOLDER",
                    "{context}",
                    "{out}",
                ],
                "env": {"DARKBLOOM_FAKE_ARM": "B"},
                "incumbents": 1,
                "expect_route_contains": ["feature=on"],
            },
        },
    }
    if kind == "contention":
        cell["require_arrivals"] = [320, 2048, 32768]
    cell.update(overrides)
    return cell


class StatsTests(unittest.TestCase):
    def test_t_critical_known_values(self):
        self.assertAlmostEqual(t_critical(1), 12.7062, places=3)
        self.assertAlmostEqual(t_critical(4), 2.7764, places=3)
        self.assertAlmostEqual(t_critical(62), 1.99897, places=4)
        self.assertAlmostEqual(t_critical(120), 1.97993, places=4)
        self.assertAlmostEqual(t_two_sided_p(t_critical(10), 10), 0.05, places=8)

    def test_ratio_stats_zero_variance_and_ci(self):
        zero = ratio_stats([2.0] * 6)
        self.assertAlmostEqual(zero["point"], 2.0)
        self.assertTrue(zero["ci_established"])
        self.assertAlmostEqual(zero["ci_low"], 2.0)
        self.assertAlmostEqual(zero["sign_test_p"], 0.03125)
        self.assertAlmostEqual(zero["mde_ratio_approx"], 1.0)
        small = ratio_stats([2.0] * 5)
        self.assertFalse(small["ci_established"])
        varied = ratio_stats([1.0, 2.0, 4.0])
        self.assertAlmostEqual(varied["point"], 2.0)
        self.assertTrue(varied["ci_established"])
        self.assertLess(varied["ci_low"], varied["point"])
        self.assertGreater(varied["ci_high"], varied["point"])
        self.assertGreater(varied["mde_ratio_approx"], 1.0)

    def test_ratio_stats_rejects_bad_input(self):
        with self.assertRaises(QualifyError):
            ratio_stats([])
        with self.assertRaises(QualifyError):
            ratio_stats([1.0, 0.0])


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.cleanup)

    def test_valid_plan_and_abba_schedule(self):
        plan = validate_plan(self.fx.plan([campaign_cell()]))
        self.assertEqual(plan["cells"][0]["id"], "qwen4-campaign-abba")
        schedule = abba_schedule(3, warmup_samples=1)
        arms = [item["arm"] for item in schedule]
        self.assertEqual(arms, ["A", "B", "A", "B", "B", "A", "B", "A", "A", "B", "A", "B", "B", "A"])

    def test_rejects_bad_pins_and_env(self):
        raw = self.fx.plan([campaign_cell()])
        raw["sdk"]["bench_binary_sha256"] = "0" * 64
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell()])
        raw["model"]["weights_sha256"] = "a" * 64
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell()])
        raw["cells"][0]["arms"]["B"]["env"]["DARKBLOOM_API_TOKEN"] = "x"
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell()])
        raw["cells"][0]["arms"]["B"]["env"]["PATH"] = "/tmp"
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell()])
        raw["cells"][0]["arms"]["B"]["env"]["DYLD_INSERT_LIBRARIES"] = "x"
        with self.assertRaises(QualifyError):
            validate_plan(raw)

    def test_rejects_profile_and_gate_errors(self):
        raw = self.fx.plan([campaign_cell()])
        raw["cells"][0]["arms"]["A"]["mtp_depth"] = 2
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell()])
        raw["cells"][0]["arms"]["B"] = {
            "profile": "decode", "mtp_depth": 0, "output_parity": "fast",
            "env": {"DARKBLOOM_FAKE_ARM": "B"},
        }
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell()])
        raw["cells"][0]["gates"]["exact_tokens"] = False
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell()])
        raw["cells"][0]["blocks"] = 999
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell(), campaign_cell()])
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw = self.fx.plan([campaign_cell()])
        raw["cells"][0]["steps"] = 512
        with self.assertRaises(QualifyError):
            validate_plan(raw)

    def test_command_cell_placeholders_and_incumbents(self):
        base = command_cell("cache-hit", "gemma-cache-hit-engine")
        base["arms"]["A"]["command"] = [sys.executable, "PLACEHOLDER", "{context}"]
        base["arms"]["B"]["command"] = [sys.executable, "PLACEHOLDER", "{context}"]
        raw = self.fx.plan([base])
        base["arms"]["A"]["command"] = [sys.executable, "PLACEHOLDER", "{context}", "{out}"]
        raw["cells"][0]["arms"]["A"]["command"] = [sys.executable, "PLACEHOLDER", "{context}"]
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        contention = command_cell("contention", "contention-grid")
        contention["arms"]["B"]["incumbents"] = 3
        with self.assertRaises(QualifyError):
            validate_plan(self.fx.plan([contention]))

    def test_blocked_cell_requires_blocker(self):
        raw = self.fx.plan([campaign_cell(status="blocked")])
        with self.assertRaises(QualifyError):
            validate_plan(raw)
        raw["cells"][0]["blocker"] = "driver missing"
        plan = validate_plan(raw)
        self.assertEqual(plan["cells"][0]["status"], "blocked")


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.cleanup)

    def build_plan(self):
        self.fx.write_bench(dict(self.fx.bench_base_cfg, prompt_sha256=sha256_file(self.fx.prompt)))
        raw = self.fx.plan([campaign_cell()])
        return validate_plan(raw)

    def test_identity_pass_and_recheck(self):
        plan = self.build_plan()
        snapshot = verify_identity(plan, self.fx.repo)
        self.assertEqual(snapshot["sdk_commit"], self.fx.head)
        self.assertEqual(snapshot["identity_sha256"], identity_digest(snapshot))
        recheck_identity(snapshot)
        self.assertEqual(len(snapshot["weight_files"]), 1)

    def test_identity_tamper_failures(self):
        plan = self.build_plan()
        snapshot = verify_identity(plan, self.fx.repo)
        (self.fx.model / "model.safetensors").write_bytes(b"changed weights bytes")
        with self.assertRaises(QualifyError):
            recheck_identity(snapshot)
        with self.assertRaises(QualifyError):
            verify_identity(plan, self.fx.repo)
        (self.fx.model / "model.safetensors").write_bytes(b"weights bytes")
        (self.fx.repo / "untracked.txt").write_text("dirty\n")
        with self.assertRaises(QualifyError):
            verify_identity(plan, self.fx.repo)
        (self.fx.repo / "untracked.txt").unlink()
        self.fx.bench.write_text(self.fx.bench.read_text() + "\n# tamper")
        with self.assertRaises(QualifyError):
            verify_identity(plan, self.fx.repo)

    def test_metallib_and_model_digest(self):
        first = metallib_digest([str(self.fx.metallib)])["digest"]
        second = metallib_digest([str(self.fx.metallib)])["digest"]
        self.assertEqual(first, second)
        self.assertNotEqual(first, "0" * 64)
        with self.assertRaises(QualifyError):
            metallib_digest([str(self.fx.tmp / "missing.metallib")])
        empty = self.fx.tmp / "empty-model"
        empty.mkdir()
        with self.assertRaises(QualifyError):
            model_artifact_digest(empty)


class CampaignRunnerTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.cleanup)
        self.fx.write_bench(dict(self.fx.bench_base_cfg, prompt_sha256=sha256_file(self.fx.prompt)))

    def raw_plan(self, cells):
        return self.fx.plan(cells)

    def write_plan(self, cells):
        path = self.fx.tmp / "plan.json"
        write_json(path, self.raw_plan(cells))
        return path

    def test_abba_run_validated_and_order(self):
        plan_path = self.write_plan([campaign_cell()])
        out = self.fx.tmp / "out"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertTrue(summary["all_validated"])
        cell = summary["cells"][0]
        self.assertEqual(cell["verdict"], "VALIDATED")
        self.assertAlmostEqual(cell["speedup"]["point"], 1.2, places=6)
        self.assertEqual(cell["samples"], 8)
        self.assertEqual(cell["token_sha256"], token_list_sha256(list(range(10, 1034))))
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertIsNotNone(manifest["identity_sha256"])
        self.assertEqual(manifest["identity_sha256"], summary["identity_sha256"])
        calls = self.fx.calls_log.read_text().split()
        self.assertEqual(calls, ["A", "B", "A", "B", "B", "A", "B", "A", "A", "B"])

    def test_token_mismatch_not_validated(self):
        cfg = dict(self.fx.bench_base_cfg, prompt_sha256=sha256_file(self.fx.prompt))
        cfg["arms"] = {"A": {"tps": 10.0}, "B": {"tps": 12.0, "tokens_shift": True}}
        self.fx.write_bench(cfg)
        plan_path = self.write_plan([campaign_cell()])
        out = self.fx.tmp / "out"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 1)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["cells"][0]["verdict"], "NOT_VALIDATED")
        self.assertFalse(summary["cells"][0]["gates"]["exact_tokens"]["pass"])

    def test_missing_feature_route_not_validated(self):
        plan_path = self.write_plan([campaign_cell()])
        out = self.fx.tmp / "out"
        # Remove B's feature flag so route is feature=off but expectations demand on.
        raw = self.raw_plan([campaign_cell()])
        raw["cells"][0]["arms"]["B"]["env"].pop("DARKBLOOM_FAKE_FEATURE")
        write_json(plan_path, raw)
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 1)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["cells"][0]["verdict"], "NOT_VALIDATED")
        self.assertFalse(summary["cells"][0]["gates"]["feature_engaged"]["pass"])

    def test_guard_refusals(self):
        plan_path = self.write_plan([campaign_cell()])
        out = self.fx.tmp / "out"
        with self.assertRaises(GuardError):
            run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=False,
                     host_probe=clean_host)
        dirty = clean_host()
        dirty["provider_blockers"] = [{"pid": 42, "name": "darkbloom"}]
        with self.assertRaises(GuardError):
            run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                     host_probe=lambda: dirty)
        busy = clean_host()
        busy["load_per_core"] = 2.0
        with self.assertRaises(GuardError):
            run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                     host_probe=lambda: busy)
        self.assertFalse((out / ".lane-lock.json").exists())

    def test_identity_mismatch_refused(self):
        plan_path = self.write_plan([campaign_cell()])
        raw = json.loads(plan_path.read_text())
        raw["sdk"]["bench_binary_sha256"] = "d9f4c2a1" * 8
        write_json(plan_path, raw)
        with self.assertRaises(IdentityError):
            run_plan(plan_path, self.fx.repo, self.fx.tmp / "out", execute=True,
                     exclusive_gpu_lease=True, host_probe=clean_host)

    def test_failed_driver_aborts_and_reports(self):
        cfg = dict(self.fx.bench_base_cfg, prompt_sha256=sha256_file(self.fx.prompt))
        plan_path = self.write_plan([campaign_cell()])
        raw = json.loads(plan_path.read_text())
        raw["cells"][0]["arms"]["A"]["env"]["DARKBLOOM_FAKE_FAIL"] = "A"
        write_json(plan_path, raw)
        out = self.fx.tmp / "out"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 1)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["cells"][0]["verdict"], "NOT_VALIDATED")
        self.assertTrue((out / "abort.txt").is_file())

    def test_campaign_receipt_validation_mtp_route(self):
        plan = validate_plan(self.raw_plan([campaign_cell()]))
        snapshot = verify_identity(plan, self.fx.repo)
        cell = dict(plan["cells"][0])
        arm = dict(cell["arms"]["B"])
        arm.update({"profile": "decode", "mtp_depth": 3, "prefill_chunk": 512,
                    "solo_stripe": None, "output_parity": "fast"})
        receipt = self.fx.tmp / "receipt.json"
        receipt.write_text(json.dumps({
            "schemaVersion": 2,
            "modelPath": str(self.fx.model.resolve()),
            "modelRevision": plan["model"]["revision"],
            "sourceRevision": snapshot["bench_revision"],
            "mlxSwiftRevision": plan["sdk"]["mlx_swift_commit"],
            "profile": "decode",
            "promptSHA256": sha256_file(self.fx.prompt),
            "promptTokenIDs": list(range(120)),
            "generatedTokenIDs": list(range(1024)),
            "requestedGeneratedTokens": 1024,
            "generatedText": "x",
            "phaseMetrics": {"promptTokens": 120, "submittedAt": 10.0, "firstTokenAt": 10.1,
                             "lastTokenAt": 20.1, "generatedTokens": 1024},
            "prefillChunk": 512,
            "mtpDepth": 3,
            "outputParity": "fast",
            "verificationRoute": "rectangular-target-authoritative",
            "routeSummary": {
                "engine": "v2-contiguous", "target": "pinned-default",
                "prefill": "chunk=512,solo-stripe=off", "decode": "inline-mtp",
                "mtp": "inline-fixed-k3,verify=rectangular,rounds=64,proposed=256,accepted=128,emitted=1024",
                "modelOptimizations": "feature=on", "outputParity": "fast",
                "verificationRoute": "rectangular-target-authoritative",
            },
            "gpuLockOwner": "big-05",
            "peakMemoryBytes": 123,
        }))
        result = validate_campaign_receipt(receipt, plan, cell, arm, snapshot["bench_revision"])
        self.assertTrue(result["feature_route_ok"])
        data = json.loads(receipt.read_text())
        data["routeSummary"]["mtp"] = data["routeSummary"]["mtp"].replace("rounds=64", "rounds=0")
        receipt.write_text(json.dumps(data))
        with self.assertRaises(QualifyError):
            validate_campaign_receipt(receipt, plan, cell, arm, snapshot["bench_revision"])


class CommandRunnerTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.cleanup)
        self.fx.write_command({
            "arms": {
                "A": {"decode_tps": 10.0, "token": "same", "route": "feature=on",
                      "cold_ttft_ms": 200.0, "hit_ttft_ms": 50.0, "hit_tokens": 800, "prefix_tokens": 1000},
                "B": {"decode_tps": 12.0, "token": "same", "route": "feature=on",
                      "cold_ttft_ms": 200.0, "hit_ttft_ms": 40.0, "hit_tokens": 900, "prefix_tokens": 1000},
            }
        })

    def make_plan(self, cell):
        for arm in ("A", "B"):
            cell["arms"][arm]["command"] = [
                item.replace("PLACEHOLDER", str(self.fx.command)) for item in cell["arms"][arm]["command"]
            ]
        raw = self.fx.plan([cell])
        path = self.fx.tmp / "plan.json"
        write_json(path, raw)
        return path

    def test_cache_hit_validated(self):
        cell = command_cell("cache-hit", "gemma-cache-hit-engine")
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-cache"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 0)
        summary = json.loads((out / "summary.json").read_text())
        cell_summary = summary["cells"][0]
        self.assertEqual(cell_summary["verdict"], "VALIDATED")
        self.assertAlmostEqual(cell_summary["speedup"]["point"], 50.0 / 40.0, places=6)
        self.assertTrue(cell_summary["gates"]["hit_observed"]["pass"])
        self.assertTrue(cell_summary["gates"]["min_hit_ratio"]["pass"])
        self.assertTrue(cell_summary["gates"]["min_cache_speedup"]["pass"])

    def test_cache_hit_failures(self):
        cfg = {
            "arms": {
                "A": {"token": "same", "cold_ttft_ms": 200.0, "hit_ttft_ms": 40.0,
                      "hit_tokens": 900, "prefix_tokens": 1000, "hit_observed": True},
                "B": {"token": "same", "cold_ttft_ms": 200.0, "hit_ttft_ms": 40.0,
                      "hit_tokens": 400, "prefix_tokens": 1000, "hit_observed": False,
                      "first_divergence": 5, "hit_token": "different"},
            }
        }
        self.fx.write_command(cfg)
        cell = command_cell("cache-hit", "gemma-cache-hit-engine")
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-cache-fail"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 1)
        summary = json.loads((out / "summary.json").read_text())
        gates = summary["cells"][0]["gates"]
        self.assertEqual(summary["cells"][0]["verdict"], "NOT_VALIDATED")
        self.assertFalse(gates["exact_tokens"]["pass"])
        self.assertFalse(gates["hit_observed"]["pass"])
        self.assertFalse(gates["min_hit_ratio"]["pass"])

    def test_cache_hit_first_divergence_fails_exactness(self):
        cfg = {
            "arms": {
                "A": {"token": "same", "route": "feature=on", "cold_ttft_ms": 200.0,
                      "hit_ttft_ms": 40.0, "hit_tokens": 900, "prefix_tokens": 1000},
                "B": {"token": "same", "route": "feature=on", "cold_ttft_ms": 200.0,
                      "hit_ttft_ms": 40.0, "hit_tokens": 900, "prefix_tokens": 1000,
                      "first_divergence": 3},
            }
        }
        self.fx.write_command(cfg)
        cell = command_cell("cache-hit", "gemma-cache-hit-engine")
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-divergence"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 1)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["cells"][0]["verdict"], "NOT_VALIDATED")
        self.assertFalse(summary["cells"][0]["gates"]["exact_tokens"]["pass"])
        self.assertIn("first_divergence", summary["cells"][0]["gates"]["exact_tokens"]["detail"])

    def test_contention_validated_and_gate_failure(self):
        cfg = {
            "arms": {
                "A": {"token": "same", "route": "feature=on", "solo_decode_tps": 70.0},
                "B": {"token": "same", "route": "feature=on", "solo_decode_tps": 69.0,
                      "aggregate_output_tps": 115.0, "worst_token_gap_ms": 80.0},
            }
        }
        self.fx.write_command(cfg)
        cell = command_cell("contention", "contention-grid")
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-contention"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["cells"][0]["verdict"], "VALIDATED")
        self.assertTrue(summary["cells"][0]["gates"]["max_worst_token_gap_ms"]["pass"])
        self.assertTrue(summary["cells"][0]["gates"]["min_overlap_ratio"]["pass"])
        self.assertTrue(summary["cells"][0]["gates"]["min_solo_regression"]["pass"])

        cfg["arms"]["B"]["worst_token_gap_ms"] = 500.0
        cfg["arms"]["B"]["solo_decode_tps"] = 50.0
        self.fx.write_command(cfg)
        cell = command_cell("contention", "contention-grid")
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-contention-fail"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 1)
        summary = json.loads((out / "summary.json").read_text())
        gates = summary["cells"][0]["gates"]
        self.assertFalse(gates["max_worst_token_gap_ms"]["pass"])
        self.assertFalse(gates["min_solo_regression"]["pass"])

    def test_contention_missing_arrival_invalid(self):
        cfg = {
            "arms": {
                "A": {"token": "same", "route": "feature=on", "arrivals": [320, 2048, 32768]},
                "B": {"token": "same", "route": "feature=on", "arrivals": [320, 2048]},
            }
        }
        self.fx.write_command(cfg)
        cell = command_cell("contention", "contention-grid")
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-contention-missing"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 1)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["cells"][0]["verdict"], "NOT_VALIDATED")
        self.assertTrue((out / "abort.txt").is_file())

    def test_confound_on_load_drift(self):
        state = {"calls": 0}

        def probe():
            state["calls"] += 1
            snap = clean_host()
            snap["load_per_core"] = 0.9 if state["calls"] == 3 else 0.05
            return snap

        cell = command_cell("cache-hit", "gemma-cache-hit-engine")
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-confound"
        run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True, host_probe=probe)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["cells"][0]["verdict"], "CONFOUNDED_RERUN")


    def test_lower_is_better_primary_metric(self):
        cfg = {
            "arms": {
                "A": {"ttft_ms": 100.0, "token": "same", "route": "feature=on"},
                "B": {"ttft_ms": 80.0, "token": "same", "route": "feature=on"},
            }
        }
        self.fx.write_command(cfg)
        cell = {
            "id": "qwen4-ttft-cmd",
            "bet": "qwen4-throughput",
            "kind": "throughput",
            "driver": "command",
            "blocks": 2,
            "primary_metric": "ttft_ms",
            "gates": {"min_speedup": 1.2, "require_ci_lower": False},
            "arms": {
                "A": {"command": [sys.executable, "PLACEHOLDER", "{context}", "{out}"],
                      "env": {"DARKBLOOM_FAKE_ARM": "A"}},
                "B": {"command": [sys.executable, "PLACEHOLDER", "{context}", "{out}"],
                      "env": {"DARKBLOOM_FAKE_ARM": "B"}},
            },
        }
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-ttft"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertAlmostEqual(summary["cells"][0]["speedup"]["point"], 1.25, places=6)

    def test_lane_lock_refuses_live_owner(self):
        cell = command_cell("cache-hit", "gemma-cache-hit-engine")
        plan_path = self.make_plan(cell)
        out = self.fx.tmp / "out-locked"
        out.mkdir()
        write_json(out / ".lane-lock.json", {
            "owner": "other-lane",
            "pid": os.getpid(),
            "host": __import__("socket").gethostname(),
            "heartbeat_epoch": __import__("time").time(),
        })
        with self.assertRaises(GuardError):
            run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                     host_probe=clean_host)
        self.assertTrue((out / ".lane-lock.json").is_file())

    def test_blocked_cell_shows_blocked(self):
        cell = campaign_cell(status="blocked", blocker="driver missing")
        raw = self.fx.plan([cell])
        plan_path = self.fx.tmp / "plan-blocked.json"
        write_json(plan_path, raw)
        out = self.fx.tmp / "out-blocked"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 1)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["cells"][0]["verdict"], "BLOCKED")


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.cleanup)
        self.fx.write_bench(dict(self.fx.bench_base_cfg, prompt_sha256=sha256_file(self.fx.prompt)))

    def test_matrix_without_runs_is_unrun_blocked(self):
        matrix = build_matrix(load_registry(ROOT / "big-bets-28.json"), [])
        self.assertEqual(len(matrix["bets"]), 3)
        statuses = {bet["bet"]: bet["overall_status"] for bet in matrix["bets"]}
        self.assertEqual(statuses["qwen4-throughput"], "UNRUN")
        self.assertEqual(statuses["gemma-cache-hit"], "BLOCKED")
        self.assertEqual(statuses["contention-ttft"], "BLOCKED")
        markdown = render_matrix_markdown(matrix)
        self.assertIn("No cache-hit JSON emitter", markdown)
        self.assertIn("UNRUN", markdown)
        self.assertIn("BLOCKED", markdown)

    def test_matrix_with_validated_run(self):
        cell = campaign_cell(cell_id="qwen4-campaign-abba")
        plan_path = self.fx.tmp / "plan.json"
        write_json(plan_path, self.fx.plan([cell]))
        out = self.fx.tmp / "out"
        code, _ = run_plan(plan_path, self.fx.repo, out, execute=True, exclusive_gpu_lease=True,
                           host_probe=clean_host)
        self.assertEqual(code, 0)
        md_path = self.fx.tmp / "matrix.md"
        matrix = write_matrix(ROOT / "big-bets-28.json", [str(out)], str(md_path))
        qwen = next(bet for bet in matrix["bets"] if bet["bet"] == "qwen4-throughput")
        self.assertEqual(qwen["overall_status"], "BLOCKED")
        self.assertEqual(qwen["required_evidence"][0]["status"], "VALIDATED")
        self.assertEqual(qwen["required_evidence"][1]["status"], "BLOCKED")
        self.assertIn("sdk `" + self.fx.head, md_path.read_text())
        self.assertTrue(md_path.with_suffix(".json").is_file())



class CliTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.cleanup)
        self.fx.write_bench(dict(self.fx.bench_base_cfg, prompt_sha256=sha256_file(self.fx.prompt)))

    def test_cli_plan_validate_and_exit_codes(self):
        plan_path = self.fx.tmp / "plan.json"
        write_json(plan_path, self.fx.plan([campaign_cell()]))
        self.assertEqual(cli.main(["validate-plan", "--plan", str(plan_path)]), 0)
        self.assertEqual(cli.main(["plan", "--plan", str(plan_path), "--repo", str(self.fx.repo)]), 0)
        bad = self.fx.tmp / "bad.json"
        bad.write_text("{not json")
        self.assertEqual(cli.main(["validate-plan", "--plan", str(bad)]), 2)
        self.assertEqual(cli.main(["plan", "--plan", str(plan_path), "--repo", str(self.fx.repo),
                                   "--verify-files"]), 0)

    def test_cli_matrix(self):
        out = self.fx.tmp / "matrix.md"
        self.assertEqual(cli.main(["matrix", "--registry", str(ROOT / "big-bets-28.json"),
                                   "--out", str(out)]), 0)
        self.assertTrue(out.is_file())
        self.assertTrue(out.with_suffix(".json").is_file())


if __name__ == "__main__":
    unittest.main()
