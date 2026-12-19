"""Offline, fail-closed self-checks for the qualification harness."""

from __future__ import annotations

import functools
import importlib.util
import re
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from .common import ValidationError, parse_utc, require, utc_now
from .plan import build_plan, cell_environment
from .receipts import build_receipt, template_receipt, unrun_cell, validate_receipt
from .registry import validate_registry, validate_suite_files

SWITCH_RE = re.compile(r"DARKBLOOM_[A-Z0-9_]+")
DEFAULT_FORBIDDEN_DIRS = {"__pycache__"}


@functools.lru_cache(maxsize=4)
def _forkdiff_module(repo_text: str):
    repo = Path(repo_text)
    script = repo / "scripts" / "check_forkdiff.py"
    require(script.is_file(), "scripts/check_forkdiff.py is missing")
    spec = importlib.util.spec_from_file_location("pcq_check_forkdiff", script)
    require(spec is not None and spec.loader is not None, "cannot load check_forkdiff.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _forkdiff_glob_regex(repo: Path, glob: str) -> re.Pattern[str]:
    return _forkdiff_module(str(repo)).glob_to_regex(glob)


def _fork_globs(repo: Path) -> list[str]:
    path = repo / "fork.yaml"
    require(path.is_file(), "fork.yaml is missing")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValidationError(f"fork.yaml is invalid YAML: {error}") from error
    found: list[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        for key in ("globs", "ignore"):
            if isinstance(node.get(key), list):
                found.extend(str(item) for item in node[key])
        for child in node.get("sub", []) or []:
            walk(child)

    walk(data.get("def") if isinstance(data, dict) else None)
    ignore = data.get("ignore") if isinstance(data, dict) else None
    if isinstance(ignore, list):
        found.extend(str(item) for item in ignore)
    return found


def check_registry_consistency(registry: dict[str, Any], repo: Path, base_dir: Path) -> dict[str, Any]:
    validate_registry(registry)
    errors = validate_suite_files(registry, repo)
    if errors:
        raise ValidationError("; ".join(errors[:10]))
    suite_cells = [cell for cell in registry["cells"] if cell["kind"] == "suite"]
    offline_cells = [cell for cell in registry["cells"] if cell["kind"] == "offline"]
    driver_cells = [cell for cell in registry["cells"] if cell["kind"] == "driver"]
    suite_files = sorted({path for cell in suite_cells for path in cell["files"]})
    filters = sorted({token for cell in suite_cells for token in cell["filters"]})
    for cell in suite_cells:
        require(set(cell["required_pins"]) >= {"head_sha", "test_bundle_sha256", "mlx_metallib_sha256"},
                f"{cell['id']}: baseline pins missing")
        require(cell["hardware_scope"] in ("any-apple-silicon", "m5"), f"{cell['id']}: hardware_scope invalid")
    for cell in driver_cells:
        require(cell.get("measurement") in {item["name"] for item in registry["measurements"]},
                f"{cell['id']}: driver measurement is not declared")
    return {
        "cells": len(registry["cells"]),
        "offline_cells": len(offline_cells),
        "suite_cells": len(suite_cells),
        "driver_cells": len(driver_cells),
        "suite_files": len(suite_files),
        "filters": len(filters),
        "measurements": len(registry["measurements"]),
        "switches": len(registry["switches"]),
        "base_sha": registry["base_sha"],
        "checked_at": utc_now(),
    }


def check_switch_surface_audit(registry: dict[str, Any], repo: Path, base_dir: Path) -> dict[str, Any]:
    occurrences: dict[str, dict[str, Any]] = {}
    scanned_files = 0
    for relative in registry["switch_audit_paths"]:
        root = repo / relative
        require(root.exists(), f"switch audit path missing: {relative}")
        files = sorted(root.rglob("*.swift")) if root.is_dir() else [root]
        for path in files:
            scanned_files += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in SWITCH_RE.finditer(text):
                key = match.group(0)
                entry = occurrences.setdefault(key, {"occurrences": 0, "files": []})
                entry["occurrences"] += 1
                rel = str(path.relative_to(repo))
                if rel not in entry["files"]:
                    entry["files"].append(rel)
    discovered = set(occurrences)
    audited = {item["key"] for item in registry["switches"]}
    missing = sorted(discovered - audited)
    extra = sorted(audited - discovered)
    if missing or extra:
        raise ValidationError(f"switch audit mismatch; unregistered={missing}, not-found={extra}")
    for item in registry["switches"]:
        entry = occurrences[item["key"]]
        require(entry["occurrences"] > 0, f"switch {item['key']}: no source occurrence")
        require(isinstance(item["parent_rollback"], str) and len(item["parent_rollback"].split()) >= 4,
                f"switch {item['key']}: parent_rollback too vague")
    return {
        "switches": len(occurrences),
        "scanned_files": scanned_files,
        "audit_paths": list(registry["switch_audit_paths"]),
        "discovered": {key: occurrences[key] for key in sorted(occurrences)},
        "audited": [item["key"] for item in registry["switches"]],
    }


def _harness_files(registry: dict[str, Any], repo: Path) -> list[str]:
    paths: list[str] = []
    for relative in registry["harness_paths"]:
        target = repo / relative
        require(target.exists(), f"harness path missing: {relative}")
        if target.is_dir():
            for path in sorted(target.rglob("*")):
                if path.is_file() and not any(part in DEFAULT_FORBIDDEN_DIRS for part in path.parts):
                    if path.suffix == ".pyc":
                        continue
                    paths.append(str(path.relative_to(repo)))
        else:
            paths.append(relative)
    return sorted(set(paths))


def check_fork_yaml_coverage(registry: dict[str, Any], repo: Path, base_dir: Path) -> dict[str, Any]:
    globs = _fork_globs(repo)
    compiled = [(_glob, _forkdiff_glob_regex(repo, _glob)) for _glob in globs]
    files = _harness_files(registry, repo)
    uncovered = []
    matched_globs: set[str] = set()
    for relative in files:
        hits = [pattern for pattern, regex in compiled if regex.match(relative)]
        if not hits:
            uncovered.append(relative)
        else:
            matched_globs.update(hits)
    if uncovered:
        raise ValidationError(f"paths not described by fork.yaml: {uncovered[:10]}")
    owned_globs = [pattern for pattern in globs if "paged-checkpoint-qualification" in pattern
                   or "paged-kv-ssd-checkpoint-qualification" in pattern]
    require(owned_globs, "fork.yaml has no dedicated paged checkpoint qualification glob")
    stale = [pattern for pattern in owned_globs if pattern not in matched_globs]
    if stale:
        raise ValidationError(f"stale qualification globs: {stale}")
    return {
        "harness_files": len(files),
        "covered": len(files),
        "owned_globs": owned_globs,
        "matched_globs": sorted(matched_globs),
    }


def _synthetic_receipt(registry: dict[str, Any]) -> dict[str, Any]:
    base_sha = registry["base_sha"]
    head_sha = "1" * 40
    provenance = {
        "repo": "Layr-Labs/mlx-swift-lm",
        "base_branch": registry["base_branch"],
        "base_sha": base_sha,
        "head_sha": head_sha,
        "head_branch": "feat/self-test",
        "git_tree": "2" * 40,
        "commits_ahead": 1,
        "base_is_ancestor": True,
        "changed_files": ["fork.yaml"],
        "diff_sha256": "3" * 64,
        "worktree_clean": True,
        "dirty_paths": [],
    }
    pins = {
        "head_sha": head_sha,
        "test_bundle_sha256": None,
        "mlx_metallib_sha256": None,
        "weights_sha256": None,
        "model_revision": None,
    }
    environment = {
        "captured_at": utc_now(),
        "chip": "Apple M3 Ultra",
        "cpu_cores": 28,
        "memory_bytes": 274_877_906_944,
        "os": "macOS 27.3",
        "system": "Darwin",
        "machine": "arm64",
        "python": "3.0",
        "load_1": 0.5,
        "load_5": 0.4,
        "load_15": 0.3,
        "load_per_core": 0.02,
        "provider_services": [],
    }
    lane = {
        "assigned": False,
        "lane_id": None,
        "authorization": None,
        "doctor": {"ok": False, "failures": ["no assigned lane id"]},
    }
    cells = []
    for cell in registry["cells"]:
        if cell["kind"] == "offline":
            cells.append({
                "id": cell["id"], "kind": cell["kind"], "requirement": cell["requirement"],
                "scenarios": list(cell["scenarios"]), "status": "PASS",
                "reason": "synthetic self-test pass", "details": {},
            })
        elif cell["kind"] == "driver":
            cells.append(unrun_cell(cell, cell["blocker"]))
        else:
            cells.append(unrun_cell(cell, "lane not assigned"))
    return build_receipt(registry, provenance, pins, environment, lane, cells, generated_at=utc_now())


def _make_suite_pass(receipt: dict[str, Any], registry: dict[str, Any], cell_id: str) -> dict[str, Any]:
    reg_cell = next(cell for cell in registry["cells"] if cell["id"] == cell_id)
    replacement = {
        "id": reg_cell["id"], "kind": "suite", "requirement": "lane",
        "scenarios": list(reg_cell["scenarios"]), "status": "PASS",
        "reason": "all selected tests passed",
        "command": ["swift", "test", "--build-system", "native", "--skip-build", "--no-parallel",
                    "--filter", "|".join(reg_cell["filters"])],
        "env": {"MLX_ENABLE_TF32": "0"},
        "exit_code": 0, "duration_ms": 10,
        "tests": {"executed": 1, "passed": 1, "failed": 0, "skipped": 0, "unexpected_failures": 0},
        "log_sha256": "4" * 64, "log_tail": "ok",
        "hardware_scope": reg_cell["hardware_scope"],
        "required_pins": list(reg_cell["required_pins"]),
    }
    if reg_cell.get("gpu", False):
        replacement["env"]["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] = "1"
    cells = [replacement if cell["id"] == cell_id else cell for cell in receipt["cells"]]
    receipt = dict(receipt)
    receipt["cells"] = cells
    return receipt


def check_receipt_contract_self_test(registry: dict[str, Any], repo: Path, base_dir: Path) -> dict[str, Any]:
    template = template_receipt(registry)
    validate_receipt(template, registry, template=True)
    try:
        validate_receipt(template, registry, template=False)
        raise ValidationError("template accepted as evidence")
    except ValidationError as error:
        if "template" not in str(error):
            raise
    valid = _synthetic_receipt(registry)
    validate_receipt(valid, registry, template=False)
    rejections: list[str] = []
    mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = []

    def expect_reject(name: str, mutate: Callable[[dict[str, Any]], None]) -> None:
        candidate = __import__("copy").deepcopy(valid)
        mutate(candidate)
        try:
            validate_receipt(candidate, registry, template=False)
        except ValidationError:
            rejections.append(name)
            return
        raise ValidationError(f"self-test mutation was accepted: {name}")

    def placeholder(candidate: dict[str, Any]) -> None:
        candidate["provenance"]["head_branch"] = "<placeholder>"

    def missing_cell(candidate: dict[str, Any]) -> None:
        candidate["cells"].pop()

    def wrong_status(candidate: dict[str, Any]) -> None:
        candidate["status"] = "PASS"

    def lane_pass_without_lane(candidate: dict[str, Any]) -> None:
        updated = _make_suite_pass(candidate, registry, "lane.unit_policy")
        candidate["cells"] = updated["cells"]

    def lane_pass_missing_pins(candidate: dict[str, Any]) -> None:
        updated = _make_suite_pass(candidate, registry, "lane.unit_policy")
        candidate["cells"] = updated["cells"]
        candidate["lane"] = {
            "assigned": True, "lane_id": "T3-HW-ASSIGNED",
            "authorization": {"authorized_by": "T3-HW", "expires_at": "2099-01-01T00:00:00Z"},
            "doctor": {"ok": True, "failures": []},
        }
        changed = build_receipt(registry, candidate["provenance"], candidate["pins"],
                                candidate["environment"], candidate["lane"], candidate["cells"])
        candidate.update(changed)

    def skipped_pass(candidate: dict[str, Any]) -> None:
        updated = _make_suite_pass(candidate, registry, "lane.unit_policy")
        suite = next(cell for cell in updated["cells"] if cell["id"] == "lane.unit_policy")
        suite["tests"] = {"executed": 2, "passed": 1, "failed": 0, "skipped": 1, "unexpected_failures": 0}
        candidate["cells"] = updated["cells"]

    def zero_tests_pass(candidate: dict[str, Any]) -> None:
        updated = _make_suite_pass(candidate, registry, "lane.unit_policy")
        suite = next(cell for cell in updated["cells"] if cell["id"] == "lane.unit_policy")
        suite["tests"] = {"executed": 0, "passed": 0, "failed": 0, "skipped": 0, "unexpected_failures": 0}
        candidate["cells"] = updated["cells"]

    def tampered_measurement(candidate: dict[str, Any]) -> None:
        candidate["measurements"]["scenario_coverage"]["status"] = "FAIL"

    mutations.extend([
        ("placeholder", placeholder),
        ("missing_cell", missing_cell),
        ("wrong_overall_status", wrong_status),
        ("lane_pass_without_lane", lane_pass_without_lane),
        ("lane_pass_missing_pins", lane_pass_missing_pins),
        ("skipped_test_pass", skipped_pass),
        ("zero_test_pass", zero_tests_pass),
        ("tampered_measurement", tampered_measurement),
    ])
    for name, mutate in mutations:
        expect_reject(name, mutate)
    return {
        "template_validated": True,
        "valid_receipt_validated": True,
        "mutations_rejected": rejections,
        "mutation_count": len(mutations),
    }


def check_scenario_coverage(registry: dict[str, Any], repo: Path, base_dir: Path) -> dict[str, Any]:
    plan = build_plan(registry, str(repo))
    scenario_stats: dict[str, dict[str, int]] = {}
    for cell in registry["cells"]:
        for scenario in cell["scenarios"]:
            stats = scenario_stats.setdefault(scenario, {"cells": 0, "executable": 0, "driver": 0})
            stats["cells"] += 1
            if cell["kind"] == "driver":
                stats["driver"] += 1
            else:
                stats["executable"] += 1
    missing = [scenario for scenario in registry["required_scenarios"] if scenario not in scenario_stats]
    require(not missing, f"required scenarios with no cell: {missing}")
    driver_only = sorted(
        scenario for scenario, stats in scenario_stats.items() if stats["executable"] == 0 and stats["driver"] > 0)
    env_checked = 0
    pins_checked = 0
    for reg_cell, plan_cell in zip(registry["cells"], plan["cells"]):
        require(reg_cell["id"] == plan_cell["cell_id"], "plan cell order mismatch")
        if reg_cell["kind"] != "suite":
            continue
        env = cell_environment(registry, reg_cell, base_env={"MLX_ENABLE_TF32": "1", "PATH": "/usr/bin"})
        require(env.get("MLX_ENABLE_TF32") == "0", f"{reg_cell['id']}: MLX_ENABLE_TF32 not pinned")
        if reg_cell.get("gpu", False):
            require(env.get("DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST") == "1",
                    f"{reg_cell['id']}: GPU env missing")
        else:
            require("DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST" not in env,
                    f"{reg_cell['id']}: CPU cell must not set GPU env")
        if reg_cell.get("env"):
            for key, value in reg_cell["env"].items():
                require(env.get(key) == value, f"{reg_cell['id']}: override {key} not applied")
        for switch in registry["switches"]:
            if switch["key"] not in reg_cell.get("env", {}):
                require(switch["key"] not in env, f"{reg_cell['id']}: switch {switch['key']} not cleared")
        env_checked += 1
        for pin in reg_cell["required_pins"]:
            require(isinstance(pin, str) and pin, f"{reg_cell['id']}: empty pin")
            pins_checked += 1
    return {
        "required_scenarios": len(registry["required_scenarios"]),
        "scenarios": scenario_stats,
        "driver_only_scenarios": driver_only,
        "suite_cells_env_checked": env_checked,
        "pins_checked": pins_checked,
        "cells": len(registry["cells"]),
    }


CHECK_FUNCS: dict[str, Callable[[dict[str, Any], Path, Path], dict[str, Any]]] = {
    "registry_consistency": check_registry_consistency,
    "switch_surface_audit": check_switch_surface_audit,
    "fork_yaml_coverage": check_fork_yaml_coverage,
    "receipt_contract_self_test": check_receipt_contract_self_test,
    "scenario_coverage": check_scenario_coverage,
}


def run_offline_cells(registry: dict[str, Any], repo: Path, base_dir: Path) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for cell in registry["cells"]:
        if cell["kind"] != "offline":
            continue
        started = time.monotonic()
        try:
            details = CHECK_FUNCS[cell["check"]](registry, repo, base_dir)
            status = "PASS"
            reason = "offline check passed"
        except ValidationError as error:
            details = {}
            status = "FAIL"
            reason = str(error)
        except Exception as error:  # fail closed, never report PASS on an unexpected error
            details = {}
            status = "FAIL"
            reason = f"{type(error).__name__}: {error}"
        duration_ms = max(0, int(round((time.monotonic() - started) * 1000)))
        details = {**details, "duration_ms": duration_ms}
        cells.append({
            "id": cell["id"],
            "kind": "offline",
            "requirement": "offline",
            "scenarios": list(cell["scenarios"]),
            "status": status,
            "reason": reason,
            "details": details,
        })
    return cells
