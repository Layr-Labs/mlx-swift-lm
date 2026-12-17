"""Registry schema and repo-consistency validation for qualification cells."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .common import (
    SCHEMA_VERSION,
    UNIT,
    ValidationError,
    clean_relative_path,
    is_hex40,
    read_json,
    require,
)

REGISTRY_FILE = "registry.json"
CHECK_NAMES = {
    "registry_consistency",
    "switch_surface_audit",
    "fork_yaml_coverage",
    "receipt_contract_self_test",
    "scenario_coverage",
}
SWITCH_KEY = re.compile(r"^DARKBLOOM_[A-Z0-9_]+$")
PIN_NAMES = {
    "head_sha",
    "test_bundle_sha256",
    "mlx_metallib_sha256",
    "weights_sha256",
    "model_revision",
}


def registry_path(base_dir: Path) -> Path:
    return base_dir / REGISTRY_FILE


def load_registry(base_dir: Path) -> dict[str, Any]:
    registry = read_json(registry_path(base_dir))
    validate_registry(registry)
    return registry


def validate_registry(registry: Any) -> None:
    require(isinstance(registry, dict), "registry must be an object")
    require(registry.get("schema_version") == SCHEMA_VERSION, "registry schema_version must be 1")
    require(registry.get("unit") == UNIT, f"registry unit must be {UNIT}")
    require(isinstance(registry.get("title"), str) and registry["title"].strip(), "registry title required")
    require(isinstance(registry.get("base_branch"), str) and registry["base_branch"].strip(), "base_branch required")
    require(is_hex40(registry.get("base_sha")), "registry base_sha must be a 40-hex commit")
    require(registry.get("receipt_schema_version") == SCHEMA_VERSION, "receipt_schema_version must be 1")
    require(isinstance(registry.get("qualification_target"), str) and registry["qualification_target"].strip(),
            "qualification_target required")

    impact = registry.get("runtime_impact")
    require(isinstance(impact, dict), "runtime_impact must be an object")
    require(impact.get("runtime_code_changed") is False, "harness registry must declare runtime_code_changed false")
    require(isinstance(impact.get("summary"), str) and impact["summary"].strip(), "runtime_impact summary required")
    require(isinstance(impact.get("rollback"), str) and impact["rollback"].strip(), "runtime_impact rollback required")

    policy = registry.get("lane_policy")
    require(isinstance(policy, dict), "lane_policy must be an object")
    for key in ("require_assignment", "require_clean_worktree", "require_no_provider_services"):
        require(policy.get(key) is True, f"lane_policy.{key} must be true")
    for key in ("load_per_core_limit",):
        require(isinstance(policy.get(key), (int, float)) and policy[key] > 0, f"lane_policy.{key} must be positive")
    for key in ("suite_timeout_seconds", "build_timeout_seconds"):
        require(isinstance(policy.get(key), int) and policy[key] > 0, f"lane_policy.{key} must be a positive int")

    scenarios = registry.get("required_scenarios")
    require(isinstance(scenarios, list) and scenarios and len(scenarios) == len(set(scenarios)),
            "required_scenarios must be a non-empty unique list")
    require(all(isinstance(item, str) and item for item in scenarios), "required_scenarios items must be strings")
    scenario_set = set(scenarios)

    switches = registry.get("switches")
    require(isinstance(switches, list) and switches, "switches must be a non-empty list")
    seen_switches = set()
    for item in switches:
        require(isinstance(item, dict), "switch entry must be an object")
        key = item.get("key")
        require(isinstance(key, str) and SWITCH_KEY.fullmatch(key), f"invalid switch key: {key!r}")
        require(key not in seen_switches, f"duplicate switch key: {key}")
        seen_switches.add(key)
        for field in ("default", "parent_rollback", "purpose"):
            require(isinstance(item.get(field), str) and item[field].strip(), f"switch {key}: missing {field}")
        require(isinstance(item.get("identity_impact"), bool), f"switch {key}: identity_impact must be bool")

    audit_paths = registry.get("switch_audit_paths")
    require(isinstance(audit_paths, list) and audit_paths, "switch_audit_paths must be a non-empty list")
    for value in audit_paths:
        clean_relative_path(value, "switch_audit_paths")

    harness_paths = registry.get("harness_paths")
    require(isinstance(harness_paths, list) and harness_paths, "harness_paths must be a non-empty list")
    for value in harness_paths:
        clean_relative_path(value, "harness_paths")

    cells = registry.get("cells")
    require(isinstance(cells, list) and cells, "cells must be a non-empty list")
    seen_cells = set()
    by_id: dict[str, dict[str, Any]] = {}
    for cell in cells:
        require(isinstance(cell, dict), "cell must be an object")
        cell_id = cell.get("id")
        require(isinstance(cell_id, str) and cell_id and cell_id not in seen_cells, f"invalid or duplicate cell id {cell_id!r}")
        seen_cells.add(cell_id)
        by_id[cell_id] = cell
        require(isinstance(cell.get("description"), str) and cell["description"].strip(), f"{cell_id}: description required")
        requirement = cell.get("requirement")
        require(requirement in ("offline", "lane"), f"{cell_id}: requirement must be offline or lane")
        kind = cell.get("kind")
        require(kind in ("offline", "suite", "driver"), f"{cell_id}: invalid kind {kind!r}")
        cell_scenarios = cell.get("scenarios")
        require(isinstance(cell_scenarios, list) and cell_scenarios and len(cell_scenarios) == len(set(cell_scenarios)),
                f"{cell_id}: scenarios must be a non-empty unique list")
        for scenario in cell_scenarios:
            require(scenario in scenario_set, f"{cell_id}: unknown scenario {scenario!r}")
        if kind == "offline":
            require(requirement == "offline", f"{cell_id}: offline cell must have requirement offline")
            require(cell.get("check") in CHECK_NAMES, f"{cell_id}: unknown offline check {cell.get('check')!r}")
        else:
            require(requirement == "lane", f"{cell_id}: {kind} cell must have requirement lane")
            require(isinstance(cell.get("gpu"), bool), f"{cell_id}: gpu must be bool")
            scope = cell.get("hardware_scope")
            require(scope in ("any-apple-silicon", "m5"), f"{cell_id}: invalid hardware_scope {scope!r}")
            pins = cell.get("required_pins")
            require(isinstance(pins, list) and pins and all(pin in PIN_NAMES for pin in pins),
                    f"{cell_id}: required_pins must be non-empty known pin names")
            if kind == "suite":
                filters = cell.get("filters")
                require(isinstance(filters, list) and filters and all(isinstance(f, str) and f.strip() for f in filters),
                        f"{cell_id}: filters required")
                files = cell.get("files")
                require(isinstance(files, list) and files, f"{cell_id}: files required")
                for value in files:
                    clean_relative_path(value, f"{cell_id}.files")
                require(isinstance(cell.get("expected_min_tests", 1), int) and cell.get("expected_min_tests", 1) >= 1,
                        f"{cell_id}: expected_min_tests must be >= 1")
                env = cell.get("env", {})
                require(isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()),
                        f"{cell_id}: env must map strings to strings")
            else:
                require(isinstance(cell.get("blocker"), str) and cell["blocker"].strip(), f"{cell_id}: driver needs blocker")
                require(isinstance(cell.get("measurement"), str) and cell["measurement"].strip(),
                        f"{cell_id}: driver needs measurement")

    coverage = {scenario: 0 for scenario in scenarios}
    for cell in cells:
        for scenario in cell["scenarios"]:
            coverage[scenario] += 1
    missing = [scenario for scenario, count in coverage.items() if count == 0]
    require(not missing, f"required scenarios with no cell: {missing}")

    measurements = registry.get("measurements")
    require(isinstance(measurements, list) and measurements, "measurements must be a non-empty list")
    seen_measurements = set()
    for measurement in measurements:
        require(isinstance(measurement, dict), "measurement entry must be an object")
        name = measurement.get("name")
        require(isinstance(name, str) and name and name not in seen_measurements, f"invalid measurement name {name!r}")
        seen_measurements.add(name)
        sources = measurement.get("source_cells")
        require(isinstance(sources, list) and sources and all(item in by_id for item in sources),
                f"measurement {name}: source_cells must name registry cells")
        if "unit" in measurement:
            require(isinstance(measurement["unit"], str) and measurement["unit"].strip(),
                    f"measurement {name}: unit must be a string")


def validate_suite_files(registry: dict[str, Any], repo: Path) -> list[str]:
    errors: list[str] = []
    for cell in registry["cells"]:
        if cell["kind"] != "suite":
            continue
        texts = []
        for relative in cell["files"]:
            path = repo / relative
            if not path.is_file():
                errors.append(f"{cell['id']}: missing test file {relative}")
                continue
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
        joined = "\n".join(texts)
        for token in cell["filters"]:
            for part in token.split("|"):
                cleaned = part.strip().lstrip("^")
                if not cleaned:
                    errors.append(f"{cell['id']}: empty filter alternative in {token!r}")
                    continue
                # A filter can be Suite.method, Suite, or a prefix expression.
                base = re.split(r"[./]", cleaned)[0]
                if not re.search(rf"\b(?:final\s+class|class|struct|enum|actor)\s+{re.escape(base)}\b", joined):
                    errors.append(f"{cell['id']}: suite/type {base!r} not found in listed files")
                if "." in cleaned:
                    method = cleaned.split(".", 1)[1]
                    if method and not re.search(rf"\bfunc\s+{re.escape(method)}\b|@Test[^\n]*{re.escape(method)}", joined):
                        errors.append(f"{cell['id']}: method {method!r} not found in listed files")
    return errors
