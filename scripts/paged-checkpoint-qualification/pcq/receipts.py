"""Receipt schema, template, fail-closed validation and summary rendering."""

from __future__ import annotations

from typing import Any

from .common import (
    RECEIPT_KIND,
    SCHEMA_VERSION,
    UNIT,
    ValidationError,
    clean_relative_path,
    is_hex40,
    is_hex64,
    is_int,
    is_number,
    parse_utc,
    reject_placeholders,
    require,
    utc_now,
)
from .registry import PIN_NAMES

TOP_LEVEL = {
    "schema_version", "unit", "kind", "status", "evidence_class", "generated_at",
    "provenance", "pins", "environment", "lane", "rollback", "cells", "measurements",
    "coverage", "summary",
}
PROVENANCE_KEYS = {
    "repo", "base_branch", "base_sha", "head_sha", "head_branch", "git_tree",
    "commits_ahead", "base_is_ancestor", "changed_files", "diff_sha256",
    "worktree_clean", "dirty_paths",
}
PIN_KEYS = {"head_sha", "test_bundle_sha256", "mlx_metallib_sha256", "weights_sha256", "model_revision"}
REQUIRED_ENV = {"MLX_ENABLE_TF32": "0"}


def registry_cells(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {cell["id"]: cell for cell in registry["cells"]}


def unrun_cell(cell: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "id": cell["id"],
        "kind": cell["kind"],
        "requirement": cell["requirement"],
        "scenarios": list(cell["scenarios"]),
        "status": "BLOCKED" if cell["kind"] == "driver" else "UNRUN",
        "reason": reason,
    }


def template_receipt(registry: dict[str, Any]) -> dict[str, Any]:
    cells = []
    for cell in registry["cells"]:
        cells.append({
            "id": cell["id"], "kind": cell["kind"], "requirement": cell["requirement"],
            "scenarios": list(cell["scenarios"]), "status": "UNRUN",
            "reason": "<fill with executed check result or exact unrun/blocker reason>",
        })
    measurements = {}
    for item in registry["measurements"]:
        entry = {
            "status": "UNRUN", "evidence_class": "none",
            "source_cells": list(item["source_cells"]), "value": None,
            "reason": "<derived from source cells>",
        }
        if "unit" in item:
            entry["unit"] = item["unit"]
        measurements[item["name"]] = entry
    return {
        "template": True,
        "schema_version": SCHEMA_VERSION,
        "unit": UNIT,
        "kind": RECEIPT_KIND,
        "status": "UNRUN",
        "evidence_class": "none",
        "generated_at": "<YYYY-MM-DDTHH:MM:SSZ>",
        "provenance": {
            "repo": "Layr-Labs/mlx-swift-lm",
            "base_branch": registry["base_branch"],
            "base_sha": "<40-hex base commit>",
            "head_sha": "<40-hex head commit>",
            "head_branch": "<branch or (detached)>",
            "git_tree": "<40-hex tree object>",
            "commits_ahead": "<integer>",
            "base_is_ancestor": True,
            "changed_files": ["<repo-relative path>"],
            "diff_sha256": "<64-hex diff sha256>",
            "worktree_clean": True,
            "dirty_paths": [],
        },
        "pins": {
            "head_sha": "<40-hex head commit>",
            "test_bundle_sha256": "<64-hex or null when no lane suite ran>",
            "mlx_metallib_sha256": "<64-hex or null when no lane suite ran>",
            "weights_sha256": "<64-hex or null when no model weights ran>",
            "model_revision": "<model revision or null when no model weights ran>",
        },
        "environment": {
            "captured_at": "<YYYY-MM-DDTHH:MM:SSZ>",
            "chip": "<Apple chip>",
            "cpu_cores": "<integer>",
            "memory_bytes": "<integer>",
            "os": "<os>",
            "system": "<Darwin>",
            "machine": "<arm64>",
            "python": "<version>",
            "load_1": "<float>",
            "load_5": "<float>",
            "load_15": "<float>",
            "load_per_core": "<float>",
            "provider_services": ["<service record or empty>"],
        },
        "lane": {
            "assigned": False,
            "lane_id": None,
            "authorization": None,
            "doctor": {"ok": False, "failures": ["<lane not assigned>"]},
        },
        "rollback": {
            "runtime_code_changed": False,
            "default_off": True,
            "summary": registry["runtime_impact"]["summary"],
            "rollback": registry["runtime_impact"]["rollback"],
            "switches": registry["switches"],
        },
        "cells": cells,
        "measurements": measurements,
        "coverage": {
            "cells_total": len(registry["cells"]),
            "offline_cells": sum(1 for c in registry["cells"] if c["kind"] == "offline"),
            "suite_cells": sum(1 for c in registry["cells"] if c["kind"] == "suite"),
            "driver_cells": sum(1 for c in registry["cells"] if c["kind"] == "driver"),
            "passed": 0,
            "failed": 0,
            "unrun": len(registry["cells"]),
            "blocked": 0,
            "scenarios": {},
        },
        "summary": {
            "status": "UNRUN",
            "offline_passed": 0,
            "offline_failed": 0,
            "lane_passed": 0,
            "lane_failed": 0,
            "lane_unrun": len(registry["cells"]) - sum(1 for c in registry["cells"] if c["kind"] == "offline"),
            "lane_blocked": 0,
            "blockers": ["<driver/blocker reasons>"],
        },
    }


def derive_measurement(metadata: dict[str, Any], cells_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    source_ids = list(metadata["source_cells"])
    statuses = [cells_by_id[cell_id]["status"] for cell_id in source_ids]
    reasons: list[str] = []
    if any(status == "FAIL" for status in statuses):
        status = "FAIL"
        reason = "source cell failed: " + ", ".join(
            cell_id for cell_id in source_ids if cells_by_id[cell_id]["status"] == "FAIL")
    elif all(status == "PASS" for status in statuses):
        status = "PASS"
        reason = "all source cells passed"
    elif any(status == "UNRUN" for status in statuses):
        status = "UNRUN"
        for cell_id in source_ids:
            cell = cells_by_id[cell_id]
            if cell["status"] != "PASS" and cell["reason"] not in reasons:
                reasons.append(cell["reason"])
        reason = " | ".join(reasons)
    else:
        status = "BLOCKED"
        for cell_id in source_ids:
            cell = cells_by_id[cell_id]
            if cell["status"] != "PASS" and cell["reason"] not in reasons:
                reasons.append(cell["reason"])
        reason = " | ".join(reasons)
    if status == "PASS":
        offline_only = all(cells_by_id[cell_id]["requirement"] == "offline" for cell_id in source_ids)
        evidence_class = "offline" if offline_only else "lane"
    else:
        evidence_class = "none"
    entry: dict[str, Any] = {
        "status": status, "evidence_class": evidence_class,
        "source_cells": source_ids, "value": None, "reason": reason,
    }
    if "unit" in metadata:
        entry["unit"] = metadata["unit"]
    return entry


def build_coverage(registry: dict[str, Any], cells: list[dict[str, Any]]) -> dict[str, Any]:
    cells_by_id = {cell["id"]: cell for cell in cells}
    scenario_stats: dict[str, dict[str, int]] = {}
    for cell in registry["cells"]:
        receipt_cell = cells_by_id[cell["id"]]
        for scenario in cell["scenarios"]:
            stats = scenario_stats.setdefault(
                scenario, {"cells": 0, "passed": 0, "failed": 0, "unrun": 0, "blocked": 0})
            stats["cells"] += 1
            key = {"PASS": "passed", "FAIL": "failed", "UNRUN": "unrun", "BLOCKED": "blocked"}[receipt_cell["status"]]
            stats[key] += 1
    return {
        "cells_total": len(cells),
        "offline_cells": sum(1 for c in registry["cells"] if c["kind"] == "offline"),
        "suite_cells": sum(1 for c in registry["cells"] if c["kind"] == "suite"),
        "driver_cells": sum(1 for c in registry["cells"] if c["kind"] == "driver"),
        "passed": sum(1 for cell in cells if cell["status"] == "PASS"),
        "failed": sum(1 for cell in cells if cell["status"] == "FAIL"),
        "unrun": sum(1 for cell in cells if cell["status"] == "UNRUN"),
        "blocked": sum(1 for cell in cells if cell["status"] == "BLOCKED"),
        "scenarios": scenario_stats,
    }


def build_receipt(
    registry: dict[str, Any], provenance: dict[str, Any], pins: dict[str, Any],
    environment: dict[str, Any], lane: dict[str, Any], cells: list[dict[str, Any]],
    generated_at: str | None = None,
) -> dict[str, Any]:
    cells_by_id = {cell["id"]: cell for cell in cells}
    measurements = {}
    for item in registry["measurements"]:
        measurements[item["name"]] = derive_measurement(item, cells_by_id)
    coverage = build_coverage(registry, cells)
    if coverage["failed"]:
        overall = "FAIL"
    elif coverage["passed"] == coverage["cells_total"]:
        overall = "PASS"
    elif coverage["passed"]:
        overall = "PARTIAL"
    else:
        overall = "UNRUN"
    lane_cells = [cells_by_id[c["id"]] for c in registry["cells"] if c["requirement"] == "lane"]
    lane_passed = [c for c in lane_cells if c["status"] == "PASS"]
    blockers: list[str] = []
    for cell in lane_cells:
        if cell["status"] in ("BLOCKED", "UNRUN") and cell["reason"] not in blockers:
            blockers.append(cell["reason"])
    if lane_passed:
        chip = str(environment.get("chip", ""))
        evidence_class = "m5" if chip.startswith("Apple M5") else "lab-apple-silicon"
    elif coverage["passed"]:
        evidence_class = "offline"
    else:
        evidence_class = "none"
    summary = {
        "status": overall,
        "offline_passed": sum(1 for c in cells if c["requirement"] == "offline" and c["status"] == "PASS"),
        "offline_failed": sum(1 for c in cells if c["requirement"] == "offline" and c["status"] == "FAIL"),
        "lane_passed": len(lane_passed),
        "lane_failed": sum(1 for c in lane_cells if c["status"] == "FAIL"),
        "lane_unrun": sum(1 for c in lane_cells if c["status"] == "UNRUN"),
        "lane_blocked": sum(1 for c in lane_cells if c["status"] == "BLOCKED"),
        "blockers": blockers,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "unit": UNIT,
        "kind": RECEIPT_KIND,
        "status": overall,
        "evidence_class": evidence_class,
        "generated_at": generated_at or utc_now(),
        "provenance": provenance,
        "pins": pins,
        "environment": environment,
        "lane": lane,
        "rollback": {
            "runtime_code_changed": False,
            "default_off": True,
            "summary": registry["runtime_impact"]["summary"],
            "rollback": registry["runtime_impact"]["rollback"],
            "switches": registry["switches"],
        },
        "cells": cells,
        "measurements": measurements,
        "coverage": coverage,
        "summary": summary,
    }


def _validate_provenance(provenance: Any, registry: dict[str, Any], template: bool) -> None:
    require(isinstance(provenance, dict), "provenance must be an object")
    require(set(provenance) == PROVENANCE_KEYS,
            f"provenance keys mismatch: {sorted(set(provenance) ^ PROVENANCE_KEYS)}")
    if template:
        return
    require(provenance["repo"] == "Layr-Labs/mlx-swift-lm", "unexpected repo")
    require(provenance["base_branch"] == registry["base_branch"], "base_branch differs from registry")
    require(provenance["base_sha"] == registry["base_sha"], "base_sha differs from registry pin")
    require(is_hex40(provenance["head_sha"]), "head_sha must be 40-hex")
    require(isinstance(provenance["head_branch"], str) and provenance["head_branch"].strip(), "head_branch required")
    require(is_hex40(provenance["git_tree"]), "git_tree must be 40-hex")
    require(is_int(provenance["commits_ahead"]) and provenance["commits_ahead"] >= 0, "commits_ahead invalid")
    require(provenance["base_is_ancestor"] is True, "base must be an ancestor of HEAD")
    require(isinstance(provenance["changed_files"], list), "changed_files must be a list")
    for value in provenance["changed_files"]:
        clean_relative_path(value, "provenance.changed_files")
    require(provenance["changed_files"] == sorted(set(provenance["changed_files"])),
            "changed_files must be sorted unique")
    require(is_hex64(provenance["diff_sha256"]), "diff_sha256 must be 64-hex")
    require(isinstance(provenance["worktree_clean"], bool), "worktree_clean must be bool")
    require(isinstance(provenance["dirty_paths"], list), "dirty_paths must be a list")
    for value in provenance["dirty_paths"]:
        clean_relative_path(value, "provenance.dirty_paths")


def _validate_pins(pins: Any, provenance: dict[str, Any], template: bool) -> None:
    require(isinstance(pins, dict), "pins must be an object")
    require(set(pins) == PIN_KEYS, f"pins keys mismatch: {sorted(set(pins) ^ PIN_KEYS)}")
    if template:
        return
    require(is_hex40(pins["head_sha"]) and pins["head_sha"] == provenance["head_sha"],
            "pins.head_sha must equal provenance.head_sha")
    for key in ("test_bundle_sha256", "mlx_metallib_sha256", "weights_sha256"):
        require(pins[key] is None or is_hex64(pins[key]), f"pins.{key} must be 64-hex or null")
    revision = pins["model_revision"]
    require(revision is None or (isinstance(revision, str) and revision.strip() and len(revision) <= 512),
            "pins.model_revision must be a non-empty string or null")


def _validate_environment(environment: Any, template: bool) -> None:
    require(isinstance(environment, dict), "environment must be an object")
    keys = {"captured_at", "chip", "cpu_cores", "memory_bytes", "os", "system", "machine", "python",
            "load_1", "load_5", "load_15", "load_per_core", "provider_services"}
    require(set(environment) == keys, f"environment keys mismatch: {sorted(set(environment) ^ keys)}")
    if template:
        return
    parse_utc(environment["captured_at"])
    require(isinstance(environment["chip"], str) and environment["chip"].strip(), "environment.chip required")
    require(is_int(environment["cpu_cores"]) and environment["cpu_cores"] > 0, "environment.cpu_cores invalid")
    require(environment["memory_bytes"] is None or
            (is_int(environment["memory_bytes"]) and environment["memory_bytes"] > 0),
            "environment.memory_bytes invalid")
    for key in ("os", "system", "machine", "python"):
        require(isinstance(environment[key], str) and environment[key].strip(), f"environment.{key} required")
    for key in ("load_1", "load_5", "load_15", "load_per_core"):
        require(is_number(environment[key]) and environment[key] >= 0, f"environment.{key} invalid")
    require(isinstance(environment["provider_services"], list),
            "environment.provider_services must be a list")
    for item in environment["provider_services"]:
        require(isinstance(item, dict) and is_int(item.get("pid")) and isinstance(item.get("name"), str),
                "provider service record must carry pid and name")


def _validate_lane(lane: Any, receipt: dict[str, Any], registry: dict[str, Any], template: bool) -> None:
    require(isinstance(lane, dict), "lane must be an object")
    require({"assigned", "lane_id", "authorization", "doctor"} <= set(lane), "lane keys missing")
    if template:
        return
    require(isinstance(lane["assigned"], bool), "lane.assigned must be bool")
    doctor = lane["doctor"]
    require(isinstance(doctor, dict) and isinstance(doctor.get("ok"), bool) and
            isinstance(doctor.get("failures"), list), "lane.doctor must carry ok and failures")
    require(all(isinstance(item, str) for item in doctor["failures"]), "lane.doctor.failures must be strings")
    lane_cells = [cell for cell in receipt["cells"] if cell["requirement"] == "lane"]
    if any(cell["status"] in ("PASS", "FAIL") for cell in lane_cells):
        require(lane["assigned"] is True, "executed lane cells require an assigned lane")
        require(isinstance(lane["lane_id"], str) and lane["lane_id"].strip(),
                "executed lane cells require lane_id")
        authorization = lane["authorization"]
        require(isinstance(authorization, dict), "executed lane cells require lane authorization")
        require(isinstance(authorization.get("authorized_by"), str) and authorization["authorized_by"].strip(),
                "lane authorization needs authorized_by")
        parse_utc(authorization.get("expires_at"))
        if "unit" in authorization:
            require(authorization["unit"] == UNIT, "lane authorization unit mismatch")
        if "lane_id" in authorization:
            require(authorization["lane_id"] == lane["lane_id"], "lane authorization lane_id mismatch")
        require(doctor["ok"] is True, "lane doctor must pass for executed lane cells")
        require(doctor["failures"] == [], "lane doctor with failures cannot back executed lane cells")
        require(receipt["provenance"]["worktree_clean"] is True, "lane run requires a clean worktree")


def _validate_offline_cell(cell: Any, registry_cell: dict[str, Any], template: bool) -> None:
    require(isinstance(cell, dict), "cell must be an object")
    base_keys = {"id", "kind", "requirement", "scenarios", "status", "reason"}
    if template:
        require(set(cell) == base_keys, f"{cell.get('id')}: template cell keys mismatch")
        return
    require(cell["status"] in ("PASS", "FAIL"),
            f"{cell['id']}: offline cell must be PASS or FAIL in a real receipt")
    require(isinstance(cell["reason"], str) and cell["reason"].strip(), f"{cell['id']}: reason required")
    require(set(cell) == base_keys | {"details"}, f"{cell['id']}: offline cell keys mismatch")
    require(isinstance(cell["details"], dict), f"{cell['id']}: details must be an object")


def _validate_suite_cell(cell: Any, registry_cell: dict[str, Any], receipt: dict[str, Any], registry: dict[str, Any], template: bool) -> None:
    base_keys = {"id", "kind", "requirement", "scenarios", "status", "reason"}
    if template:
        require(isinstance(cell, dict) and set(cell) == base_keys, f"{cell.get('id')}: template cell keys mismatch")
        return
    status = cell["status"]
    require(status in ("PASS", "FAIL", "UNRUN", "BLOCKED"), f"{cell['id']}: invalid suite status")
    require(isinstance(cell["reason"], str) and cell["reason"].strip(), f"{cell['id']}: reason required")
    if status in ("UNRUN", "BLOCKED"):
        require(set(cell) == base_keys, f"{cell['id']}: unrun suite cell must carry only summary fields")
        require(status == "UNRUN", f"{cell['id']}: suite cells cannot be BLOCKED")
        return
    required = base_keys | {
        "command", "env", "exit_code", "duration_ms", "tests", "log_sha256", "log_tail",
        "hardware_scope", "required_pins",
    }
    require(set(cell) == required, f"{cell['id']}: suite cell keys mismatch: {sorted(set(cell) ^ required)}")
    require(isinstance(cell["command"], list) and all(isinstance(item, str) for item in cell["command"]),
            f"{cell['id']}: command must be a string list")
    command = cell["command"]
    for token in ("swift", "test", "--build-system", "native", "--skip-build", "--no-parallel", "--filter"):
        require(token in command, f"{cell['id']}: command missing required token {token!r}")
    require(isinstance(cell["env"], dict) and
            all(isinstance(k, str) and isinstance(v, str) for k, v in cell["env"].items()),
            f"{cell['id']}: env must map strings to strings")
    for key, value in REQUIRED_ENV.items():
        require(cell["env"].get(key) == value, f"{cell['id']}: env must pin {key}={value}")
    if registry_cell.get("gpu", False):
        require(cell["env"].get("DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST") == "1",
                f"{cell['id']}: GPU suite must pin DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1")
    require(is_int(cell["exit_code"]), f"{cell['id']}: exit_code must be an integer")
    require(is_int(cell["duration_ms"]) and cell["duration_ms"] >= 0, f"{cell['id']}: duration_ms invalid")
    tests = cell["tests"]
    require(isinstance(tests, dict), f"{cell['id']}: tests must be an object")
    require(set(tests) == {"executed", "passed", "failed", "skipped", "unexpected_failures"},
            f"{cell['id']}: tests keys mismatch")
    for key, value in tests.items():
        require(is_int(value) and value >= 0, f"{cell['id']}: tests.{key} invalid")
    require(tests["passed"] + tests["failed"] + tests["skipped"] == tests["executed"],
            f"{cell['id']}: test counts do not add up")
    require(is_hex64(cell["log_sha256"]), f"{cell['id']}: log_sha256 must be 64-hex for executed cells")
    require(isinstance(cell["log_tail"], str), f"{cell['id']}: log_tail must be a string")
    require(cell["hardware_scope"] == registry_cell["hardware_scope"], f"{cell['id']}: hardware_scope changed")
    require(cell["required_pins"] == registry_cell["required_pins"], f"{cell['id']}: required_pins changed")
    expected_min = int(registry_cell.get("expected_min_tests", 1))
    pass_conditions = (
        cell["exit_code"] == 0 and tests["executed"] >= expected_min and
        tests["failed"] == 0 and tests["skipped"] == 0
    )
    if status == "PASS":
        require(pass_conditions, f"{cell['id']}: PASS requires exit 0, enough tests and zero failures/skips")
        require(receipt["lane"]["assigned"] is True, f"{cell['id']}: lane PASS without assigned lane")
        require(receipt["provenance"]["worktree_clean"] is True, f"{cell['id']}: lane PASS with dirty worktree")
        pins = receipt["pins"]
        for pin in registry_cell["required_pins"]:
            value = pins.get(pin)
            if pin == "head_sha":
                require(is_hex40(value), f"{cell['id']}: missing pin {pin}")
            elif pin in ("test_bundle_sha256", "mlx_metallib_sha256", "weights_sha256"):
                require(is_hex64(value), f"{cell['id']}: missing pin {pin}")
            else:
                require(isinstance(value, str) and value.strip(), f"{cell['id']}: missing pin {pin}")
        chip = str(receipt["environment"]["chip"])
        require("apple" in chip.lower(), f"{cell['id']}: lane PASS requires Apple Silicon chip")
        if cell["hardware_scope"] == "m5":
            require(chip.startswith("Apple M5"), f"{cell['id']}: M5 scope requires Apple M5 hardware, got {chip!r}")
        require(receipt["environment"].get("system") == "Darwin" and receipt["environment"].get("machine") == "arm64",
                f"{cell['id']}: lane PASS requires macOS arm64")
        require(not receipt["environment"].get("provider_services", []),
                f"{cell['id']}: lane PASS with a provider service running")
        limit = receipt["lane"]["doctor"].get("load_per_core_limit", registry.get("lane_policy", {}).get("load_per_core_limit", 1.0))
        require(is_number(limit) and limit > 0, f"{cell['id']}: invalid lane load limit")
        require(receipt["environment"]["load_per_core"] <= limit,
                f"{cell['id']}: lane PASS over load limit")
    else:
        require(not pass_conditions, f"{cell['id']}: FAIL cell satisfies all pass conditions")


def _validate_driver_cell(cell: Any, registry_cell: dict[str, Any], template: bool) -> None:
    base_keys = {"id", "kind", "requirement", "scenarios", "status", "reason"}
    require(isinstance(cell, dict), "cell must be an object")
    if template:
        require(set(cell) == base_keys, f"{cell.get('id')}: template cell keys mismatch")
        return
    require(set(cell) == base_keys, f"{cell['id']}: driver cell keys mismatch")
    require(cell["status"] in ("BLOCKED", "UNRUN"), f"{cell['id']}: driver cell cannot claim executed evidence")
    require(cell["reason"] == registry_cell["blocker"], f"{cell['id']}: driver reason must match registry blocker")


def _validate_cells(receipt: dict[str, Any], registry: dict[str, Any], template: bool) -> None:
    cells = receipt["cells"]
    require(isinstance(cells, list) and len(cells) == len(registry["cells"]),
            "cells must cover every registry cell")
    expected_by_id = registry_cells(registry)
    seen = set()
    for cell in cells:
        require(isinstance(cell, dict), "cell must be an object")
        cell_id = cell.get("id")
        require(cell_id in expected_by_id and cell_id not in seen, f"unknown or duplicate cell id {cell_id!r}")
        seen.add(cell_id)
        expected = expected_by_id[cell_id]
        require(cell.get("kind") == expected["kind"], f"{cell_id}: kind mismatch")
        require(cell.get("requirement") == expected["requirement"], f"{cell_id}: requirement mismatch")
        require(cell.get("scenarios") == expected["scenarios"], f"{cell_id}: scenarios mismatch")
        if expected["kind"] == "offline":
            _validate_offline_cell(cell, expected, template)
        elif expected["kind"] == "suite":
            _validate_suite_cell(cell, expected, receipt, registry, template)
        else:
            _validate_driver_cell(cell, expected, template)
    require(seen == set(expected_by_id), "cells do not match registry ids")


def _validate_measurements(receipt: dict[str, Any], registry: dict[str, Any], template: bool) -> None:
    measurements = receipt["measurements"]
    expected = {item["name"]: item for item in registry["measurements"]}
    require(isinstance(measurements, dict) and set(measurements) == set(expected),
            "measurement keys do not match registry")
    cells_by_id = {cell["id"]: cell for cell in receipt["cells"]}
    for name, metadata in expected.items():
        entry = measurements[name]
        require(isinstance(entry, dict), f"measurement {name}: must be an object")
        required = {"status", "evidence_class", "source_cells", "value", "reason"}
        if "unit" in metadata:
            required.add("unit")
        require(set(entry) == required, f"measurement {name}: keys mismatch")
        if template:
            require(entry["status"] == "UNRUN", f"measurement {name}: template must be UNRUN")
            continue
        derived = derive_measurement(metadata, cells_by_id)
        require(entry["source_cells"] == metadata["source_cells"], f"measurement {name}: source_cells changed")
        if "unit" in metadata:
            require(entry.get("unit") == metadata["unit"], f"measurement {name}: unit changed")
        require(entry["status"] == derived["status"],
                f"measurement {name}: status {entry['status']} != derived {derived['status']}")
        require(entry["evidence_class"] == derived["evidence_class"], f"measurement {name}: evidence_class mismatch")
        require(entry["reason"] == derived["reason"], f"measurement {name}: reason mismatch")
        if entry["status"] == "PASS" and "unit" in metadata:
            require(is_number(entry["value"]) and entry["value"] >= 0,
                    f"measurement {name}: PASS needs numeric value")
        else:
            require(entry["value"] is None, f"measurement {name}: value must be null when not measured")


def validate_receipt(receipt: Any, registry: dict[str, Any], template: bool = False) -> None:
    require(isinstance(receipt, dict), "receipt must be an object")
    if template:
        require(receipt.get("template") is True, "template validation requires template: true")
        require(set(receipt) == TOP_LEVEL | {"template"}, "template top-level keys mismatch")
    else:
        require(receipt.get("template") is not True, "a template is not evidence; run the harness first")
        require(set(receipt) == TOP_LEVEL, f"receipt top-level keys mismatch: {sorted(set(receipt) ^ TOP_LEVEL)}")
    if template:
        _validate_provenance(receipt["provenance"], registry, template=True)
        _validate_pins(receipt["pins"], receipt["provenance"], template=True)
        _validate_environment(receipt["environment"], template=True)
        _validate_lane(receipt["lane"], receipt, registry, template=True)
        _validate_cells(receipt, registry, template=True)
        _validate_measurements(receipt, registry, template=True)
        require(receipt["status"] == "UNRUN", "template status must be UNRUN")
        return
    reject_placeholders(receipt)
    require(receipt["schema_version"] == SCHEMA_VERSION, "schema_version must be 1")
    require(receipt["unit"] == UNIT, f"unit must be {UNIT}")
    require(receipt["kind"] == RECEIPT_KIND, "receipt kind mismatch")
    parse_utc(receipt["generated_at"])
    _validate_provenance(receipt["provenance"], registry, template=False)
    _validate_pins(receipt["pins"], receipt["provenance"], template=False)
    _validate_environment(receipt["environment"], template=False)
    _validate_lane(receipt["lane"], receipt, registry, template=False)
    _validate_cells(receipt, registry, template=False)
    rollback = receipt["rollback"]
    require(isinstance(rollback, dict), "rollback must be an object")
    require(rollback.get("runtime_code_changed") is registry["runtime_impact"]["runtime_code_changed"],
            "rollback.runtime_code_changed mismatch")
    require(rollback.get("default_off") is True, "rollback.default_off must be true")
    require(rollback.get("summary") == registry["runtime_impact"]["summary"], "rollback.summary mismatch")
    require(rollback.get("rollback") == registry["runtime_impact"]["rollback"], "rollback.rollback mismatch")
    require(rollback.get("switches") == registry["switches"], "rollback.switches mismatch")
    _validate_measurements(receipt, registry, template=False)
    coverage = build_coverage(registry, receipt["cells"])
    require(receipt["coverage"] == coverage, "coverage does not match recomputed cells")
    expected = build_receipt(
        registry, receipt["provenance"], receipt["pins"], receipt["environment"],
        receipt["lane"], receipt["cells"], generated_at=receipt["generated_at"])
    require(receipt["summary"] == expected["summary"], "summary does not match recomputed cells")
    require(receipt["status"] == expected["summary"]["status"], "overall status does not match cells")
    require(receipt["evidence_class"] == expected["evidence_class"], "evidence_class does not match cells/environment")


def render_summary(receipt: dict[str, Any], registry: dict[str, Any]) -> str:
    cells_by_id = {cell["id"]: cell for cell in receipt["cells"]}
    lines = [
        f"# {registry['title']} receipt ({receipt['unit']})",
        "",
        f"- Status: **{receipt['status']}**",
        f"- Evidence class: **{receipt['evidence_class']}**",
        f"- Base: {receipt['provenance']['base_branch']} @ {receipt['provenance']['base_sha']}",
        f"- Head: {receipt['provenance']['head_branch']} @ {receipt['provenance']['head_sha']}",
        f"- Worktree clean: {str(receipt['provenance']['worktree_clean']).lower()}",
        f"- Host: {receipt['environment']['chip']} / {receipt['environment']['os']} / {receipt['environment']['cpu_cores']} cores",
        f"- Lane assigned: {str(receipt['lane']['assigned']).lower()}" +
        (f" ({receipt['lane']['lane_id']})" if receipt["lane"].get("lane_id") else ""),
        f"- Offline checks: {receipt['summary']['offline_passed']} pass / {receipt['summary']['offline_failed']} fail",
        f"- Lane cells: {receipt['summary']['lane_passed']} pass / {receipt['summary']['lane_failed']} fail / "
        f"{receipt['summary']['lane_unrun']} unrun / {receipt['summary']['lane_blocked']} blocked",
        "",
        "## Cells",
        "",
        "| Cell | Requirement | Kind | Status | Reason |",
        "|---|---|---|---|---|",
    ]
    for cell in registry["cells"]:
        result = cells_by_id[cell["id"]]
        reason = str(result["reason"]).replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {cell['id']} | {cell['requirement']} | {cell['kind']} | {result['status']} | {reason[:180]} |")
    lines.extend([
        "",
        "## Measurements",
        "",
        "| Measurement | Status | Evidence class | Source cells | Reason |",
        "|---|---|---|---|---|",
    ])
    for name, entry in receipt["measurements"].items():
        value = "" if entry["value"] is None else f" value={entry['value']}"
        lines.append(
            f"| {name}{value} | {entry['status']} | {entry['evidence_class']} | "
            f"{', '.join(entry['source_cells'])} | {str(entry['reason'])[:180]} |")
    lines.extend(["", "## Rollback", "", f"- {receipt['rollback']['summary']}", f"- {receipt['rollback']['rollback']}",
                  "", "Audited checkpoint switches:", ""])
    for switch in receipt["rollback"]["switches"]:
        lines.append(f"- {switch['key']} — default: {switch['default']}; rollback: {switch['parent_rollback']}")
    blockers = receipt["summary"]["blockers"]
    if blockers:
        lines.extend(["", "## Unrun / blockers", ""])
        for blocker in blockers:
            lines.append(f"- {blocker}")
    return "\n".join(lines) + "\n"
