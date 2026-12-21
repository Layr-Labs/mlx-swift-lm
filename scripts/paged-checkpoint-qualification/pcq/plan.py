"""Deterministic command plan for paged checkpoint qualification cells."""

from __future__ import annotations

import os
from typing import Any

from .common import ValidationError, environment_without_switches, require

BUILD_COMMAND = [
    "taskpolicy",
    "-b",
    "nice",
    "-n",
    "19",
    "swift",
    "build",
    "--build-system",
    "native",
    "--build-tests",
    "--jobs",
    "4",
    "--disable-automatic-resolution",
]


def filter_expression(cell: dict[str, Any]) -> str:
    filters = cell.get("filters")
    require(isinstance(filters, list) and filters and all(isinstance(f, str) and f.strip() for f in filters),
            f"cell {cell.get('id')}: filters must be a non-empty list of strings")
    return "|".join(filters)


def cell_environment(
    registry: dict[str, Any], cell: dict[str, Any], base_env: dict[str, str] | None = None
) -> dict[str, str]:
    source = dict(os.environ if base_env is None else base_env)
    env = environment_without_switches(registry.get("switches", []), source)
    env["MLX_ENABLE_TF32"] = "0"
    env.pop("DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST", None)
    if cell.get("gpu", True):
        env["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] = "1"
    overrides = cell.get("env", {})
    if not isinstance(overrides, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in overrides.items()):
        raise ValidationError(f"cell {cell.get('id')}: env must map strings to strings")
    env.update(overrides)
    return env


def env_overrides(registry: dict[str, Any], cell: dict[str, Any]) -> dict[str, str]:
    overrides = {"MLX_ENABLE_TF32": "0"}
    if cell.get("gpu", True):
        overrides["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] = "1"
    overrides.update(cell.get("env", {}))
    return overrides


def display_command(argv: list[str], env: dict[str, str]) -> str:
    prefix = " ".join(f"{key}={env[key]}" for key in sorted(env))
    return (prefix + " " if prefix else "") + " ".join(argv)


def suite_command(cell: dict[str, Any]) -> list[str]:
    return [
        "swift",
        "test",
        "--build-system",
        "native",
        "--skip-build",
        "--no-parallel",
        "--filter",
        filter_expression(cell),
    ]


def build_plan(registry: dict[str, Any], repo_path: str) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for cell in registry["cells"]:
        requirement = cell["requirement"]
        kind = cell["kind"]
        entry: dict[str, Any] = {
            "cell_id": cell["id"],
            "kind": kind,
            "requirement": requirement,
            "scenarios": list(cell["scenarios"]),
            "hardware_scope": cell.get("hardware_scope"),
            "description": cell["description"],
        }
        if requirement == "offline":
            entry["check"] = cell["check"]
        elif kind == "suite":
            argv = suite_command(cell)
            env = env_overrides(registry, cell)
            entry["command"] = argv
            entry["env"] = env
            entry["display_command"] = display_command(argv, env)
            entry["clears_switches"] = [item["key"] for item in registry.get("switches", [])]
            entry["timeout_seconds"] = int(cell.get("timeout_seconds", registry["lane_policy"]["suite_timeout_seconds"]))
            entry["required_pins"] = list(cell.get("required_pins", []))
            entry["expected_min_tests"] = int(cell.get("expected_min_tests", 1))
        elif kind == "driver":
            entry["status"] = "BLOCKED"
            entry["blocker"] = cell["blocker"]
            entry["measurement"] = cell["measurement"]
            entry["required_pins"] = list(cell.get("required_pins", []))
        else:
            raise ValidationError(f"cell {cell['id']}: unknown kind {kind!r}")
        cells.append(entry)
    return {
        "schema_version": 1,
        "unit": registry["unit"],
        "base_branch": registry["base_branch"],
        "base_sha": registry.get("base_sha"),
        "repo": repo_path,
        "lane_policy": registry["lane_policy"],
        "build": {
            "required_for": "lane suite cells",
            "command": BUILD_COMMAND,
            "env": {"MLX_ENABLE_TF32": "0"},
            "display_command": display_command(BUILD_COMMAND, {"MLX_ENABLE_TF32": "0"}),
        },
        "cells": cells,
    }
