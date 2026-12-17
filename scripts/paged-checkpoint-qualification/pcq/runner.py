"""Strict test-output parsing and command execution for lane cells."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .common import sha256_bytes, tail_text

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
XCTEST_SUMMARY = re.compile(
    r"Executed (\d+) tests?, with (?:(\d+) tests? skipped and )?(\d+) failures? \((\d+) unexpected\)"
)
XCTEST_CASE = re.compile(
    r"Test Case '-\[([A-Za-z0-9_]+)\.([A-Za-z0-9_]+) ([A-Za-z0-9_]+)\]' (passed|failed|skipped) \(([0-9.]+) seconds\)"
)
SWIFT_TESTING_SUMMARY = re.compile(
    r"Test run with (\d+) tests?(?: in (\d+) suites?)? (passed|failed) after ([0-9.]+) seconds(?: with (\d+) issues?)?"
)
SWIFT_TESTING_SKIP = re.compile(
    r"^\s*[^A-Za-z0-9]*(Test|Suite) .+ skipped[.:]|with [1-9][0-9]* tests? skipped|skipped [1-9][0-9]* tests?",
    re.MULTILINE,
)

Executor = Callable[[list[str], dict[str, str], Path, int, Path], dict[str, Any]]


def parse_test_output(text: str) -> dict[str, Any]:
    clean = ANSI.sub("", text.replace("\r\n", "\n"))
    xctest_summaries = []
    for match in XCTEST_SUMMARY.finditer(clean):
        xctest_summaries.append(
            {
                "executed": int(match.group(1)),
                "skipped": int(match.group(2) or 0),
                "failed": int(match.group(3)),
                "unexpected": int(match.group(4)),
            }
        )
    swift_summaries = []
    for match in SWIFT_TESTING_SUMMARY.finditer(clean):
        swift_summaries.append(
            {
                "executed": int(match.group(1)),
                "suites": int(match.group(2) or 0),
                "passed": match.group(3) == "passed",
                "seconds": float(match.group(4)),
                "issues": int(match.group(5) or 0),
            }
        )
    case_counts = {"passed": 0, "failed": 0, "skipped": 0}
    for match in XCTEST_CASE.finditer(clean):
        case_counts[match.group(4)] += 1

    executed = 0
    failed = 0
    skipped = 0
    unexpected = 0
    frameworks: list[str] = []
    if xctest_summaries:
        summary = max(xctest_summaries, key=lambda item: item["executed"])
        executed += summary["executed"]
        failed += summary["failed"]
        skipped += summary["skipped"]
        unexpected += summary["unexpected"]
        frameworks.append("xctest")
    elif sum(case_counts.values()) > 0:
        executed += sum(case_counts.values())
        failed += case_counts["failed"]
        skipped += case_counts["skipped"]
        frameworks.append("xctest-cases")
    if swift_summaries:
        summary = swift_summaries[-1]
        executed += summary["executed"]
        if not summary["passed"]:
            failed += max(1, summary["issues"])
        frameworks.append("swift-testing")
    skip_lines = len(SWIFT_TESTING_SKIP.findall(clean))
    if swift_summaries and skip_lines:
        skipped = max(skipped, skip_lines)
    if executed > 0:
        failed = min(failed, executed)
        skipped = min(skipped, executed - failed)
    passed = max(0, executed - failed - skipped)
    return {
        "executed": executed,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "unexpected_failures": unexpected,
        "frameworks": frameworks,
        "recognized": bool(frameworks),
    }


def evaluate_test_result(
    exit_code: int, output: str, allow_skips: bool = False, expected_min_tests: int = 1
) -> dict[str, Any]:
    parsed = parse_test_output(output)
    tests = {
        "executed": parsed["executed"],
        "passed": parsed["passed"],
        "failed": parsed["failed"],
        "skipped": parsed["skipped"],
        "unexpected_failures": parsed["unexpected_failures"],
    }
    if exit_code != 0:
        return {"status": "FAIL", "reason": f"test command exited {exit_code}", "tests": tests, "parsed": parsed}
    if not parsed["recognized"]:
        return {"status": "FAIL", "reason": "no recognized test summary", "tests": tests, "parsed": parsed}
    if parsed["executed"] < expected_min_tests:
        return {
            "status": "FAIL",
            "reason": f"executed {parsed['executed']} tests, expected at least {expected_min_tests}",
            "tests": tests,
            "parsed": parsed,
        }
    if parsed["failed"] > 0:
        return {"status": "FAIL", "reason": f"{parsed['failed']} test failures", "tests": tests, "parsed": parsed}
    if parsed["skipped"] > 0 and not allow_skips:
        return {
            "status": "FAIL",
            "reason": f"{parsed['skipped']} skipped tests (strict lane cells forbid skips)",
            "tests": tests,
            "parsed": parsed,
        }
    return {"status": "PASS", "reason": "all selected tests passed", "tests": tests, "parsed": parsed}


def run_command(
    argv: list[str],
    env: dict[str, str],
    cwd: Path,
    timeout_seconds: int,
    log_path: Path,
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timed_out = False
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd),
            env=dict(env),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        exit_code = completed.returncode
        output = (completed.stdout or "") + (completed.stderr or "")
    except subprocess.TimeoutExpired as error:
        timed_out = True
        exit_code = 124
        stdout = error.stdout if isinstance(error.stdout, str) else (error.stdout or b"").decode("utf-8", "replace")
        stderr = error.stderr if isinstance(error.stderr, str) else (error.stderr or b"").decode("utf-8", "replace")
        output = stdout + stderr + f"\n[harness] timed out after {timeout_seconds}s\n"
    except OSError as error:
        exit_code = 127
        output = f"[harness] command could not run: {error}\n"
    duration_ms = max(0, int(round((time.monotonic() - started) * 1000)))
    encoded = output.encode("utf-8", "replace")
    log_path.write_bytes(encoded)
    return {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_ms": duration_ms,
        "output": output,
        "log_sha256": sha256_bytes(encoded),
        "log_tail": tail_text(output),
        "log_path": str(log_path),
    }


def execute_suite_cell(
    imported_plan_cell: dict[str, Any],
    repo: Path,
    env: dict[str, str],
    log_dir: Path,
    executor: Executor = run_command,
) -> dict[str, Any]:
    log_path = log_dir / f"{imported_plan_cell['cell_id']}.log"
    result = executor(
        imported_plan_cell["command"],
        env,
        repo,
        int(imported_plan_cell["timeout_seconds"]),
        log_path,
    )
    evaluation = evaluate_test_result(
        int(result["exit_code"]),
        result.get("output", ""),
        allow_skips=bool(imported_plan_cell.get("allow_skips", False)),
        expected_min_tests=int(imported_plan_cell.get("expected_min_tests", 1)),
    )
    if result.get("timed_out"):
        evaluation = {
            "status": "FAIL",
            "reason": f"timed out after {imported_plan_cell['timeout_seconds']}s",
            "tests": evaluation["tests"],
        }
    cell = {
        "id": imported_plan_cell["cell_id"],
        "kind": imported_plan_cell["kind"],
        "requirement": imported_plan_cell["requirement"],
        "scenarios": imported_plan_cell["scenarios"],
        "status": evaluation["status"],
        "reason": evaluation["reason"],
        "command": imported_plan_cell["command"],
        "env": imported_plan_cell["env"],
        "exit_code": int(result["exit_code"]),
        "duration_ms": int(result["duration_ms"]),
        "tests": evaluation["tests"],
        "log_sha256": result.get("log_sha256"),
        "log_tail": result.get("log_tail", ""),
    }
    if imported_plan_cell.get("hardware_scope"):
        cell["hardware_scope"] = imported_plan_cell["hardware_scope"]
    if imported_plan_cell.get("required_pins"):
        cell["required_pins"] = imported_plan_cell["required_pins"]
    return cell
