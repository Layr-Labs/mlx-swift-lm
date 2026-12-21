#!/usr/bin/env python3
"""Per-geometry probe runner for the Gemma 4 multi-row QMV route.

Runs the Swift per-geometry probe suite
(Tests/MLXLMTests/Kernel/Models/Gemma4MultiRowQMVProbeTests.swift) on a GPU
host in two arms (DARKBLOOM_GEMMA4_MULTIROW_QMV=1 and unset), parses the
GEMMA4_QMV_PROBE receipt lines the tests print, verifies the complete expected
geometry/shape/guard matrix, and writes a JSON receipt. It never changes the
switch, model weights or provider config.

CPU-only modes (no GPU, no build):
  python3 scripts/gemma4_multirow_qmv_geometry_probe.py --plan
  python3 scripts/gemma4_multirow_qmv_geometry_probe.py --self-test

Hardware mode (one GPU job, assigned T3-HW lane; package must be built):
  MLX_ENABLE_TF32=0 python3 scripts/gemma4_multirow_qmv_geometry_probe.py \
      --run --arms both --swift-bin "$SWIFT" --package-dir . \
      --output /tmp/gemma4-qmv-geometry-probe.json \
      --markdown /tmp/gemma4-qmv-geometry-probe.md
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

PREFIX = "GEMMA4_QMV_PROBE"
SWIFT_TEST_REL = "Tests/MLXLMTests/Kernel/Models/Gemma4MultiRowQMVProbeTests.swift"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

BITS = (4, 8)
GROUPS = (32, 64)
DTYPES = ("bfloat16", "float16")
WIDTHS = (256, 2816, 5376)
ROWS = (2, 3, 4, 5, 7, 8, 9, 13)
FRAME_ROWS = (2, 3, 4, 5, 7, 8)
PREFILL_ROWS = (2, 3, 5, 8, 13)
FRAME_WIDTH = 2816
PRODUCTION_ROWS = 65536
PRODUCTION_WIDTH = 2816
PRODUCTION_M = 5
HEAD_ROWS = 262144
HEAD_WIDTH = 256
HEAD_FULL_WIDTH = 2816
HEAD_M = 5

GUARDS = (
    ("switch_off", {}),
    ("input_rows_one", {}),
    ("output_rows_below_threshold", {}),
    ("output_rows_below_override", {}),
    ("output_rows_mod8", {}),
    ("width_below_256", {"bits": "4"}),
    ("width_not_256", {"bits": "4"}),
    ("width_not_256", {"bits": "8"}),
    ("bits4_width_512", {"bits": "4", "k": "512"}),
    ("bits4_width_512", {"bits": "4", "k": "1024"}),
    ("bits_unsupported", {"bits": "3"}),
    ("bits_unsupported", {"bits": "6"}),
    ("group_unsupported", {"group": "128"}),
    ("group_unsupported", {"group": "16"}),
    ("missing_biases", {}),
    ("weight_not_uint32", {}),
    ("weight_shape", {}),
    ("weight_ndim", {}),
    ("scales_shape", {}),
    ("biases_shape", {}),
    ("scales_dtype", {}),
    ("biases_dtype", {}),
    ("input_float32", {}),
    ("input_scales_dtype_mismatch", {}),
    ("input_ndim_2d", {}),
    ("input_ndim_4d", {}),
    ("input_dim1_not_one", {}),
    ("cpu_device", {}),
    ("custom_stream", {}),
    ("globalScale_linear", {}),
    ("globalScale_embedding", {}),
    ("subclass_override", {}),
)

SWIFT_ANCHORS = (
    "bitsOptions = [4, 8]",
    "groupOptions = [32, 64]",
    "dtypeOptions: [DType] = [.bfloat16, .float16]",
    "probeWidths = [256, 2816, 5376]",
    "probeRows = [2, 3, 4, 5, 7, 8, 9, 13]",
    "frameRows = [2, 3, 4, 5, 7, 8]",
    "prefillRows = [2, 3, 5, 8, 13]",
    "frameWidth = 2816",
    "productionRows = 65536",
    "productionWidth = 2816",
    "productionM = 5",
    "headRows = 262144",
    "headProbeWidth = 256",
    "headFullWidth = 2816",
    "headM = 5",
    '"GEMMA4_QMV_PROBE ',
    '"kind", "readiness"',
    '"kind", "readiness_isolation"',
    '"kind", "parity"',
    '"kind", "production"',
    '"kind", "head"',
    '"kind", "head_full"',
    '"kind", "frame"',
    '"path", "decode_linear"',
    '"path", "decode_embedding"',
    '"path", "prefill"',
    '"kind", "guard"',
    '"kind", "environment"',
)


def expected_receipts(arm):
    """Every receipt line one arm must emit, as field dictionaries."""
    out = []

    def add(**fields):
        out.append({k: str(v) for k, v in fields.items()})

    for bits in BITS:
        for group in GROUPS:
            for dtype in DTYPES:
                add(
                    kind="readiness", bits=bits, group=group, dtype=dtype,
                    status="pass",
                )
    for broken in BITS:
        add(
            kind="readiness_isolation", broken=f"bits{broken}", status="pass",
        )
    for bits in BITS:
        for group in GROUPS:
            for dtype in DTYPES:
                for width in WIDTHS:
                    for rows in ROWS:
                        add(
                            kind="parity", bits=bits, group=group, dtype=dtype,
                            k=width, n=64, m=rows, route="new", status="pass",
                        )
    for bits in BITS:
        for group in GROUPS:
            for dtype in DTYPES:
                add(
                    kind="production", bits=bits, group=group, dtype=dtype,
                    n=PRODUCTION_ROWS, k=PRODUCTION_WIDTH, m=PRODUCTION_M,
                    route="new", status="pass",
                )
    for bits in BITS:
        for group in GROUPS:
            for dtype in DTYPES:
                add(
                    kind="head", bits=bits, group=group, dtype=dtype,
                    n=HEAD_ROWS, k=HEAD_WIDTH, m=HEAD_M, route="new",
                    status="pass",
                )
    for bits in BITS:
        add(
            kind="head_full", bits=bits, group=64, dtype="bfloat16",
            n=HEAD_ROWS, k=HEAD_FULL_WIDTH, m=HEAD_M, route="new",
            status="pass",
        )
    for bits in BITS:
        for group in GROUPS:
            for dtype in DTYPES:
                for rows in FRAME_ROWS:
                    for path in ("decode_linear", "decode_embedding"):
                        add(
                            kind="frame", path=path, bits=bits, group=group,
                            dtype=dtype, k=FRAME_WIDTH, m=rows, n=64,
                            route="new", status="pass",
                        )
                for rows in PREFILL_ROWS:
                    route = (
                        "new" if group == 64 and dtype == "bfloat16"
                        else "parent"
                    )
                    add(
                        kind="frame", path="prefill", bits=bits, group=group,
                        dtype=dtype, k=FRAME_WIDTH, m=rows, n=64,
                        route=route, status="pass",
                    )
    for name, extra in GUARDS:
        add(kind="guard", guard=name, **extra, status="pass")
    add(kind="environment", arm=arm, status="pass")
    return out


def canonical(fields):
    return tuple(sorted(fields.items()))


def parse_receipt_lines(text):
    parsed = []
    malformed = []
    for raw in text.splitlines():
        line = ANSI_RE.sub("", raw)
        idx = line.find(PREFIX + " ")
        if idx < 0:
            continue
        tail = line[idx + len(PREFIX) + 1:].strip()
        tokens = tail.split()
        fields = {}
        ok = True
        for token in tokens:
            if "=" not in token:
                ok = False
                break
            key, value = token.split("=", 1)
            if not re.fullmatch(r"[A-Za-z0-9_]+", key) or not value:
                ok = False
                break
            fields[key] = value
        if not ok or not fields:
            malformed.append(raw)
        else:
            parsed.append(fields)
    return parsed, malformed


def validate_arm(text, arm):
    expected = expected_receipts(arm)
    parsed, malformed = parse_receipt_lines(text)
    expected_map = {}
    for fields in expected:
        key = canonical(fields)
        expected_map[key] = expected_map.get(key, 0) + 1
    actual_map = {}
    failing = []
    for fields in parsed:
        key = canonical(fields)
        actual_map[key] = actual_map.get(key, 0) + 1
        if fields.get("status") != "pass":
            failing.append(fields)
    missing = []
    duplicate_or_unexpected = []
    for key, count in expected_map.items():
        have = actual_map.get(key, 0)
        if have < count:
            missing.append(dict(key))
        if have > count:
            duplicate_or_unexpected.append(dict(key))
    for key, count in actual_map.items():
        if key not in expected_map:
            duplicate_or_unexpected.append(dict(key))
    ok = (
        not malformed
        and not failing
        and not missing
        and not duplicate_or_unexpected
        and len(parsed) == len(expected)
    )
    return {
        "arm": arm,
        "ok": ok,
        "expected_count": len(expected),
        "parsed_count": len(parsed),
        "missing_count": len(missing),
        "unexpected_count": len(duplicate_or_unexpected),
        "failing_count": len(failing),
        "malformed_count": len(malformed),
        "missing": missing[:20],
        "unexpected": duplicate_or_unexpected[:20],
        "failing": failing[:20],
        "receipts": parsed,
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def host_metadata():
    meta = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
    }
    for key, command in (
        ("cpu_brand", ["sysctl", "-n", "machdep.cpu.brand_string"]),
        ("macos", ["sw_vers", "-productVersion"]),
        ("macos_build", ["sw_vers", "-buildVersion"]),
    ):
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=5, check=False)
            value = result.stdout.strip()
            if result.returncode == 0 and value:
                meta[key] = value
        except (OSError, subprocess.SubprocessError):
            pass
    return meta


def git_metadata(package_dir):
    def run(*args):
        try:
            result = subprocess.run(
                ["git", "-C", package_dir, *args],
                capture_output=True, text=True, timeout=10, check=False)
            if result.returncode == 0:
                return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    return {
        "head": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "status_short": run("status", "--short"),
    }


def check_swift_source(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as error:
        return False, [f"cannot read {path}: {error}"]
    failures = []
    for anchor in SWIFT_ANCHORS:
        if anchor not in text:
            failures.append(f"missing Swift anchor: {anchor}")
    for name, _ in GUARDS:
        if f'"{name}"' not in text:
            failures.append(f"missing Swift guard literal: {name}")
    return not failures, failures


def default_test_command(args):
    if args.runner:
        template = args.runner
        return shlex.split(
            template.format(
                swift=args.swift_bin,
                filter=args.filter,
                package_dir=args.package_dir,
            )
        )
    return [
        args.swift_bin,
        "test",
        "--build-system",
        "native",
        "--skip-build",
        "--jobs",
        str(args.jobs),
        "--disable-automatic-resolution",
        "--no-parallel",
        "--filter",
        args.filter,
    ]


def arm_environment(arm):
    env = os.environ.copy()
    env["MLX_ENABLE_TF32"] = "0"
    env["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] = "1"
    if arm == "on":
        env["DARKBLOOM_GEMMA4_MULTIROW_QMV"] = "1"
    else:
        env.pop("DARKBLOOM_GEMMA4_MULTIROW_QMV", None)
    return env


def run_arm(args, arm):
    command = default_test_command(args)
    env = arm_environment(arm)
    started = time.monotonic()
    if args.build_tests:
        build_command = [
            args.swift_bin,
            "build",
            "--build-system",
            "native",
            "--build-tests",
            "--jobs",
            str(args.jobs),
            "--disable-automatic-resolution",
        ]
        build = subprocess.run(
            build_command, cwd=args.package_dir, env=env,
            capture_output=True, text=True, check=False)
        build_log = build.stdout + build.stderr
        if build.returncode != 0:
            expected = expected_receipts(arm)
            return {
                "arm": arm,
                "ok": False,
                "exit_code": build.returncode,
                "command": command,
                "build_command": build_command,
                "build_log_tail": build_log[-4000:],
                "duration_seconds": round(time.monotonic() - started, 3),
                "expected_count": len(expected),
                "parsed_count": 0,
                "missing_count": len(expected),
                "unexpected_count": 0,
                "failing_count": 0,
                "malformed_count": 0,
                "missing": [],
                "unexpected": [],
                "failing": [],
                "receipts": [],
                "log": build_log,
            }
    try:
        result = subprocess.run(
            command, cwd=args.package_dir, env=env,
            capture_output=True, text=True, check=False)
        output = result.stdout + result.stderr
        exit_code = result.returncode
    except OSError as error:
        output = f"failed to run {command}: {error}"
        exit_code = 127
    validation = validate_arm(output, arm)
    validation.update({
        "exit_code": exit_code,
        "command": command,
        "duration_seconds": round(time.monotonic() - started, 3),
        "log": output,
    })
    validation["ok"] = validation["ok"] and exit_code == 0
    return validation


def markdown_receipt(receipt):
    lines = [
        "# Gemma 4 multi-row QMV per-geometry probe receipt",
        "",
        f"- Generated: {receipt['generated_at']}",
        f"- Branch / head: `{receipt['git'].get('branch')}` @ `{receipt['git'].get('head')}`",
        f"- Worktree clean: `{receipt['git'].get('status_short') in (None, '')}`",
        f"- Host: {receipt['host'].get('cpu_brand', 'unknown')} / "
        f"macOS {receipt['host'].get('macos', 'unknown')}",
        f"- Swift test SHA-256: `{receipt['swift_test_sha256']}`",
        f"- Script SHA-256: `{receipt['script_sha256']}`",
        "- Env: `MLX_ENABLE_TF32=0`, `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`; "
        "arms set `DARKBLOOM_GEMMA4_MULTIROW_QMV=1` (on) or unset (off).",
        "",
        "| Arm | Expected | Parsed | Missing | Unexpected | Failing | Malformed | Exit | Duration (s) | Result |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in receipt["arms"]:
        lines.append(
            f"| {arm['arm']} | {arm['expected_count']} | {arm['parsed_count']} | "
            f"{arm['missing_count']} | {arm['unexpected_count']} | "
            f"{arm['failing_count']} | {arm['malformed_count']} | "
            f"{arm['exit_code']} | {arm['duration_seconds']} | "
            f"{'PASS' if arm['ok'] else 'FAIL'} |"
        )
    lines += [
        "",
        "The full per-case receipt lines are in the JSON receipt and arm logs.",
        "Hardware/lab evidence only; this receipt is not an ON-enablement or "
        "throughput claim.",
        "",
    ]
    return "\n".join(lines)


def _kind_counts(arm):
    counts = {}
    for fields in expected_receipts(arm):
        counts[fields["kind"]] = counts.get(fields["kind"], 0) + 1
    return counts


def self_test():
    for arm in ("on", "off"):
        expected = expected_receipts(arm)
        lines = []
        for fields in expected:
            body = " ".join(f"{k}={v}" for k, v in fields.items())
            lines.append(f"  \x1b[36mtest output: {PREFIX} {body}\x1b[0m")
        result = validate_arm("\n".join(lines), arm)
        if not result["ok"]:
            print(f"SELF_TEST FAIL arm={arm}: {result}", file=sys.stderr)
            return 1
        if validate_arm("\n".join(lines[:-1]), arm)["ok"]:
            print(f"SELF_TEST FAIL missing line accepted arm={arm}", file=sys.stderr)
            return 1
        bad = list(lines)
        bad[0] = bad[0].replace("status=pass", "status=fail")
        if validate_arm("\n".join(bad), arm)["ok"]:
            print(f"SELF_TEST FAIL failing line accepted arm={arm}", file=sys.stderr)
            return 1
    counts = _kind_counts("on")
    print(
        f"SELF_TEST OK arms=2 receipts_per_arm={len(expected_receipts('on'))} "
        f"counts={json.dumps(counts, sort_keys=True)}"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="print the expected receipt matrix")
    mode.add_argument("--self-test", action="store_true", help="CPU parser/validation self-test")
    mode.add_argument("--run", action="store_true", help="run the Swift probe suite on GPU")
    parser.add_argument("--package-dir", default=".")
    parser.add_argument("--swift-bin", default="swift")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--filter", default="Gemma4MultiRowQMVProbeTests")
    parser.add_argument(
        "--runner", default=None,
        help="optional command template with {swift}, {filter}, {package_dir}",
    )
    parser.add_argument("--build-tests", action="store_true")
    parser.add_argument("--arms", choices=("on", "off", "both"), default="both")
    parser.add_argument("--output", default=None, help="JSON receipt path")
    parser.add_argument("--markdown", default=None, help="Markdown receipt path")
    parser.add_argument("--log-dir", default=None, help="raw arm log directory")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    swift_path = os.path.join(args.package_dir, SWIFT_TEST_REL)
    source_ok, source_failures = check_swift_source(swift_path)

    if args.plan:
        arms = ("on", "off") if args.arms == "both" else (args.arms,)
        plan = {
            "script": os.path.abspath(__file__),
            "script_sha256": sha256_file(os.path.abspath(__file__)),
            "swift_test": swift_path,
            "swift_test_sha256": sha256_file(swift_path) if os.path.exists(swift_path) else None,
            "swift_source_anchors_ok": source_ok,
            "swift_source_failures": source_failures,
            "matrix": {
                "bits": list(BITS),
                "groups": list(GROUPS),
                "dtypes": list(DTYPES),
                "widths": list(WIDTHS),
                "rows": list(ROWS),
                "frame_rows": list(FRAME_ROWS),
                "prefill_rows": list(PREFILL_ROWS),
                "frame_width": FRAME_WIDTH,
                "production": {
                    "n": PRODUCTION_ROWS,
                    "k": PRODUCTION_WIDTH,
                    "m": PRODUCTION_M,
                },
                "head": {"n": HEAD_ROWS, "k": HEAD_WIDTH, "m": HEAD_M},
                "head_full": {
                    "n": HEAD_ROWS,
                    "k": HEAD_FULL_WIDTH,
                    "m": HEAD_M,
                    "bits": list(BITS),
                    "group": 64,
                    "dtype": "bfloat16",
                },
                "guards": [name for name, _ in GUARDS],
            },
            "arms": {
                arm: {
                    "expected_count": len(expected_receipts(arm)),
                    "kinds": _kind_counts(arm),
                }
                for arm in arms
            },
            "command": default_test_command(args),
        }
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0 if source_ok else 1

    arms = ("on", "off") if args.arms == "both" else (args.arms,)
    if not source_ok:
        print("Swift source anchor check failed:", file=sys.stderr)
        for failure in source_failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    results = []
    log_dir = args.log_dir
    if log_dir is None and args.output:
        log_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    for arm in arms:
        result = run_arm(args, arm)
        if log_dir:
            log_path = os.path.join(log_dir, f"gemma4-qmv-geometry-probe-{arm}.log")
            with open(log_path, "w", encoding="utf-8") as handle:
                handle.write(result.pop("log", ""))
            result["log_path"] = log_path
        else:
            result.pop("log", None)
        results.append(result)
        summary = {
            key: result[key]
            for key in (
                "arm", "ok", "expected_count", "parsed_count", "missing_count",
                "unexpected_count", "failing_count", "malformed_count",
                "exit_code", "duration_seconds",
            )
        }
        print(json.dumps(summary, sort_keys=True))
    receipt = {
        "tool": "gemma4_multirow_qmv_geometry_probe",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "swift_test_sha256": sha256_file(swift_path),
        "host": host_metadata(),
        "git": git_metadata(args.package_dir),
        "swift_bin": args.swift_bin,
        "filter": args.filter,
        "arms": results,
        "ok": all(result["ok"] for result in results),
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True)
            handle.write("\n")
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as handle:
            handle.write(markdown_receipt(receipt))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
