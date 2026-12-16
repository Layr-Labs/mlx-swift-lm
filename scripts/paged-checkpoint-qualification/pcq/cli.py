"""Command line entry point for the paged checkpoint qualification harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .checks import run_offline_cells
from .common import (
    PCQError,
    ValidationError,
    environment_without_switches,
    is_hex64,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)
from .identity import (
    hardware_doctor,
    host_snapshot,
    load_lane_assignment,
    resolve_provenance,
)
from .plan import build_plan, cell_environment
from .receipts import (
    build_receipt,
    render_summary,
    template_receipt,
    unrun_cell,
    validate_receipt,
)
from .registry import load_registry
from .runner import execute_suite_cell, run_command


def _paths() -> tuple[Path, Path]:
    base_dir = Path(__file__).resolve().parents[1]
    repo = Path(__file__).resolve().parents[3]
    return base_dir, repo


def _registry_and_repo(args: argparse.Namespace) -> tuple[dict[str, Any], Path, Path]:
    base_dir, default_repo = _paths()
    registry = load_registry(base_dir)
    repo = Path(args.repo).resolve() if getattr(args, "repo", None) else default_repo
    return registry, repo, base_dir


def _hash_arg(path: str | None, sha: str | None, name: str) -> str | None:
    if sha is not None and not is_hex64(sha):
        raise ValidationError(f"--{name}-sha256 must be 64 lowercase hex")
    if path is not None:
        target = Path(path)
        if not target.is_file():
            raise ValidationError(f"--{name} file does not exist: {path}")
        computed = sha256_file(target)
        if sha is not None and sha != computed:
            raise ValidationError(f"--{name}-sha256 does not match hashed file {path}")
        return computed
    return sha


def run_qualification(
    registry: dict[str, Any],
    repo: Path,
    base_dir: Path,
    out_path: Path,
    *,
    lane_id: str | None = None,
    lane_assignment: str | None = None,
    load_limit: float | None = None,
    require_chip: str | None = None,
    expect_head: str | None = None,
    metallib_path: str | None = None,
    metallib_sha: str | None = None,
    test_bundle_path: str | None = None,
    test_bundle_sha: str | None = None,
    weights_sha: str | None = None,
    model_revision: str | None = None,
    log_dir: str | None = None,
    build: bool = True,
    executor: Any = run_command,
    provenance: dict[str, Any] | None = None,
    host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prov = provenance or resolve_provenance(repo, registry["base_branch"], registry["base_sha"])
    if expect_head and prov["head_sha"] != expect_head:
        raise ValidationError(f"HEAD {prov['head_sha']} does not match --expect-head {expect_head}")
    snapshot = host or host_snapshot()
    assignment_path = Path(lane_assignment) if lane_assignment else None
    doctor = hardware_doctor(
        snapshot, registry, lane_id=lane_id, lane_assignment_path=assignment_path,
        expected_head=expect_head, provenance=prov, load_limit=load_limit, require_chip=require_chip,
    )
    assignment = None
    if doctor["ok"] and assignment_path is not None:
        assignment, _errors = load_lane_assignment(assignment_path)
    authorization = None
    if doctor["ok"] and isinstance(assignment, dict):
        authorization = {
            "unit": assignment.get("unit"),
            "lane_id": assignment.get("lane_id"),
            "authorized_by": assignment.get("authorized_by"),
            "expires_at": assignment.get("expires_at"),
        }
    lane = {
        "assigned": bool(doctor["ok"]),
        "lane_id": lane_id if doctor["ok"] else None,
        "authorization": authorization,
        "doctor": doctor,
    }
    pins = {
        "head_sha": prov["head_sha"],
        "test_bundle_sha256": _hash_arg(test_bundle_path, test_bundle_sha, "test-bundle"),
        "mlx_metallib_sha256": _hash_arg(metallib_path, metallib_sha, "metallib"),
        "weights_sha256": _hash_arg(None, weights_sha, "weights"),
        "model_revision": model_revision,
    }
    offline_cells = run_offline_cells(registry, repo, base_dir)
    plan = build_plan(registry, str(repo))
    plan_by_id = {cell["cell_id"]: cell for cell in plan["cells"]}
    cells_by_id: dict[str, dict[str, Any]] = {cell["id"]: cell for cell in offline_cells}
    pending: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for reg_cell in registry["cells"]:
        if reg_cell["kind"] == "offline":
            continue
        if reg_cell["kind"] == "driver":
            cells_by_id[reg_cell["id"]] = unrun_cell(reg_cell, reg_cell["blocker"])
            continue
        plan_cell = plan_by_id[reg_cell["id"]]
        if not doctor["ok"]:
            reason = "; ".join(doctor["failures"]) if doctor["failures"] else "lane not assigned"
            cells_by_id[reg_cell["id"]] = unrun_cell(reg_cell, reason)
            continue
        missing = [pin for pin in reg_cell["required_pins"] if pins.get(pin) in (None, "")]
        if missing:
            cells_by_id[reg_cell["id"]] = unrun_cell(
                reg_cell, "missing required pin(s): " + ", ".join(missing))
            continue
        pending.append((reg_cell, plan_cell))
    if pending:
        logs = Path(log_dir) if log_dir else Path(out_path).parent / (Path(out_path).stem + ".logs")
        logs.mkdir(parents=True, exist_ok=True)
        build_result = None
        if build:
            build_env = environment_without_switches(registry["switches"])
            build_env.pop("DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST", None)
            build_env["MLX_ENABLE_TF32"] = "0"
            build_result = executor(
                plan["build"]["command"], build_env, repo,
                int(registry["lane_policy"]["build_timeout_seconds"]), logs / "build.log",
            )
        for reg_cell, plan_cell in pending:
            if build_result is not None and (
                build_result.get("exit_code") != 0 or build_result.get("timed_out")
            ):
                cells_by_id[reg_cell["id"]] = {
                    "id": reg_cell["id"],
                    "kind": "suite",
                    "requirement": "lane",
                    "scenarios": list(reg_cell["scenarios"]),
                    "status": "FAIL",
                    "reason": f"lane build failed before tests (exit {build_result.get('exit_code')})",
                    "command": plan_cell["command"],
                    "env": plan_cell["env"],
                    "exit_code": int(build_result.get("exit_code", 1)),
                    "duration_ms": int(build_result.get("duration_ms", 0)),
                    "tests": {"executed": 0, "passed": 0, "failed": 0, "skipped": 0, "unexpected_failures": 0},
                    "log_sha256": build_result.get("log_sha256"),
                    "log_tail": build_result.get("log_tail", ""),
                    "hardware_scope": reg_cell["hardware_scope"],
                    "required_pins": list(reg_cell["required_pins"]),
                }
                continue
            env = cell_environment(registry, reg_cell)
            cells_by_id[reg_cell["id"]] = execute_suite_cell(
                plan_cell, repo, env, logs, executor=executor)
    order = {cell["id"]: index for index, cell in enumerate(registry["cells"])}
    cells = sorted(cells_by_id.values(), key=lambda cell: order[cell["id"]])
    receipt = build_receipt(registry, prov, pins, snapshot, lane, cells, generated_at=utc_now())
    validate_receipt(receipt, registry, template=False)
    write_json(out_path, receipt)
    return receipt


def _cmd_template(args: argparse.Namespace) -> int:
    registry, _repo, _base = _registry_and_repo(args)
    payload = template_receipt(registry)
    if args.out:
        write_json(Path(args.out), payload)
    else:
        print(json.dumps(payload, indent=2) + "\n")
    return 0


def _cmd_pins(args: argparse.Namespace) -> int:
    registry, repo, _base = _registry_and_repo(args)
    prov = resolve_provenance(
        repo, args.base_branch or registry["base_branch"], args.base_sha or registry["base_sha"])
    if args.out:
        write_json(Path(args.out), prov)
    else:
        print(json.dumps(prov, indent=2) + "\n")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    registry, repo, _base = _registry_and_repo(args)
    payload = build_plan(registry, str(repo))
    if args.out:
        write_json(Path(args.out), payload)
    else:
        print(json.dumps(payload, indent=2) + "\n")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    registry, repo, _base = _registry_and_repo(args)
    snapshot = host_snapshot()
    prov = None
    try:
        prov = resolve_provenance(repo, registry["base_branch"], registry["base_sha"])
    except PCQError:
        prov = None
    doctor = hardware_doctor(
        snapshot, registry, lane_id=args.lane_id,
        lane_assignment_path=Path(args.lane_assignment) if args.lane_assignment else None,
        expected_head=args.expect_head, provenance=prov, load_limit=args.load_limit,
        require_chip=args.require_chip,
    )
    payload = {"host": snapshot, "doctor": doctor, "provenance": prov}
    print(json.dumps(payload, indent=2) + "\n")
    return 0 if doctor["ok"] else 3


def _cmd_run(args: argparse.Namespace) -> int:
    registry, repo, base_dir = _registry_and_repo(args)
    out_path = Path(args.out)
    receipt = run_qualification(
        registry, repo, base_dir, out_path,
        lane_id=args.lane_id, lane_assignment=args.lane_assignment,
        load_limit=args.load_limit, require_chip=args.require_chip,
        expect_head=args.expect_head, metallib_path=args.metallib,
        metallib_sha=args.metallib_sha256, test_bundle_path=args.test_bundle,
        test_bundle_sha=args.test_bundle_sha256, weights_sha=args.weights_sha256,
        model_revision=args.model_revision, log_dir=args.log_dir,
        build=not args.skip_build,
    )
    print(
        f"receipt={out_path} status={receipt['status']} evidence_class={receipt['evidence_class']} "
        f"offline={receipt['summary']['offline_passed']}p/{receipt['summary']['offline_failed']}f "
        f"lane={receipt['summary']['lane_passed']}p/{receipt['summary']['lane_failed']}f/"
        f"{receipt['summary']['lane_unrun']}u/{receipt['summary']['lane_blocked']}b"
    )
    return 1 if receipt["status"] == "FAIL" else 0


def _cmd_validate(args: argparse.Namespace) -> int:
    registry, _repo, _base = _registry_and_repo(args)
    payload = read_json(Path(args.receipt))
    validate_receipt(payload, registry, template=args.template)
    print("OK" + (" (template)" if args.template else ""))
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    registry, _repo, _base = _registry_and_repo(args)
    payload = read_json(Path(args.receipt))
    validate_receipt(payload, registry, template=args.template)
    markdown = render_summary(payload, registry)
    if args.out_md:
        destination = Path(args.out_md)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown, encoding="utf-8")
    else:
        print(markdown, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paged_checkpoint_qual.py",
        description="Paged KV / SSD checkpoint qualification harness (W2-08)",
    )
    parser.add_argument("--repo", help="repository root (defaults to this checkout)")
    sub = parser.add_subparsers(dest="command", required=True)

    template = sub.add_parser("template", help="write the receipt template JSON")
    template.add_argument("--out")
    template.set_defaults(func=_cmd_template)

    pins = sub.add_parser("pins", help="print strict git provenance pins")
    pins.add_argument("--base-branch")
    pins.add_argument("--base-sha")
    pins.add_argument("--out")
    pins.set_defaults(func=_cmd_pins)

    plan = sub.add_parser("plan", help="print the deterministic qualification command plan")
    plan.add_argument("--out")
    plan.set_defaults(func=_cmd_plan)

    doctor = sub.add_parser("doctor", help="check hardware lane eligibility and host load/services")
    doctor.add_argument("--lane-id")
    doctor.add_argument("--lane-assignment")
    doctor.add_argument("--load-limit", type=float)
    doctor.add_argument("--require-chip")
    doctor.add_argument("--expect-head")
    doctor.set_defaults(func=_cmd_doctor)

    run = sub.add_parser("run", help="run offline checks and, only with an assigned lane, lane suites")
    run.add_argument("--out", default="paged-checkpoint-qualification-receipt.json")
    run.add_argument("--log-dir")
    run.add_argument("--lane-id")
    run.add_argument("--lane-assignment")
    run.add_argument("--load-limit", type=float)
    run.add_argument("--require-chip")
    run.add_argument("--expect-head")
    run.add_argument("--metallib")
    run.add_argument("--metallib-sha256")
    run.add_argument("--test-bundle")
    run.add_argument("--test-bundle-sha256")
    run.add_argument("--weights-sha256")
    run.add_argument("--model-revision")
    run.add_argument("--skip-build", action="store_true")
    run.set_defaults(func=_cmd_run)

    validate = sub.add_parser("validate-receipt", help="strictly validate a receipt (or --template)")
    validate.add_argument("receipt")
    validate.add_argument("--template", action="store_true")
    validate.set_defaults(func=_cmd_validate)

    summarize = sub.add_parser("summarize", help="render a validated receipt as Markdown")
    summarize.add_argument("receipt")
    summarize.add_argument("--out-md")
    summarize.add_argument("--template", action="store_true")
    summarize.set_defaults(func=_cmd_summarize)

    for name in ("template", "pins", "plan", "doctor", "run", "validate-receipt", "summarize"):
        command_parser = sub.choices[name]
        command_parser.add_argument("--repo", dest="repo", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except PCQError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
