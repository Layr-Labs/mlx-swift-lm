"""Command-line interface for the big-bet qualification harness."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import GuardError, IdentityError, QualifyError, sha256_file, utc_now
from .identity import (
    bench_revision,
    doctor_failures,
    git_dirty,
    git_head,
    host_snapshot,
    metallib_digest,
    model_artifact_digest,
    verify_identity,
)
from .matrix import write_matrix
from .plan import load_plan
from .runner import _preview, run_plan
from .stats import summarize_run


def cmd_validate_plan(args):
    plan = load_plan(args.plan)
    print(f"OK plan={plan['plan_id']} cells={len(plan['cells'])}")
    return 0


def cmd_plan(args):
    plan = load_plan(args.plan)
    head = git_head(args.repo)
    if head != plan["sdk"]["commit"]:
        raise IdentityError(f"repo HEAD {head} does not match plan sdk.commit")
    if args.verify_files:
        snapshot = verify_identity(plan, args.repo, chip=args.chip)
        print(f"identity {snapshot['identity_sha256']}")
    print(_preview(plan, args.out or "<run-dir>"), end="")
    return 0


def cmd_pins(args):
    head = git_head(args.repo)
    binary = Path(args.bench_binary).resolve()
    if not binary.is_file():
        raise QualifyError(f"bench binary missing: {binary}")
    metallibs = metallib_digest(args.metallib)
    weights = model_artifact_digest(args.model)
    prompt = Path(args.prompt).resolve()
    if not prompt.is_file():
        raise QualifyError(f"prompt file missing: {prompt}")
    payload = {
        "captured_at": utc_now(),
        "repo": str(Path(args.repo).resolve()),
        "repo_head": head,
        "repo_dirty": git_dirty(args.repo),
        "sdk": {
            "repo": "Layr-Labs/mlx-swift-lm",
            "commit": head,
            "mlx_swift_commit": args.mlx_swift_commit,
            "bench_binary": str(binary),
            "bench_binary_sha256": sha256_file(binary),
            "bench_revision": bench_revision(binary),
            "metallib_paths": [str(Path(item).resolve()) for item in args.metallib],
            "metallib_sha256": metallibs["digest"],
            "metallib_files": [{"name": item["name"], "sha256": item["sha256"]} for item in metallibs["files"]],
            "build_configuration": "release",
        },
        "model": {
            "path": str(Path(args.model).resolve()),
            "revision": args.model_revision,
            "weights_sha256": weights["digest"],
            "weight_files": len(weights["files"]),
            "total_bytes": weights["total_bytes"],
        },
        "prompt": {
            "path": str(prompt),
            "sha256": sha256_file(prompt),
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def cmd_doctor(args):
    if args.machine != "local":
        raise QualifyError("only --machine local is supported; remote lanes are metadata-only")
    snapshot = host_snapshot()
    failures = doctor_failures(snapshot)
    if args.json:
        print(json.dumps({"snapshot": snapshot, "failures": failures}, indent=2, sort_keys=True))
    else:
        print(f"chip={snapshot['chip']} cores={snapshot['cores']} load/core={snapshot['load_per_core']:.3f} "
              f"disk_free_gb={snapshot['free_disk_gb']:.1f} power={snapshot['power_source']}")
        print(f"provider_blockers={len(snapshot['provider_blockers'])} other_builds={len(snapshot['other_builds'])}")
        for failure in failures:
            print(f"REFUSE: {failure}")
        if not failures:
            print("OK")
    return 0 if not failures else 3


def cmd_run(args):
    code, text = run_plan(
        args.plan,
        repo=args.repo,
        out_dir=args.out,
        execute=args.execute,
        exclusive_gpu_lease=args.exclusive_gpu_lease,
        allow_busy_cpu=args.allow_busy_cpu,
        machine=args.machine,
        lane_lock_path=args.lane_lock_path,
    )
    if not args.execute:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        print(text, end="")
        return code
    print(text, end="")
    return code


def cmd_summarize(args):
    summary = summarize_run(args.run_dir)
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print((Path(args.run_dir) / "summary.md").read_text(encoding="utf-8"), end="")
    return 0 if summary.get("all_validated") else 1


def cmd_matrix(args):
    matrix = write_matrix(args.registry, args.run_dir or [], args.out, args.json_out)
    print(f"matrix written: {args.out} (bets={len(matrix['bets'])})")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="qualify", description="Big-bet qualification harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate-plan")
    p.add_argument("--plan", required=True)
    p.set_defaults(func=cmd_validate_plan)

    p = sub.add_parser("plan")
    p.add_argument("--plan", required=True)
    p.add_argument("--repo", default=".")
    p.add_argument("--out")
    p.add_argument("--verify-files", action="store_true")
    p.add_argument("--chip", help="offline plan-preview chip override; never used by run")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("pins")
    p.add_argument("--repo", default=".")
    p.add_argument("--bench-binary", required=True)
    p.add_argument("--metallib", action="append", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--mlx-swift-commit", required=True)
    p.add_argument("--prompt", required=True)
    p.set_defaults(func=cmd_pins)

    p = sub.add_parser("doctor")
    p.add_argument("--machine", default="local")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--repo", default=".")
    p.add_argument("--out", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--exclusive-gpu-lease", action="store_true")
    p.add_argument("--allow-busy-cpu", action="store_true")
    p.add_argument("--lane-lock-path")
    p.add_argument("--machine", default="local")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("summarize")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("matrix")
    p.add_argument("--registry", required=True)
    p.add_argument("--run-dir", action="append")
    p.add_argument("--out", required=True)
    p.add_argument("--json-out")
    p.set_defaults(func=cmd_matrix)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except GuardError as error:
        print(f"guard refused: {error}", file=sys.stderr)
        return 3
    except IdentityError as error:
        print(f"identity mismatch: {error}", file=sys.stderr)
        return 4
    except QualifyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
