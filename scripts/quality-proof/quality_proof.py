#!/usr/bin/env python3
"""CLI for the inexact-candidate quality-proof harness."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from proof.common import ProofError, read_json, write_json
from proof.fixtures import make_synthetic_round
from proof.pipeline import prove_and_write, prove_round, verify_receipt
from proof.pins import compute_pins
from proof.plan import load_plan


def _summary(receipt):
    gates = receipt["gates"]
    passed = sum(1 for gate in gates if gate["passed"])
    lines = [
        f"verdict={receipt['verdict']}",
        f"evidence_kind={receipt['evidence_kind']} synthetic={receipt['synthetic']}",
        f"gates={passed}/{len(gates)} passed",
        f"receipt_sha256={receipt['receipt_sha256']}",
    ]
    if receipt["evidence_kind"] == "synthetic":
        lines.append("WARNING: synthetic harness self-test; never qualifies real weights")
    lines.append("quality_proven=%s on_ready=%s qualifies_real_weights=%s"
                 % (receipt["quality_proven"], receipt["on_ready"], receipt["qualifies_real_weights"]))
    for gate in gates:
        if not gate["passed"]:
            lines.append(f"FAILED_GATE {gate['name']}: observed={gate['observed']!r} limit={gate['limit']!r}")
    return "\n".join(lines) + "\n"


def cmd_validate_plan(args):
    plan = load_plan(args.plan)
    print(f"OK plan={plan['plan_id']} evidence_kind={plan['evidence_kind']} "
          f"model_type={plan['candidate']['model_type']} chip={plan['machine']['chip']} "
          f"flags={','.join(plan['candidate']['flags'])}")
    return 0


def cmd_pins(args):
    pins, extras = compute_pins(
        repo=args.repo,
        model=args.model,
        tokens=args.tokens,
        test_binary=args.test_binary,
        metallibs=args.metallib,
        mlx_swift_commit=args.mlx_swift_commit,
        model_revision=args.model_revision,
        tokenizer=args.tokenizer,
    )
    payload = {"pins": pins, "extras": extras}
    if args.out:
        write_json(args.out, pins)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def cmd_prove(args):
    receipt = prove_round(args.plan, args.round)
    if args.out:
        write_json(args.out, receipt)
    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        sys.stdout.write(_summary(receipt))
    all_pass = all(gate["passed"] for gate in receipt["gates"])
    return 0 if all_pass else 3


def cmd_verify_receipt(args):
    receipt = read_json(args.receipt)
    if bool(args.plan) != bool(args.round):
        raise ProofError("--plan and --round must be supplied together")
    verify_receipt(receipt, args.plan, args.round)
    print(f"OK receipt_sha256={receipt['receipt_sha256']} verdict={receipt['verdict']}")
    return 0


def cmd_make_synthetic(args):
    plan_path, round_dir = make_synthetic_round(args.out, variant=args.variant)
    if args.receipt:
        receipt = prove_and_write(plan_path, round_dir, args.receipt)
        sys.stdout.write(_summary(receipt))
        return 0 if all(gate["passed"] for gate in receipt["gates"]) else 3
    print(f"plan={plan_path} round={round_dir}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="quality_proof.py")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-plan", help="validate a plan schema and scope")
    validate.add_argument("--plan", required=True)
    validate.set_defaults(func=cmd_validate_plan)

    pins = sub.add_parser("pins", help="compute pinned real-lane identities")
    pins.add_argument("--repo", required=True)
    pins.add_argument("--model", required=True)
    pins.add_argument("--tokens", required=True)
    pins.add_argument("--test-binary", required=True)
    pins.add_argument("--metallib", action="append", required=True)
    pins.add_argument("--mlx-swift-commit", required=True)
    pins.add_argument("--model-revision", required=True)
    pins.add_argument("--tokenizer")
    pins.add_argument("--out")
    pins.set_defaults(func=cmd_pins)

    prove = sub.add_parser("prove", help="validate a round and write its deterministic receipt")
    prove.add_argument("--plan", required=True)
    prove.add_argument("--round", required=True)
    prove.add_argument("--out")
    prove.add_argument("--json", action="store_true")
    prove.set_defaults(func=cmd_prove)

    verify = sub.add_parser("verify-receipt", help="verify a receipt digest and optional fresh recomputation")
    verify.add_argument("--receipt", required=True)
    verify.add_argument("--plan")
    verify.add_argument("--round")
    verify.set_defaults(func=cmd_verify_receipt)

    synth = sub.add_parser("make-synthetic", help="generate a deterministic synthetic round for self-tests")
    synth.add_argument("--out", required=True)
    synth.add_argument("--variant", choices=("pass", "reject"), default="pass")
    synth.add_argument("--receipt")
    synth.set_defaults(func=cmd_make_synthetic)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ProofError as error:
        print(f"REFUSE: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
