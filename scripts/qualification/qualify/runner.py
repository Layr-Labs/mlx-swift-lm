"""Guarded ABBA execution of qualification plans."""
from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import time
from pathlib import Path

from .common import (
    GuardError,
    IdentityError,
    QualifyError,
    ValidationError,
    canonical_sha256,
    read_json,
    require,
    sha256_file,
    utc_now,
    write_json,
)
from .identity import (
    doctor_failures,
    hard_doctor_failures,
    host_snapshot,
    recheck_identity,
    verify_identity,
)
from .plan import abba_schedule, load_plan
from .receipts import campaign_command, validate_campaign_receipt, validate_command_output
from .stats import summarize_run

SCRUBBED_ENV_PREFIXES = ("DARKBLOOM_", "MLX_", "DYLD_", "MTL_", "METAL_")
LOCK_TTL_SECONDS = 4 * 3600
DEFAULT_LANE_LOCK_PATH = Path.home() / ".capy" / "work" / "bigbet-qualification-lane.lock"


def default_lane_lock_path():
    return Path(os.environ.get("QUALIFY_LANE_LOCK", str(DEFAULT_LANE_LOCK_PATH))).expanduser()


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_lock(lock_path, out_dir, owner="big-05"):
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "owner": owner,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "out_dir": str(Path(out_dir).resolve()),
        "created_at": utc_now(),
        "heartbeat_epoch": time.time(),
    }
    if lock_path.exists():
        try:
            existing = read_json(lock_path)
        except QualifyError:
            existing = {}
        host = existing.get("host")
        pid = existing.get("pid")
        heartbeat = existing.get("heartbeat_epoch", 0)
        stale = False
        if host == socket.gethostname() and isinstance(pid, int) and not _pid_alive(pid):
            stale = True
        elif isinstance(heartbeat, (int, float)) and time.time() - heartbeat > LOCK_TTL_SECONDS:
            stale = True
        if not stale:
            raise GuardError(f"lane lock already held at {lock_path}")
        try:
            lock_path.unlink()
        except OSError as error:
            raise GuardError(f"cannot clear stale lane lock: {error}") from error
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise GuardError("lane lock acquired concurrently; refusing to run") from error
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return lock_path


def heartbeat_lock(lock_path):
    try:
        payload = read_json(lock_path)
        payload["heartbeat_epoch"] = time.time()
        write_json(lock_path, payload)
    except QualifyError:
        return


def release_lock(lock_path):
    try:
        Path(lock_path).unlink()
    except FileNotFoundError:
        pass


def sanitized_environment(overrides):
    env = {}
    for key, value in os.environ.items():
        if key.startswith(SCRUBBED_ENV_PREFIXES):
            continue
        env[key] = value
    env.update(overrides)
    return env


def _run_process(argv, env, cwd, timeout_seconds):
    start = time.monotonic()
    stdout_path_handle = None
    process = subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()
        stdout, stderr = process.communicate()
    duration = time.monotonic() - start
    return {
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "duration_s": duration,
        "stdout": stdout,
        "stderr": stderr,
    }


def _substitute(argv, context_path, out_path):
    return [item.replace("{context}", str(context_path)).replace("{out}", str(out_path)) for item in argv]


def _preview(plan, out_dir):
    lines = [
        f"plan: {plan['plan_id']}",
        f"pinned sdk commit: {plan['sdk']['commit']}",
        f"pinned mlx-swift commit: {plan['sdk']['mlx_swift_commit']}",
        f"pinned model: {plan['model']['path']} rev {plan['model']['revision']}",
        f"output: {out_dir}",
    ]
    for cell in plan["cells"]:
        lines.append(f"cell {cell['id']} [{cell['bet']}/{cell['kind']}/{cell['driver']}] "
                     f"status={cell['status']} blocks={cell['blocks']}")
        if cell["status"] == "blocked":
            lines.append(f"  blocker: {cell['blocker']}")
            continue
        for item in abba_schedule(cell["blocks"], cell["warmup_samples"]):
            if item["warmup"]:
                label = f"warmup {item['arm']}"
            else:
                label = f"block {item['block']} pos {item['position']} arm {item['arm']}"
            lines.append(f"  {item['index']:02d} {label}")
        for arm_key in ("A", "B"):
            arm = cell["arms"][arm_key]
            if cell["driver"] == "benchcbv2-campaign":
                argv = campaign_command(plan, cell, arm, "<receipt>")
                lines.append(f"  {arm_key}: {shlex.join(argv)} env={json.dumps(arm['env'], sort_keys=True)}")
            else:
                lines.append(f"  {arm_key}: {shlex.join(arm['command'])} env={json.dumps(arm['env'], sort_keys=True)}")
    return "\n".join(lines) + "\n"


def _compact_identity(snapshot):
    return {
        "identity_sha256": snapshot["identity_sha256"],
        "sdk_commit": snapshot["sdk_commit"],
        "chip": snapshot["chip"],
        "mlx_swift_commit": snapshot["mlx_swift_commit"],
        "bench_revision": snapshot["bench_revision"],
        "bench_binary_sha256": snapshot["bench_binary_sha256"],
        "metallib_digest": snapshot["metallib_digest"],
        "metallib_files": [{"name": item["name"], "sha256": item["sha256"]} for item in snapshot["metallib_files"]],
        "model_revision": snapshot["model_revision"],
        "weights_sha256": snapshot["weights_sha256"],
        "prompt_sha256": snapshot["prompt_sha256"],
    }


def run_plan(plan_path, repo, out_dir, execute=False, exclusive_gpu_lease=False,
             allow_busy_cpu=False, machine="local", host_probe=None, lock_owner="big-05",
             lane_lock_path=None):
    require(machine == "local", "only --machine local is supported; remote lanes are metadata-only")
    plan = load_plan(plan_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_sha = canonical_sha256(plan)
    manifest = {
        "schema_version": 1,
        "kind": "bigbet_qualification_manifest",
        "created_at": utc_now(),
        "plan_id": plan["plan_id"],
        "plan_sha256": plan_sha,
        "plan": plan,
        "machine": "local",
        "execute": bool(execute),
        "identity": None,
        "identity_sha256": None,
        "allow_busy_cpu": bool(allow_busy_cpu),
        "busy_host_acknowledged": False,
        "lane_lock_path": str(Path(lane_lock_path).expanduser() if lane_lock_path else default_lane_lock_path()),
        "scrubbed_env_prefixes": list(SCRUBBED_ENV_PREFIXES),
    }
    write_json(out_dir / "manifest.json", manifest)
    preview = _preview(plan, out_dir)
    if not execute:
        (out_dir / "plan.txt").write_text(preview, encoding="utf-8")
        return 0, preview
    ready_cells = [cell for cell in plan["cells"] if cell["status"] == "ready"]
    has_gpu = any(cell["resource"] == "gpu" or cell["driver"] == "benchcbv2-campaign" for cell in ready_cells)
    if has_gpu and not exclusive_gpu_lease:
        raise GuardError("GPU cells require --exclusive-gpu-lease")
    probe = host_probe or host_snapshot
    snapshot_host = probe()
    failures = doctor_failures(snapshot_host)
    hard = hard_doctor_failures(snapshot_host)
    if hard:
        raise GuardError("doctor refused lane: " + "; ".join(hard))
    if failures and has_gpu:
        raise GuardError("doctor refused GPU lane: " + "; ".join(failures))
    if failures and not allow_busy_cpu:
        raise GuardError("busy host for CPU-light cells requires --allow-busy-cpu: " + "; ".join(failures))
    try:
        identity = verify_identity(plan, repo, chip=snapshot_host.get("chip"))
    except QualifyError as error:
        raise IdentityError(str(error)) from error
    manifest["identity"] = identity
    manifest["identity_sha256"] = identity["identity_sha256"]
    manifest["host_before"] = snapshot_host
    manifest["host_before_failures"] = failures
    manifest["busy_host_acknowledged"] = bool(failures and allow_busy_cpu and not has_gpu)
    write_json(out_dir / "manifest.json", manifest)
    samples_path = out_dir / "samples.jsonl"
    if samples_path.exists():
        samples_path.unlink()
    samples_path.touch()
    lock_target = Path(lane_lock_path).expanduser() if lane_lock_path else default_lane_lock_path()
    manifest["lane_lock_path"] = str(lock_target)
    write_json(out_dir / "manifest.json", manifest)
    lock_path = acquire_lock(lock_target, out_dir, owner=lock_owner)
    abort_reason = None
    try:
        for cell in plan["cells"]:
            if cell["status"] == "blocked":
                continue
            schedule = abba_schedule(cell["blocks"], cell["warmup_samples"])
            for item in schedule:
                arm_key = item["arm"]
                arm = cell["arms"][arm_key]
                sample_dir = out_dir / "raw" / cell["id"] / f"{item['index']:02d}-{arm_key}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                stdout_path = sample_dir / "stdout.txt"
                stderr_path = sample_dir / "stderr.txt"
                before = probe()
                before_failures = doctor_failures(before)
                before_hard = hard_doctor_failures(before)
                provider_during = bool(before.get("provider_blockers"))
                is_gpu_cell = cell["resource"] == "gpu" or cell["driver"] == "benchcbv2-campaign"
                busy_ack = bool(before_failures) and not is_gpu_cell and bool(allow_busy_cpu)
                if before_hard or (is_gpu_cell and before_failures) or (
                        before_failures and not is_gpu_cell and not allow_busy_cpu):
                    abort_reason = f"host guard failed before sample {item['index']}: " + "; ".join(
                        before_hard if before_hard else before_failures)
                    (out_dir / "abort.txt").write_text(abort_reason + "\n", encoding="utf-8")
                    break
                if cell["driver"] == "benchcbv2-campaign":
                    receipt_path = out_dir / "receipts" / cell["id"] / f"{item['index']:02d}-{arm_key}.json"
                    receipt_path.parent.mkdir(parents=True, exist_ok=True)
                    if receipt_path.exists():
                        receipt_path.unlink()
                    argv = campaign_command(plan, cell, arm, receipt_path, gpu_lock_owner=lock_owner)
                    context_path = None
                    out_path = receipt_path
                else:
                    context_path = sample_dir / "context.json"
                    out_path = sample_dir / "metrics.json"
                    if out_path.exists():
                        out_path.unlink()
                    context = {
                        "schema_version": 1,
                        "plan_id": plan["plan_id"],
                        "plan_sha256": plan_sha,
                        "cell": cell["id"],
                        "arm": arm_key,
                        "kind": cell["kind"],
                        "index": item["index"],
                        "warmup": item["warmup"],
                        "identity": _compact_identity(identity),
                    }
                    write_json(context_path, context)
                    argv = _substitute(arm["command"], context_path, out_path)
                    receipt_path = None
                env = sanitized_environment(arm["env"])
                result = _run_process(argv, env, out_dir, cell["timeout_seconds"])
                stdout_path.write_text(result["stdout"], encoding="utf-8")
                stderr_path.write_text(result["stderr"], encoding="utf-8")
                after = probe()
                after_failures = doctor_failures(after)
                after_hard = hard_doctor_failures(after)
                try:
                    recheck_identity(identity)
                    recheck_ok = True
                except QualifyError as error:
                    recheck_ok = False
                    recheck_error = str(error)
                else:
                    recheck_error = None
                valid = True
                validation_error = None
                extracted = None
                if result["timed_out"]:
                    valid = False
                    validation_error = "driver timed out"
                elif result["exit_code"] != 0:
                    valid = False
                    validation_error = f"driver exited {result['exit_code']}"
                elif not recheck_ok:
                    valid = False
                    validation_error = f"identity changed during run: {recheck_error}"
                else:
                    try:
                        if cell["driver"] == "benchcbv2-campaign":
                            extracted = validate_campaign_receipt(
                                receipt_path, plan, cell, arm, identity["bench_revision"])
                        else:
                            extracted = validate_command_output(out_path, context_path, cell, arm, arm_key, plan)
                    except QualifyError as error:
                        valid = False
                        validation_error = str(error)
                sample = {
                    "index": item["index"],
                    "cell": cell["id"],
                    "bet": cell["bet"],
                    "kind": cell["kind"],
                    "arm": arm_key,
                    "block": item["block"],
                    "position": item["position"],
                    "warmup": item["warmup"],
                    "started_at": utc_now(),
                    "duration_s": result["duration_s"],
                    "exit_code": result["exit_code"],
                    "timed_out": result["timed_out"],
                    "valid": valid,
                    "validation_error": validation_error,
                    "identity_sha256": identity["identity_sha256"],
                    "chip": identity["chip"],
                    "identity_recheck_ok": recheck_ok,
                    "host_load_before": before.get("load_per_core"),
                    "host_load_after": after.get("load_per_core"),
                    "host_before_failures": before_failures,
                    "host_after_failures": after_failures,
                    "provider_blocker_during": provider_during,
                    "allow_busy_cpu": bool(allow_busy_cpu),
                    "busy_host_acknowledged": busy_ack,
                    "env_overrides": arm["env"],
                    "argv": argv,
                    "receipt_path": str(receipt_path.relative_to(out_dir)) if receipt_path else None,
                    "raw_stdout": str(stdout_path.relative_to(out_dir)),
                    "raw_stderr": str(stderr_path.relative_to(out_dir)),
                }
                if extracted is not None:
                    sample.update(extracted)
                else:
                    sample.update({
                        "metrics": {},
                        "token_sha256": None,
                        "aux_token_sha256": None,
                        "prompt_token_sha256": None,
                        "first_divergence_present": False,
                        "route_summary": "",
                        "feature_route_ok": False,
                        "missing_route_tokens": [],
                        "token_sha256_cold": None,
                        "token_sha256_hit": None,
                    })
                with open(samples_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(sample, sort_keys=True) + "\n")
                heartbeat_lock(lock_path)
                if not valid:
                    abort_reason = f"sample {item['index']} invalid: {validation_error}"
                    (out_dir / "abort.txt").write_text(abort_reason + "\n", encoding="utf-8")
                    break
                is_gpu_cell = cell["resource"] == "gpu" or cell["driver"] == "benchcbv2-campaign"
                if after_hard or (is_gpu_cell and after_failures) or (
                        after_failures and not is_gpu_cell and not allow_busy_cpu):
                    abort_reason = f"host guard failed after sample {item['index']}: " + "; ".join(
                        after_hard if after_hard else after_failures)
                    (out_dir / "abort.txt").write_text(abort_reason + "\n", encoding="utf-8")
                    break
            if abort_reason:
                break
    finally:
        release_lock(lock_path)
        if samples_path.exists():
            summarize_run(out_dir)
    if abort_reason:
        return 1, abort_reason
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    return (0 if summary["all_validated"] else 1), (out_dir / "summary.md").read_text(encoding="utf-8")
