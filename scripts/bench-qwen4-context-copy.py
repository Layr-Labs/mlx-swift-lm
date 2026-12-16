#!/usr/bin/env python3
"""Paired ABBA harness for Qwen4's context-copy prompt-lookup drafter.

Runs the companion provider's runtime-generation benchmark once per prompt and
per environment arm, in a fresh process for each cell (the SDK reads
`DARKBLOOM_QWEN4_MTP_CONTEXT_COPY` once per process). The two arms are the
shipped default (variable unset; on for `qwen4_moe*` targets) and the parent
path (`DARKBLOOM_QWEN4_MTP_CONTEXT_COPY=0`). Every arm runs the production CBv2
slot with embedded MTP enabled.

For each prompt the harness checks that the generated token IDs are identical
across arms and repeats under .exact acceptance (the built-in default), for
greedy and fixed-seed sampled rows alike: the target verifies drafts and the
keyed sampler draws per output index. Only .typical acceptance is non-exact
(greedy still exact; sampled rows not token-identical). The harness validates
model/backend/weight/runtime constancy, excludes failed cells from stats while
keeping a partial summary, derives acceptance/timing metrics and 95% bootstrap
CIs, gates on a copy witness, scrubs inherited DARKBLOOM_* variables (including
DARKBLOOM_MTP_ACCEPTANCE), and records host diagnostics, provenance pins and
peak RSS. See docs/qwen4/context-copy-bench.md for the measurement protocol
and statistical decision rule.

The default command is:

  darkbloom benchmark --runtime-generation --runtime-mtp --runtime-concurrency 1
      --kv-backend paged --model qwen4-35b-a3b --max-tokens 256
      --runtime-prompt-file <prompt> --runtime-prompt-date <date>

Use --mode generation for the single-request report (exact per-request MTP
metrics, no warmup batch) or --bench-cmd to substitute another invocation that
prints one of the two provider JSON report schemas.

`--self-test` exercises parsing, ABBA ordering, guard/env handling, run
validation, parity, bootstrap statistics and summary logic end to end against a
stub benchmark command; it needs no model, GPU or provider build.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
import platform
import random
import re
import shlex
import signal
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INVALID_RUN = 3
EXIT_PARITY = 4
EXIT_GUARD = 5
EXIT_BENCH = 6

ARMS = ("default", "off")
SWITCH_KEY = "DARKBLOOM_QWEN4_MTP_CONTEXT_COPY"
CONTENT_COPY_FALLBACK = "context_copy"

DEFAULT_MODEL = "qwen4-35b-a3b"
DEFAULT_MAX_TOKENS = 256
DEFAULT_TIMEOUT = 1800
DEFAULT_LOCK_FILE = str(Path(tempfile.gettempdir()) / "darkbloom-gpu-bench.lock")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261216
MIN_DECISION_PROMPTS_PER_STRATUM = 20


class HarnessError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(json.dumps(value, sort_keys=True, separators=(",", ":")))


def median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value == value and abs(value) != float("inf"):
        return float(value)
    return None


def percentile(sorted_values: list[float], fraction: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def bootstrap_median_ci(
    values: list[float],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> list[float] | None:
    clean = [float(value) for value in values if value is not None and value == value]
    if len(clean) < 2:
        return None
    rng = random.Random(seed)
    medians: list[float] = []
    for _ in range(resamples):
        sample = rng.choices(clean, k=len(clean))
        medians.append(float(statistics.median(sample)))
    medians.sort()
    return [percentile(medians, 0.025), percentile(medians, 0.975)]


def run_order(cycle: int) -> list[tuple[str, str]]:
    """ABBA (even cycles) / BAAB (odd cycles) arms with a position label."""
    arms = ["default", "off", "off", "default"]
    if cycle % 2 == 1:
        arms = ["off", "default", "default", "off"]
    return [(arm, f"p{index}") for index, arm in enumerate(arms)]


# MARK: - Prompt discovery


@dataclasses.dataclass(frozen=True)
class PromptCase:
    path: Path
    stratum: str
    prompt_id: str


SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def discover_prompts(args: argparse.Namespace) -> list[PromptCase]:
    files: list[Path] = []
    for entry in args.prompt or []:
        path = Path(entry).expanduser().resolve()
        if not path.is_file():
            raise HarnessError(f"prompt file does not exist: {path}", EXIT_USAGE)
        files.append(path)
    if args.prompts_dir:
        directory = Path(args.prompts_dir).expanduser().resolve()
        if not directory.is_dir():
            raise HarnessError(f"prompts directory does not exist: {directory}", EXIT_USAGE)
        found = sorted(path.resolve() for path in directory.rglob("*.txt"))
        if not found:
            raise HarnessError(f"no .txt prompt files under {directory}", EXIT_USAGE)
        files.extend(found)
    if not files:
        raise HarnessError("provide --prompts-dir or at least one --prompt", EXIT_USAGE)
    cases: list[PromptCase] = []
    seen: set[str] = set()
    for path in files:
        stem = path.stem
        if args.stratum:
            stratum = args.stratum
            prompt_id = stem
        elif "__" in stem:
            stratum, prompt_id = stem.split("__", 1)
        else:
            stratum, prompt_id = "default", stem
        if not stratum or not prompt_id or not SAFE_NAME.fullmatch(stratum) or not SAFE_NAME.fullmatch(prompt_id):
            raise HarnessError(
                f"invalid stratum or prompt id (use letters, digits, ._- only): {path.name}",
                EXIT_USAGE,
            )
        if path.stat().st_size > 4 << 20:
            raise HarnessError(f"prompt file exceeds 4 MiB: {path}", EXIT_USAGE)
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise HarnessError(f"prompt file is not UTF-8: {path}", EXIT_USAGE) from error
        if not text.strip():
            raise HarnessError(f"prompt file is empty: {path}", EXIT_USAGE)
        key = f"{stratum}/{prompt_id}"
        if key in seen:
            raise HarnessError(f"duplicate prompt id: {key}", EXIT_USAGE)
        seen.add(key)
        cases.append(PromptCase(path=path, stratum=stratum, prompt_id=prompt_id))
    return cases


# MARK: - Guard, lock and environment


GUARD_EXACT_NAMES = frozenset({
    "darkbloom", "darkbloom-dev", "darkbloom-watchdog", "darkbloom-fan-helper",
    "darkbloom-publish", "darkbloom-enclave", "omlx", "omlx-server", "omlx-serve",
})


def _basename(token: str) -> str:
    cleaned = token.strip().strip("\"'")
    return cleaned.rsplit("/", 1)[-1]


def matches_guard_process(comm: str, argv: str) -> bool:
    """True for a provider/oMLX executable, not for paths that merely contain
    the word (e.g. a log under ~/darkbloom-work/) or for a benchmark script."""
    tokens = argv.split()
    if not tokens:
        return False
    comm_name = _basename(comm).lower()
    argv0 = _basename(tokens[0]).lower()
    for name in (comm_name, argv0):
        if not name:
            continue
        if name in GUARD_EXACT_NAMES:
            return True
        if name.startswith("darkbloom-") or name.startswith("omlx"):
            return True
    for token in tokens[1:]:
        base = _basename(token)
        if base in GUARD_EXACT_NAMES or base == "oMLX":
            return True
    return False


def _ancestor_pids() -> set[int]:
    pids: set[int] = set()
    pid = os.getpid()
    while pid > 0 and pid not in pids:
        pids.add(pid)
        try:
            out = subprocess.run(
                ["ps", "-o", "ppid=", "-p", str(pid)],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
            pid = int(out.split()[0]) if out else 0
        except (OSError, ValueError, subprocess.SubprocessError):
            break
    return pids


def guard_check(allow_contended: bool) -> str:
    try:
        result = subprocess.run(
            ["ps", "-axo", "pid=,comm=,args="], capture_output=True, text=True, timeout=15
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise HarnessError(f"guard check failed: {error}", EXIT_GUARD) from error
    ancestors = _ancestor_pids()
    matches: list[str] = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in ancestors:
            continue
        comm, argv = parts[1], parts[2]
        if matches_guard_process(comm, argv):
            matches.append(f"pid {pid} {_basename(argv.split()[0])}")
    if matches and not allow_contended:
        raise HarnessError(
            "running darkbloom/omlx provider process found "
            "(stop it or use --allow-contended): " + "; ".join(matches[:3]),
            EXIT_GUARD,
        )
    return "clear" if not matches else f"contended: {len(matches)} provider process(es)"


class FileLock:
    def __init__(self, path: Path, enabled: bool) -> None:
        self.path = path
        self.enabled = enabled
        self.handle: Any = None

    def __enter__(self) -> "FileLock":
        if not self.enabled:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.handle.close()
            self.handle = None
            raise HarnessError(f"lock is held by another job: {self.path}", EXIT_GUARD) from error
        return self

    def __exit__(self, *_: Any) -> None:
        if self.handle is not None:
            try:
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            finally:
                self.handle.close()
                self.handle = None


def host_lock_check(path: str | None) -> None:
    if path and Path(path).exists():
        raise HarnessError(f"host lock present: {path}", EXIT_GUARD)


def build_env(args: argparse.Namespace, arm: str, extra_env: list[str]) -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("DARKBLOOM_"):
            env.pop(key)
    env["MLX_ENABLE_TF32"] = "0"
    if arm == "off":
        env[SWITCH_KEY] = "0"
    elif arm == "on":
        env[SWITCH_KEY] = "1"
    elif arm != "default":
        raise HarnessError(f"unknown arm: {arm}", EXIT_USAGE)
    if args.home:
        env["HOME"] = str(Path(args.home).expanduser().resolve())
    for entry in extra_env:
        if "=" not in entry:
            raise HarnessError(f"--env expects KEY=VALUE, got: {entry}", EXIT_USAGE)
        key, value = entry.split("=", 1)
        if key == SWITCH_KEY:
            raise HarnessError(
                f"--env must not set {SWITCH_KEY}; the harness owns the arms", EXIT_USAGE
            )
        if key == "MLX_ENABLE_TF32" and value != "0":
            raise HarnessError("--env must not enable MLX_ENABLE_TF32", EXIT_USAGE)
        env[key] = value
    return env


def env_controls(args: argparse.Namespace, extra_env: list[str]) -> dict[str, Any]:
    scrubbed = sorted(key for key in os.environ if key.startswith("DARKBLOOM_"))
    applied = {
        entry.split("=", 1)[0]: entry.split("=", 1)[1]
        for entry in extra_env
    }
    return {
        "scrubbed_inherited_darkbloom_keys": scrubbed,
        "forced_defaults": {"MLX_ENABLE_TF32": "0"},
        "extra_env": applied,
        "arm_env": {"default": f"{SWITCH_KEY} unset", "off": f"{SWITCH_KEY}=0"},
    }


def default_bench_argv(
    args: argparse.Namespace, prompt_file: Path, render_date: str
) -> list[str]:
    argv = [args.darkbloom_bin, "benchmark"]
    if args.config:
        argv.extend(["-c", args.config])
    argv.extend(
        [
            "--runtime-generation",
            "--runtime-mtp",
            "--kv-backend",
            "paged",
            "--model",
            args.model,
            "--max-tokens",
            str(args.max_tokens),
            "--runtime-prompt-file",
            str(prompt_file),
            "--runtime-prompt-date",
            render_date,
        ]
    )
    if args.mode == "concurrency":
        argv.extend(["--runtime-concurrency", "1"])
    return argv


def apply_template(
    template: list[str], args: argparse.Namespace, prompt_file: Path, render_date: str
) -> list[str]:
    replacements = {
        "model": args.model,
        "max_tokens": str(args.max_tokens),
        "prompt_file": str(prompt_file),
        "render_date": render_date,
        "mode": args.mode,
        "darkbloom_bin": args.darkbloom_bin,
    }
    argv: list[str] = []
    for token in template:
        if token == "{config_args}":
            if args.config:
                argv.extend(["-c", args.config])
            continue
        expanded = token
        for key, value in replacements.items():
            expanded = expanded.replace("{" + key + "}", value)
        argv.append(expanded)
    return argv


def bench_argv(args: argparse.Namespace, prompt_file: Path, render_date: str) -> list[str]:
    if args.bench_cmd:
        template = shlex.split(args.bench_cmd)
        argv = apply_template(template, args, prompt_file, render_date)
    else:
        argv = default_bench_argv(args, prompt_file, render_date)
    if args.nice and shutil.which("taskpolicy"):
        argv = ["taskpolicy", "-b", "nice", "-n", "19"] + argv
    return argv


# MARK: - Report parsing


def parse_json_output(stdout: str) -> Any:
    text = stdout.strip()
    if not text:
        raise ValueError("benchmark produced empty stdout")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def extract_mtp(report: dict[str, Any], default_active: bool) -> dict[str, Any]:
    raw = report.get("mtpMetrics")
    if not isinstance(raw, dict):
        raw = {}
    rounds = int(raw.get("rounds") or 0)
    proposed = int(raw.get("proposedTokens") or 0)
    accepted = int(raw.get("acceptedDraftTokens") or 0)
    committed = int(raw.get("committedTokens") or 0)
    fallbacks = raw.get("controllerFallbacks")
    if not isinstance(fallbacks, dict):
        fallbacks = {}
    depth = raw.get("depthSelections")
    if not isinstance(depth, dict):
        depth = {}
    skipped = raw.get("skippedRows")
    if not isinstance(skipped, dict):
        skipped = {}
    total_round_ns = raw.get("totalRoundWallTimeNanos")
    active = raw.get("active")
    if not isinstance(active, bool):
        active = bool(default_active)
    return {
        "active": active,
        "verification_mode": raw.get("verificationMode"),
        "inactive_reason": raw.get("inactiveReason"),
        "rounds": rounds,
        "seed_rows": int(raw.get("seedRows") or 0),
        "proposed_tokens": proposed,
        "accepted_tokens": accepted,
        "committed_tokens": committed,
        "acceptance_rate": (accepted / proposed) if proposed > 0 else None,
        "accepted_per_round": (accepted / rounds) if rounds > 0 else None,
        "committed_per_round": (committed / rounds) if rounds > 0 else None,
        "proposed_per_round": (proposed / rounds) if rounds > 0 else None,
        "acceptance_by_position": raw.get("acceptanceByPosition") or [],
        "conditional_acceptance": raw.get("conditionalAcceptance") or [],
        "controller_fallbacks": fallbacks,
        "copy_rounds": int(fallbacks.get(CONTENT_COPY_FALLBACK) or 0),
        "depth_selections": depth,
        "skipped_rows": skipped,
        "prefold_windows": raw.get("prefoldWindows"),
        "total_round_wall_time_nanos": total_round_ns,
        "cost_inputs": raw.get("costInputs") or [],
    }


def normalize_report(report: dict[str, Any]) -> dict[str, Any]:
    """Normalize the runtime-generation and runtime-concurrency report schemas."""
    if not isinstance(report, dict):
        raise ValueError("benchmark report is not a JSON object")
    scope = report.get("scope")
    failures: list[str] = []
    if isinstance(report.get("cells"), list):
        cells = report["cells"]
        if report.get("refusedCells"):
            failures.append(f"refused cells: {len(report['refusedCells'])}")
        one = [cell for cell in cells if cell.get("batchSize") == 1]
        if not one:
            raise ValueError("runtime-concurrency report has no B=1 cell")
        cell = one[0]
        rows = cell.get("rows") or []
        if not rows:
            raise ValueError("runtime-concurrency B=1 cell has no rows")
        row = rows[0]
        cell_failures = cell.get("failures") or []
        failures.extend(str(item) for item in cell_failures)
        tokens = [int(token) for token in row.get("generatedTokens") or []]
        completion = len(tokens)
        ttft = finite_number(row.get("firstTokenMs"))
        decode_tps = finite_number(row.get("decodeTokensPerSecond"))
        total_ms = None
        if ttft is not None and decode_tps is not None and decode_tps > 0 and completion >= 2:
            total_ms = ttft + (completion - 1) * 1000.0 / decode_tps
        e2e_tps = (
            completion * 1000.0 / total_ms
            if total_ms is not None and total_ms > 0 and completion > 0
            else None
        )
        mtp = extract_mtp({"mtpMetrics": cell.get("mtpMetrics")}, bool(cell.get("mtpActive")))
        return {
            "scope": scope or "production_runtime_concurrency",
            "model_id": report.get("modelID"),
            "weight_hash": report.get("verifiedModelAggregateSHA256"),
            "runtime_identity": report.get("runtimeIdentity") or {},
            "render_date": report.get("renderDate"),
            "resolved_backend": cell.get("resolvedBackend"),
            "kv_quantization": cell.get("kvQuantization"),
            "kv_checkpoint_quantization": cell.get("kvCheckpointQuantization"),
            "prompt_token_count": row.get("promptTokenCount"),
            "prompt_sha256": row.get("promptTokensSHA256") or report.get("promptSHA256"),
            "prompt_tokens": None,
            "completion_tokens": completion,
            "generated_tokens": tokens,
            "generated_sha256": sha256_json(tokens),
            "finish_reason": row.get("finishReason"),
            "ttft_ms": ttft,
            "total_ms": total_ms,
            "decode_tps": decode_tps,
            "e2e_tps": e2e_tps,
            "e2e_tps_source": "derived_from_ttft_and_decode_tps",
            "peak_mlx_memory_bytes": finite_number(report.get("peakMLXMemoryBytes")),
            "peak_mlx_memory_bytes_source": "not_reported_by_runtime_concurrency_schema",
            "mtp_requested": bool(report.get("mtpRequested")),
            "mtp_active": bool(cell.get("mtpActive")),
            "mtp": mtp,
            "sampling": report.get("sampling"),
            "warmup_note": "concurrency cell MTP metrics include its warmup batch",
            "failures": failures,
            "text_present": False,
        }
    if isinstance(report.get("generatedTokens"), list):
        tokens = [int(token) for token in report["generatedTokens"]]
        completion = int(report.get("completionTokenCount") or len(tokens))
        ttft = finite_number(report.get("firstTokenMilliseconds"))
        total_ms = finite_number(report.get("totalMilliseconds"))
        decode_tps = None
        if ttft is not None and total_ms is not None and total_ms > ttft and completion >= 2:
            decode_tps = (completion - 1) * 1000.0 / (total_ms - ttft)
        e2e_tps = (
            completion * 1000.0 / total_ms
            if total_ms is not None and total_ms > 0 and completion > 0
            else None
        )
        mtp = extract_mtp(report, bool(report.get("mtpActive")))
        return {
            "scope": scope or "production_runtime_generation",
            "model_id": report.get("modelID"),
            "weight_hash": report.get("verifiedModelAggregateSHA256"),
            "runtime_identity": report.get("runtimeIdentity") or {},
            "render_date": report.get("renderDate"),
            "resolved_backend": report.get("resolvedBackend"),
            "kv_quantization": report.get("kvQuantization"),
            "kv_checkpoint_quantization": report.get("kvCheckpointQuantization"),
            "prompt_token_count": report.get("promptTokenCount"),
            "prompt_sha256": report.get("promptSHA256"),
            "prompt_tokens": report.get("promptTokens"),
            "completion_tokens": completion,
            "generated_tokens": tokens,
            "generated_sha256": sha256_json(tokens),
            "finish_reason": report.get("finishReason"),
            "ttft_ms": ttft,
            "total_ms": total_ms,
            "decode_tps": decode_tps,
            "e2e_tps": e2e_tps,
            "e2e_tps_source": "measured_total_ms",
            "peak_mlx_memory_bytes": finite_number(report.get("peakMLXMemoryBytes")),
            "peak_mlx_memory_bytes_source": "provider_runtime_generation_report",
            "mtp_requested": bool(report.get("mtpRequested")),
            "mtp_active": bool(report.get("mtpActive")),
            "mtp": mtp,
            "sampling": None,
            "warmup_note": None,
            "failures": failures,
            "text_present": "text" in report,
        }
    raise ValueError("unrecognized benchmark report schema (no generatedTokens or cells)")


# MARK: - Run loop


def time_wrapper() -> list[str]:
    candidate = "/usr/bin/time" if Path("/usr/bin/time").exists() else shutil.which("time")
    if not candidate:
        return []
    flag = "-l" if sys.platform == "darwin" else "-v"
    return [candidate, flag]


def parse_peak_rss_bytes(stderr: str) -> int | None:
    match = re.search(r"(?m)^\s*(\d+)\s+maximum resident set size", stderr)
    if match:
        return int(match.group(1))
    match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    if match:
        return int(match.group(1)) * 1024
    match = re.search(r"(?m)^\s*(\d+)\s+peak memory footprint", stderr)
    if match:
        return int(match.group(1))
    return None


def run_bench(
    argv: list[str], env: dict[str, str], timeout: int, cwd: str | None
) -> tuple[str, str, int, int | None]:
    wrapped = time_wrapper() + argv
    try:
        process = subprocess.Popen(
            wrapped,
            env=env,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as error:
        raise HarnessError(f"benchmark could not start: {error}", EXIT_BENCH) from error
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            process.kill()
        process.communicate()
        raise HarnessError(
            f"benchmark timed out after {timeout}s: {shlex.join(argv)}", EXIT_BENCH
        ) from error
    return stdout or "", stderr or "", process.returncode, parse_peak_rss_bytes(stderr or "")


def validate_run(record: dict[str, Any], expected_model: str, expected_backend: str) -> list[str]:
    reasons: list[str] = []
    if record["failures"]:
        reasons.extend(record["failures"])
    if record.get("model_id") != expected_model:
        reasons.append(f"modelID {record.get('model_id')!r} != expected {expected_model!r}")
    backend = record.get("resolved_backend")
    if not isinstance(backend, str) or backend.lower() != expected_backend.lower():
        reasons.append(f"resolvedBackend {backend!r} != expected {expected_backend!r}")
    if not record.get("weight_hash"):
        reasons.append("verifiedModelAggregateSHA256 missing")
    if not record["mtp_requested"]:
        reasons.append("mtpRequested is false")
    if not record["mtp_active"]:
        reasons.append("mtpActive is false")
    mtp = record["mtp"]
    if not mtp["active"]:
        reasons.append(f"MTP inactive: {mtp.get('inactive_reason')}")
    if mtp["rounds"] <= 0:
        reasons.append("MTP rounds == 0")
    if mtp["proposed_tokens"] <= 0:
        reasons.append("MTP proposedTokens == 0")
    if record["completion_tokens"] <= 0:
        reasons.append("no generated tokens")
    if record["decode_tps"] is None or record["decode_tps"] <= 0:
        reasons.append("decode TPS missing or non-positive")
    if record["ttft_ms"] is None or record["ttft_ms"] <= 0:
        reasons.append("TTFT missing or non-positive")
    return reasons


def compare_runs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact token identity across every arm and repeat for one prompt."""
    records = [record for record in records if "generated_tokens" in record]
    if not records:
        return {"prompt_parity": "pass", "mismatches": []}
    baseline = next(
        (record for record in records if record["arm"] == "default"), records[0]
    )
    mismatches: list[dict[str, Any]] = []
    for record in records:
        if record["generated_tokens"] != baseline["generated_tokens"]:
            first_diff = next(
                (
                    index
                    for index, (left, right) in enumerate(
                        zip(baseline["generated_tokens"], record["generated_tokens"])
                    )
                    if left != right
                ),
                min(len(baseline["generated_tokens"]), len(record["generated_tokens"])),
            )
            mismatches.append(
                {
                    "arm": record["arm"],
                    "cycle": record["cycle"],
                    "position": record["position"],
                    "first_diff_index": first_diff,
                    "baseline_length": len(baseline["generated_tokens"]),
                    "run_length": len(record["generated_tokens"]),
                    "baseline_token": baseline["generated_tokens"][first_diff]
                    if first_diff < len(baseline["generated_tokens"])
                    else None,
                    "run_token": record["generated_tokens"][first_diff]
                    if first_diff < len(record["generated_tokens"])
                    else None,
                }
            )
        if record["completion_tokens"] != baseline["completion_tokens"]:
            mismatches.append(
                {
                    "arm": record["arm"],
                    "cycle": record["cycle"],
                    "position": record["position"],
                    "completion_tokens": record["completion_tokens"],
                    "baseline_completion_tokens": baseline["completion_tokens"],
                }
            )
        if record["finish_reason"] != baseline["finish_reason"]:
            mismatches.append(
                {
                    "arm": record["arm"],
                    "cycle": record["cycle"],
                    "position": record["position"],
                    "finish_reason": record["finish_reason"],
                    "baseline_finish_reason": baseline["finish_reason"],
                }
            )
        if record.get("prompt_sha256") and baseline.get("prompt_sha256"):
            if record["prompt_sha256"] != baseline["prompt_sha256"]:
                mismatches.append(
                    {
                        "arm": record["arm"],
                        "cycle": record["cycle"],
                        "position": record["position"],
                        "prompt_sha256_mismatch": True,
                    }
                )
        if record.get("prompt_tokens") and baseline.get("prompt_tokens"):
            if record["prompt_tokens"] != baseline["prompt_tokens"]:
                mismatches.append(
                    {
                        "arm": record["arm"],
                        "cycle": record["cycle"],
                        "position": record["position"],
                        "prompt_tokens_mismatch": True,
                    }
                )
    return {"prompt_parity": "pass" if not mismatches else "fail", "mismatches": mismatches}


def aggregate_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    records = [record for record in records if record.get("valid", False)]

    def summarize_subset(subset: list[dict[str, Any]]) -> dict[str, Any]:
        decode_values = [r["decode_tps"] for r in subset if r["decode_tps"] is not None]
        e2e_values = [r["e2e_tps"] for r in subset if r["e2e_tps"] is not None]
        ttft_values = [r["ttft_ms"] for r in subset if r["ttft_ms"] is not None]
        return {
            "runs": len(subset),
            "decode_tps_median": median(decode_values),
            "decode_tps_ci95": bootstrap_median_ci(decode_values),
            "decode_tps_min": min(decode_values) if decode_values else None,
            "decode_tps_max": max(decode_values) if decode_values else None,
            "e2e_tps_median": median(e2e_values),
            "e2e_tps_ci95": bootstrap_median_ci(e2e_values),
            "ttft_ms_median": median(ttft_values),
            "ttft_ms_min": min(ttft_values) if ttft_values else None,
            "ttft_ms_max": max(ttft_values) if ttft_values else None,
            "total_ms_median": median(
                [r["total_ms"] for r in subset if r["total_ms"] is not None]
            ),
            "completion_tokens_median": median(
                [float(r["completion_tokens"]) for r in subset]
            ),
            "acceptance_rate_median": median(
                [
                    r["mtp"]["acceptance_rate"]
                    for r in subset
                    if r["mtp"]["acceptance_rate"] is not None
                ]
            ),
            "accepted_per_round_median": median(
                [
                    r["mtp"]["accepted_per_round"]
                    for r in subset
                    if r["mtp"]["accepted_per_round"] is not None
                ]
            ),
            "committed_per_round_median": median(
                [
                    r["mtp"]["committed_per_round"]
                    for r in subset
                    if r["mtp"]["committed_per_round"] is not None
                ]
            ),
            "rounds_median": median([float(r["mtp"]["rounds"]) for r in subset]),
            "copy_rounds_median": median([float(r["mtp"]["copy_rounds"]) for r in subset]),
            "copy_rounds_total": sum(r["mtp"]["copy_rounds"] for r in subset),
            "copy_round_share": (
                sum(r["mtp"]["copy_rounds"] for r in subset)
                / sum(r["mtp"]["rounds"] for r in subset)
                if sum(r["mtp"]["rounds"] for r in subset) > 0
                else None
            ),
        }

    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_stratum.setdefault(record["stratum"], []).append(record)

    strata: dict[str, Any] = {}
    ratio_keys = ("decode_tps", "e2e_tps", "ttft_ms", "acceptance_rate", "committed_per_round")
    paired_ratios_all: dict[str, list[float]] = {key: [] for key in ratio_keys}
    for stratum, subset in sorted(by_stratum.items()):
        arm_stats = {
            arm: summarize_subset([r for r in subset if r["arm"] == arm]) for arm in ARMS
        }
        pairs: dict[str, dict[str, float]] = {}
        prompts = sorted({r["prompt_id"] for r in subset})
        for prompt_id in prompts:
            prompt_runs = [r for r in subset if r["prompt_id"] == prompt_id]
            default_runs = [r for r in prompt_runs if r["arm"] == "default"]
            off_runs = [r for r in prompt_runs if r["arm"] == "off"]
            if not default_runs or not off_runs:
                continue
            default_stats = summarize_subset(default_runs)
            off_stats = summarize_subset(off_runs)
            ratio: dict[str, float] = {}
            for key in ratio_keys:
                numerator = default_stats.get(f"{key}_median")
                denominator = off_stats.get(f"{key}_median")
                if numerator is not None and denominator is not None and denominator > 0:
                    ratio[key] = numerator / denominator
            pairs[prompt_id] = ratio
            for key, value in ratio.items():
                paired_ratios_all[key].append(value)
        strata[stratum] = {
            "prompts": len(prompts),
            "arms": arm_stats,
            "paired_ratios_default_over_off": pairs,
            "paired_ratio_median": {
                key: median([ratio[key] for ratio in pairs.values() if key in ratio])
                for key in ratio_keys
            },
            "paired_ratio_median_ci95": {
                key: bootstrap_median_ci([ratio[key] for ratio in pairs.values() if key in ratio])
                for key in ratio_keys
            },
            "paired_prompt_count": {
                key: sum(1 for ratio in pairs.values() if key in ratio) for key in ratio_keys
            },
        }
    overall = {
        "runs": len(records),
        "arms": {
            arm: summarize_subset([r for r in records if r["arm"] == arm]) for arm in ARMS
        },
        "paired_ratio_median": {
            key: median(values) for key, values in paired_ratios_all.items()
        },
        "paired_ratio_median_ci95": {
            key: bootstrap_median_ci(values) for key, values in paired_ratios_all.items()
        },
        "paired_prompt_count": {key: len(values) for key, values in paired_ratios_all.items()},
    }
    return {"strata": strata, "overall": overall}


def format_metric(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Qwen4 context-copy ABBA summary",
        "",
        f"- Generated (UTC): {summary['generated_at']}",
        f"- Model: `{summary['model_id']}`",
        f"- Weight aggregate SHA-256: `{summary['weight_hash']}`",
        f"- Mode: {summary['mode']}  max_tokens: {summary['max_tokens']}  cycles: {summary['cycles']}",
        f"- Arms: default = `{SWITCH_KEY}` unset; off = `{SWITCH_KEY}=0`",
        f"- Token identity: **{summary['parity']}** across every arm and repeat under .exact acceptance "
        "(greedy and fixed-seed sampled; inherited DARKBLOOM_MTP_ACCEPTANCE scrubbed)",
        "",
        "| stratum | prompts | runs | decode TPS off | decode TPS default | paired ratio [95% CI] | TTFT ms off | TTFT ms default | accept off | accept default | copy rounds (default) | copy share (default) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stratum in sorted(summary["strata"]):
        entry = summary["strata"][stratum]
        off = entry["arms"]["off"]
        on = entry["arms"]["default"]
        ratio = entry["paired_ratio_median"].get("decode_tps")
        ratio_ci = (entry.get("paired_ratio_median_ci95") or {}).get("decode_tps")
        ratio_text = format_metric(ratio, 3)
        if ratio_ci:
            ratio_text += f" [{format_metric(ratio_ci[0], 3)}, {format_metric(ratio_ci[1], 3)}]"
        lines.append(
            "| {stratum} | {prompts} | {runs} | {off_tps} | {on_tps} | {ratio} | {off_ttft} | {on_ttft} | {off_acc} | {on_acc} | {copy_total} | {copy_share} |".format(
                stratum=stratum,
                prompts=entry["prompts"],
                runs=off["runs"] + on["runs"],
                off_tps=format_metric(off["decode_tps_median"], 1),
                on_tps=format_metric(on["decode_tps_median"], 1),
                ratio=ratio_text,
                off_ttft=format_metric(off["ttft_ms_median"], 0),
                on_ttft=format_metric(on["ttft_ms_median"], 0),
                off_acc=format_metric(off["acceptance_rate_median"], 3),
                on_acc=format_metric(on["acceptance_rate_median"], 3),
                copy_total=on["copy_rounds_total"],
                copy_share=format_metric(on["copy_round_share"], 3),
            )
        )
    overall = summary["overall"]
    off, on = overall["arms"]["off"], overall["arms"]["default"]
    manifest = summary.get("manifest", {})
    host = manifest.get("host") or {}
    pins = manifest.get("pins") or {}
    witness = summary.get("copy_witness") or {}
    statistics = summary.get("statistics") or {}
    overall_ci = overall.get("paired_ratio_median_ci95") or {}
    thermal = (host.get("thermal") or "").replace("\n", "; ")[:240] or None
    lines.extend(
        [
            "",
            f"- Host: {manifest.get('host', {}).get('nodename')} chip={host.get('chip')} "
            f"memory_bytes={host.get('memory_bytes')} os={host.get('os_version')} "
            f"loadavg={host.get('loadavg')} uptime={host.get('uptime')} "
            f"disk_free_bytes={host.get('disk_free_bytes')} thermal={thermal}",
            f"- Pins: script_repo_git_sha={pins.get('script_repo_git_sha')} "
            f"source_repo_git_sha={pins.get('source_repo_git_sha')} "
            f"weights_path={pins.get('weights_path')} metallib_sha256={pins.get('metallib_sha256')} "
            f"binary_sha256={manifest.get('binary_sha256')} config_sha256={manifest.get('config_sha256')}",
            f"- Constancy: {json.dumps(summary.get('constancy') or {}, sort_keys=True)}",
            f"- Paired ratios (default/off) median [95% CI]: decode TPS "
            f"{format_metric(overall['paired_ratio_median']['decode_tps'])} {overall_ci.get('decode_tps')}, "
            f"e2e TPS (derived in concurrency mode) {format_metric(overall['paired_ratio_median']['e2e_tps'])} {overall_ci.get('e2e_tps')}, "
            f"TTFT {format_metric(overall['paired_ratio_median']['ttft_ms'])} {overall_ci.get('ttft_ms')}, "
            f"acceptance {format_metric(overall['paired_ratio_median']['acceptance_rate'])} {overall_ci.get('acceptance_rate')}, "
            f"committed/round {format_metric(overall['paired_ratio_median']['committed_per_round'])} {overall_ci.get('committed_per_round')}",
            f"- Statistics: {statistics.get('bootstrap_resamples')} bootstrap resamples, seed "
            f"{statistics.get('bootstrap_seed')}; decision_ready={statistics.get('decision_ready')} "
            f"(requires >= {statistics.get('min_decision_prompts_per_stratum')} prompts per stratum; "
            "pilot runs are directional only)",
            f"- Memory: provider peakMLXMemoryBytes max={manifest.get('peak_mlx_memory_bytes_max')} "
            "(runtime-generation report only; concurrency schema omits it), "
            f"peak_rss_bytes max={manifest.get('peak_rss_bytes_max')} (/usr/bin/time)",
            f"- Overall acceptance rate median: off {format_metric(off['acceptance_rate_median'])}, "
            f"default {format_metric(on['acceptance_rate_median'])}; committed/round: "
            f"off {format_metric(off['committed_per_round_median'])}, "
            f"default {format_metric(on['committed_per_round_median'])}",
            f"- Copy-proposal witness (`controllerFallbacks.context_copy`): ok={witness.get('ok')} "
            f"default={witness.get('default_arm_copy_rounds')} copied rounds, "
            f"off={witness.get('off_arm_copy_rounds')} (must be 0)"
            + (f"; reasons: {witness.get('reasons')}" if witness.get("reasons") else ""),
            "- Decode TPS excludes prefill: `(tokens - 1) / (last - first token)`; concurrency "
            "mode warms one batch (32-token quota, MTP metrics include the warmup) and reports "
            "decodeTokensPerSecond; generation mode derives decode TPS from total minus first-token "
            "time. e2e TPS in concurrency mode is derived as completionTokens/(TTFT+decode window).",
            "- Stats exclude invalid runs; invalid-run details are listed below. Provider benchmark "
            "runs with prefix cache disabled: these are cold-request numbers, and restored-prefix "
            "requests currently lose copy history (R1), so cold-only gain cannot justify default-on.",
            "- PRIVACY: raw reports/, runs.jsonl and logs/ contain generated token IDs, raw generated "
            "text and provider prompt token IDs/text; env.json records --env values and metadata; "
            "summary records omit generated/prompt tokens and text. Keep all output in lab-private "
            "scratch; do not publish or pass secrets via --env.",
        ]
    )
    if summary.get("invalid_runs"):
        lines.append("")
        lines.append("## Invalid runs")
        for entry in summary["invalid_runs"]:
            lines.append(f"- {entry}")
    if summary.get("mismatches"):
        lines.append("")
        lines.append("## Token identity mismatches")
        for entry in summary["mismatches"]:
            lines.append(f"- {json.dumps(entry, sort_keys=True)}")
    return "\n".join(lines) + "\n"


# MARK: - Measurement driver


def sha256_optional(path_text: str | None) -> str | None:
    if not path_text:
        return None
    path = Path(path_text).expanduser()
    if not path.is_file():
        return None
    try:
        return sha256_file(path)
    except OSError:
        return None


def host_snapshot(anchor: Path | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "nodename": os.uname().nodename,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        info["loadavg"] = list(os.getloadavg())
    except OSError:
        info["loadavg"] = None
    for key, cmd in (
        ("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
        ("memory_bytes", ["sysctl", "-n", "hw.memsize"]),
        ("os_version", ["sw_vers", "-productVersion"]),
        ("uptime", ["uptime"]),
        ("thermal", ["pmset", "-g", "therm"]),
    ):
        try:
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            out = completed.stdout.strip()
            info[key] = out or None
        except (OSError, subprocess.SubprocessError):
            info[key] = None
    disk_anchor = anchor or Path.cwd()
    try:
        usage = shutil.disk_usage(disk_anchor)
        info["disk_anchor"] = str(disk_anchor)
        info["disk_free_bytes"] = usage.free
        info["disk_total_bytes"] = usage.total
    except OSError:
        info["disk_anchor"] = str(disk_anchor)
        info["disk_free_bytes"] = None
        info["disk_total_bytes"] = None
    return info


def git_head_sha(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = completed.stdout.strip()
    return sha if completed.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def pins_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    script_repo = Path(__file__).resolve().parent.parent
    source_repo = Path(args.source_repo).expanduser().resolve() if args.source_repo else None
    weights_path = Path(args.weights_path).expanduser().resolve() if args.weights_path else None
    metallib = Path(args.metallib).expanduser().resolve() if args.metallib else None
    return {
        "script_repo": str(script_repo),
        "script_repo_git_sha": git_head_sha(script_repo),
        "source_repo": str(source_repo) if source_repo else None,
        "source_repo_git_sha": git_head_sha(source_repo),
        "weights_path": str(weights_path) if weights_path else None,
        "metallib": str(metallib) if metallib else None,
        "metallib_sha256": sha256_optional(str(metallib)) if metallib else None,
    }


def run_measurement(args: argparse.Namespace) -> int:
    cases = discover_prompts(args)
    render_date = args.render_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", render_date):
        raise HarnessError(f"--render-date expects YYYY-MM-DD: {render_date}", EXIT_USAGE)
    out_dir = Path(args.out_dir).expanduser().resolve()
    reports_dir = out_dir / "reports"
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    if args.home:
        Path(args.home).expanduser().resolve().mkdir(parents=True, exist_ok=True)

    guard_status = guard_check(args.allow_contended)
    host_lock_check(args.host_lock)
    extra_env = list(args.env or [])
    controls = env_controls(args, extra_env)

    records: list[dict[str, Any]] = []
    invalid_runs: list[str] = []
    mismatches: list[dict[str, Any]] = []
    with FileLock(Path(args.lock_file), enabled=not args.no_lock):
        for case in cases:
            prompt_records: list[dict[str, Any]] = []
            prompt_file_sha = sha256_file(case.path)
            for cycle in range(args.cycles):
                for arm, position in run_order(cycle):
                    argv = bench_argv(args, case.path, render_date)
                    env = build_env(args, arm, extra_env)
                    try:
                        load_before = list(os.getloadavg())
                    except OSError:
                        load_before = None
                    stdout, stderr, code, peak_rss = run_bench(
                        argv, env, args.timeout, args.cwd
                    )
                    try:
                        load_after = list(os.getloadavg())
                    except OSError:
                        load_after = None
                    stem = f"{case.stratum}__{case.prompt_id}__{arm}__c{cycle}__{position}"
                    raw_path = reports_dir / f"{stem}.json"
                    log_path = logs_dir / f"{stem}.log"
                    raw_path.write_text(stdout, encoding="utf-8")
                    log_path.write_text(stderr, encoding="utf-8")
                    base_record = {
                        "loadavg_before": load_before,
                        "loadavg_after": load_after,
                        "peak_rss_bytes": peak_rss,
                        "stratum": case.stratum,
                        "prompt_id": case.prompt_id,
                        "prompt_file": str(case.path),
                        "prompt_file_sha256": prompt_file_sha,
                        "arm": arm,
                        "cycle": cycle,
                        "position": position,
                        "raw_report": str(raw_path),
                        "log": str(log_path),
                        "command": shlex.join(argv),
                    }
                    failure_reason: str | None = None
                    normalized: dict[str, Any] | None = None
                    if code != 0:
                        failure_reason = f"benchmark exited {code}; see {log_path}"
                    else:
                        try:
                            report = parse_json_output(stdout)
                            normalized = normalize_report(report)
                        except (ValueError, json.JSONDecodeError) as error:
                            failure_reason = (
                                f"could not parse benchmark JSON: {error}; see {raw_path}"
                            )
                    if normalized is None or failure_reason is not None:
                        record = base_record
                        record["valid"] = False
                        record["invalid_reasons"] = [failure_reason or "benchmark failed"]
                        record["error"] = failure_reason or "benchmark failed"
                        invalid_runs.append(
                            f"{case.stratum}/{case.prompt_id} arm={arm} cycle={cycle}: "
                            + record["error"]
                        )
                    else:
                        record = base_record
                        record.update(normalized)
                        reasons = validate_run(record, args.model, args.expect_backend)
                        record["valid"] = not reasons
                        record["invalid_reasons"] = reasons
                        if reasons:
                            invalid_runs.append(
                                f"{case.stratum}/{case.prompt_id} arm={arm} cycle={cycle}: "
                                + "; ".join(reasons)
                            )
                    prompt_records.append(record)
                    records.append(record)
            parity = compare_runs(prompt_records)
            if parity["mismatches"]:
                for mismatch in parity["mismatches"]:
                    mismatch = dict(mismatch)
                    mismatch["stratum"] = case.stratum
                    mismatch["prompt_id"] = case.prompt_id
                    mismatches.append(mismatch)

    parseable = [record for record in records if "generated_tokens" in record]
    constancy: dict[str, Any] = {}
    for field in ("model_id", "weight_hash", "resolved_backend", "kv_quantization"):
        values = sorted({str(record.get(field)) for record in parseable})
        constancy[field] = values
        if len(values) > 1:
            invalid_runs.append(f"constancy failure: {field} varies across runs: {values}")
    runtime_values = sorted(
        {json.dumps(record.get("runtime_identity") or {}, sort_keys=True) for record in parseable}
    )
    constancy["runtime_identity_distinct"] = len(runtime_values)
    if len(runtime_values) > 1:
        invalid_runs.append(
            f"constancy failure: runtimeIdentity varies across runs ({len(runtime_values)} distinct)"
        )

    valid_records = [record for record in records if record.get("valid")]
    default_copy = sum(
        record["mtp"]["copy_rounds"] for record in valid_records if record["arm"] == "default"
    )
    off_copy = sum(
        record["mtp"]["copy_rounds"] for record in valid_records if record["arm"] == "off"
    )
    witness = {
        "default_arm_copy_rounds": default_copy,
        "off_arm_copy_rounds": off_copy,
        "require_copy_witness": bool(args.require_copy_witness),
        "ok": True,
        "reasons": [],
    }
    if not valid_records:
        witness["ok"] = False
        witness["reasons"].append("no valid runs")
    if off_copy > 0:
        witness["ok"] = False
        witness["reasons"].append(
            f"off arm recorded {off_copy} context_copy rounds; switch was not applied"
        )
    if args.require_copy_witness and valid_records and default_copy == 0:
        witness["ok"] = False
        witness["reasons"].append(
            "default arm recorded zero context_copy rounds; copy path was not shown to fire"
        )
    for reason in witness["reasons"]:
        invalid_runs.append("copy witness: " + reason)

    stats = aggregate_stats(records)
    decision_ready = bool(stats["strata"]) and all(
        entry["prompts"] >= MIN_DECISION_PROMPTS_PER_STRATUM
        for entry in stats["strata"].values()
    )
    first = parseable[0] if parseable else {}
    peak_memory = [
        record["peak_mlx_memory_bytes"]
        for record in valid_records
        if record.get("peak_mlx_memory_bytes") is not None
    ]
    peak_rss = [
        record["peak_rss_bytes"]
        for record in valid_records
        if record.get("peak_rss_bytes") is not None
    ]
    manifest = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": host_snapshot(out_dir),
        "pins": pins_snapshot(args),
        "guard": guard_status,
        "switch": SWITCH_KEY,
        "arms": {"default": "unset (on for qwen4_moe*)", "off": f"{SWITCH_KEY}=0"},
        "model_id": args.model,
        "weight_hash": first.get("weight_hash"),
        "runtime_identity": first.get("runtime_identity"),
        "constancy": constancy,
        "mode": args.mode,
        "max_tokens": args.max_tokens,
        "cycles": args.cycles,
        "render_date": render_date,
        "expect_backend": args.expect_backend,
        "require_copy_witness": bool(args.require_copy_witness),
        "env": controls,
        "home": args.home,
        "darkbloom_bin": args.darkbloom_bin,
        "binary_sha256": sha256_optional(args.darkbloom_bin),
        "config": args.config,
        "config_sha256": sha256_optional(args.config),
        "script_sha256": sha256_optional(__file__),
        "peak_mlx_memory_bytes_max": max(peak_memory) if peak_memory else None,
        "peak_rss_bytes_max": max(peak_rss) if peak_rss else None,
        "command_template": args.bench_cmd
        or shlex.join(default_bench_argv(args, Path("<prompt>"), render_date)),
    }
    summary = {
        "generated_at": manifest["generated_at"],
        "model_id": args.model,
        "weight_hash": first.get("weight_hash"),
        "mode": args.mode,
        "max_tokens": args.max_tokens,
        "cycles": args.cycles,
        "paradigm": "paired ABBA (fresh process per cell, one model load per cell)",
        "arms": manifest["arms"],
        "parity": "pass" if not mismatches else "fail",
        "valid": not invalid_runs,
        "mismatches": mismatches,
        "invalid_runs": invalid_runs,
        "copy_witness": witness,
        "constancy": constancy,
        "statistics": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "ci": "95% percentile bootstrap of prompt-level paired ratios / run-level medians",
            "min_decision_prompts_per_stratum": MIN_DECISION_PROMPTS_PER_STRATUM,
            "decision_ready": decision_ready,
        },
        "strata": stats["strata"],
        "overall": stats["overall"],
        "manifest": manifest,
        "records": [
            {
                key: value
                for key, value in record.items()
                if key not in ("generated_tokens", "prompt_tokens", "text")
            }
            for record in records
        ],
    }
    (out_dir / "env.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    with (out_dir / "runs.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    print(summary_markdown(summary), end="")
    if mismatches:
        return EXIT_PARITY
    if invalid_runs:
        return EXIT_INVALID_RUN
    return EXIT_OK


# MARK: - Self-test


SELFTEST_STUB = r'''
import argparse
import hashlib
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--prompt-file", required=True)
parser.add_argument("--max-tokens", type=int, required=True)
parser.add_argument("--mode", default="concurrency")
args = parser.parse_args()

text = open(args.prompt_file, encoding="utf-8").read()
seed = hashlib.sha256(text.encode()).hexdigest()
arm = os.environ.get("DARKBLOOM_QWEN4_MTP_CONTEXT_COPY", "unset")
if os.environ.get("STUB_SLEEP") == "1":
    import time
    time.sleep(10)
if os.environ.get("STUB_FAIL") == "1" and arm == "0":
    print("stub failure", file=sys.stderr)
    sys.exit(7)
tokens = [int(seed[i * 2 : i * 2 + 2], 16) for i in range(min(args.max_tokens, 8))]
tokens = (tokens * ((args.max_tokens + 7) // 8))[: args.max_tokens]
if os.environ.get("STUB_BREAK") == "1" and arm == "0":
    tokens[-1] ^= 1
if os.environ.get("STUB_INACTIVE") == "1":
    active = False
else:
    active = True
rounds = max(1, len(tokens) // 2)
proposed = rounds * 3
accepted = rounds if arm == "unset" else max(1, rounds - 1)
committed = len(tokens)
copy_rounds = rounds if arm == "unset" and os.environ.get("STUB_NO_COPY") != "1" else 0
fallbacks = {"context_copy": copy_rounds}
metrics = {
    "active": active,
    "verificationMode": "rectangular",
    "rounds": rounds,
    "seedRows": 1,
    "proposedTokens": proposed,
    "acceptedDraftTokens": accepted,
    "committedTokens": committed,
    "acceptanceByPosition": [accepted, max(0, accepted - 1), 0],
    "conditionalAcceptance": [accepted / proposed, 0.5, 0.0],
    "skippedRows": {},
    "depthSelections": {"3": rounds},
    "controllerFallbacks": fallbacks,
    "costInputs": [],
    "totalRoundWallTimeNanos": rounds * 10000000,
}
if args.mode == "generation":
    ttft = 200.0 if arm == "unset" else 210.0
    total = 10000.0 if arm == "unset" else 10200.0
    report = {
        "schema": 1,
        "scope": "production_runtime_generation",
        "modelID": "qwen4-35b-a3b",
        "verifiedModelAggregateSHA256": "stub-weights",
        "runtimeIdentity": {"binary": "stub"},
        "promptSHA256": hashlib.sha256(text.encode()).hexdigest(),
        "promptTokens": [1, 2, 3],
        "renderDate": "2026-12-16",
        "resolvedBackend": "paged",
        "kvQuantization": "balanced",
        "kvCheckpointQuantization": "balanced",
        "mtpRequested": True,
        "mtpActive": active,
        "mtpMetrics": metrics,
        "generatedTokens": tokens,
        "text": "stub",
        "finishReason": "length",
        "promptTokenCount": 3,
        "completionTokenCount": len(tokens),
        "firstTokenMilliseconds": ttft,
        "totalMilliseconds": total,
        "peakMLXMemoryBytes": 1000,
    }
else:
    decode_tps = 50.0 if arm == "unset" else 47.5
    ttft = 200.0 if arm == "unset" else 205.0
    report = {
        "schema": 1,
        "scope": "production_runtime_concurrency",
        "modelID": "qwen4-35b-a3b",
        "verifiedModelAggregateSHA256": "stub-weights",
        "runtimeIdentity": {"binary": "stub"},
        "promptSHA256": hashlib.sha256(text.encode()).hexdigest(),
        "renderDate": "2026-12-16",
        "mtpRequested": True,
        "maxTokens": args.max_tokens,
        "staggered": False,
        "warmupMaxTokens": 32,
        "cells": [{
            "batchSize": 1,
            "effectiveMaxConcurrentRequests": 1,
            "resolvedBackend": "paged",
            "kvQuantization": "balanced",
            "kvCheckpointQuantization": "balanced",
            "mtpActive": active,
            "failures": [],
            "rows": [{
                "row": 0,
                "promptTokenCount": 3,
                "promptTokensSHA256": hashlib.sha256(text.encode()).hexdigest(),
                "maxTokens": args.max_tokens,
                "generatedTokens": tokens,
                "finishReason": "length",
                "firstTokenMs": ttft,
                "decodeTokensPerSecond": decode_tps,
            }],
            "allRowsDecodeTokensPerSecond": decode_tps,
            "allRowsWindowMs": 1000.0,
            "medianRowDecodeTokensPerSecond": decode_tps,
            "mtpMetrics": metrics,
            "chainedSteps": 1,
        }],
        "refusedCells": [],
        "sampling": {"temperature": 0.0, "topP": 1.0, "biasRows": 0},
    }
print(json.dumps(report))
'''


def self_test() -> int:
    checks: list[str] = []

    def expect(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)
        checks.append(message)

    expect(matches_guard_process("/usr/local/bin/darkbloom", "darkbloom benchmark --runtime-mtp"), "guard matches provider binary")
    expect(matches_guard_process("oMLX", "/Applications/oMLX.app/Contents/MacOS/oMLX"), "guard matches oMLX binary")
    expect(
        not matches_guard_process("/bin/zsh", "tee /Users/x/darkbloom-work/w6/logs/run.log"),
        "guard ignores darkbloom-work log paths",
    )
    expect(
        not matches_guard_process("/bin/zsh", "tee /tmp/omlx.log"),
        "guard ignores omlx.log filenames",
    )
    expect(
        not matches_guard_process("python3", "python3 scripts/omlx_bench.py"),
        "guard ignores benchmark scripts",
    )
    expect(os.getpid() in _ancestor_pids(), "guard excludes ancestor pids")
    environ_backup = os.environ.copy()
    try:
        os.environ["DARKBLOOM_MTP_ACCEPTANCE"] = "typical"
        os.environ["DARKBLOOM_QWEN_MTP_MAX_DRAFT"] = "1"
        env_args = build_parser().parse_args([])
        off_env = build_env(env_args, "off", ["FOO=bar"])
        default_env = build_env(env_args, "default", [])
        expect("DARKBLOOM_MTP_ACCEPTANCE" not in off_env, "build_env scrubs inherited DARKBLOOM_*")
        expect("DARKBLOOM_QWEN_MTP_MAX_DRAFT" not in off_env, "build_env scrubs inherited MTP depth env")
        expect(off_env["MLX_ENABLE_TF32"] == "0", "build_env forces MLX_ENABLE_TF32=0")
        expect(off_env[SWITCH_KEY] == "0" and SWITCH_KEY not in default_env, "build_env arms")
        expect(off_env["FOO"] == "bar", "build_env applies extra env")
        try:
            build_env(env_args, "default", ["MLX_ENABLE_TF32=1"])
            tf32_rejected = False
        except HarnessError:
            tf32_rejected = True
        expect(tf32_rejected, "build_env rejects MLX_ENABLE_TF32 enable override")
        controls = env_controls(env_args, ["FOO=bar"])
        expect("DARKBLOOM_MTP_ACCEPTANCE" in controls["scrubbed_inherited_darkbloom_keys"], "env controls record scrubbed keys")
    finally:
        os.environ.clear()
        os.environ.update(environ_backup)
    expect(run_order(0) == [("default", "p0"), ("off", "p1"), ("off", "p2"), ("default", "p3")], "ABBA order")
    expect(run_order(1) == [("off", "p0"), ("default", "p1"), ("default", "p2"), ("off", "p3")], "BAAB order")
    expect(median([1.0, 3.0, 2.0]) == 2.0, "median")
    expect(finite_number(float("nan")) is None, "NaN rejected")
    expect(bootstrap_median_ci([1.0]) is None, "bootstrap CI requires n>=2")
    ci = bootstrap_median_ci([1.0, 2.0, 3.0])
    expect(ci is not None and ci[0] <= 2.0 <= ci[1], "bootstrap median CI contains median")
    cfg_args = build_parser().parse_args(["--config", "/tmp/x.toml"])
    cfg_argv = default_bench_argv(cfg_args, Path("/tmp/p.txt"), "2026-12-16")
    expect(
        cfg_argv[:4] == ["darkbloom", "benchmark", "-c", "/tmp/x.toml"],
        "config option follows benchmark subcommand",
    )
    expect(
        "--runtime-concurrency" in cfg_argv and cfg_argv[cfg_argv.index("--runtime-concurrency") + 1] == "1",
        "default command requests B=1 concurrency",
    )

    with tempfile.TemporaryDirectory(prefix="qwen4-copy-selftest-") as raw_temp:
        temp = Path(raw_temp)
        stub = temp / "stub.py"
        stub.write_text(SELFTEST_STUB, encoding="utf-8")
        prompts = temp / "prompts"
        prompts.mkdir()
        (prompts / "copy-quoted__01.txt").write_text("Repeat this quoted document.\n" + "alpha beta " * 40, encoding="utf-8")
        (prompts / "free-text__01.txt").write_text("Explain why the sky is blue.", encoding="utf-8")
        bench_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(stub))} --prompt-file {{prompt_file}} --max-tokens {{max_tokens}} --mode {{mode}}"

        def run_case(name: str, extra: list[str]) -> tuple[int, Path]:
            out = temp / name
            argv = [
                "--prompts-dir", str(prompts),
                "--bench-cmd", bench_cmd,
                "--out-dir", str(out),
                "--lock-file", str(temp / f"{name}.lock"),
                "--no-nice",
                "--allow-contended",
                "--max-tokens", "128",
                "--render-date", "2026-12-16",
            ] + extra
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = main(argv)
            return code, out

        code, out = run_case("concurrency", [])
        expect(code == EXIT_OK, f"concurrency run exits 0 (got {code})")
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        expect(summary["parity"] == "pass", "concurrency parity passes")
        expect(summary["valid"], "concurrency runs valid")
        expect(len(summary["records"]) == 8, "2 prompts x 4 ABBA positions = 8 runs")
        order = [record["arm"] for record in summary["records"][:4]]
        expect(order == ["default", "off", "off", "default"], "first prompt runs in ABBA order")
        expect(summary["overall"]["arms"]["default"]["decode_tps_median"] == 50.0, "default decode TPS median")
        expect(summary["overall"]["arms"]["off"]["decode_tps_median"] == 47.5, "off decode TPS median")
        ratio = summary["strata"]["copy-quoted"]["paired_ratio_median"]["decode_tps"]
        expect(ratio is not None and abs(ratio - 50.0 / 47.5) < 1e-9, "paired decode TPS ratio")
        expect(summary["overall"]["arms"]["default"]["copy_rounds_total"] > 0, "copy rounds witness captured")
        expect(summary["overall"]["arms"]["off"]["copy_rounds_total"] == 0, "off arm has no copy rounds")
        expect(summary["copy_witness"]["ok"] and summary["copy_witness"]["require_copy_witness"], "copy witness gate passes")
        expect((out / "summary.md").exists() and (out / "runs.jsonl").exists(), "summary and runs written")
        first_raw = Path(summary["records"][0]["raw_report"])
        expect(first_raw.exists(), "raw report saved")
        concurrency_records = [
            json.loads(line) for line in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        expect(all("prompt_file_sha256" in record and "prompt_sha256" in record for record in concurrency_records),
               "prompt file and provider prompt hashes recorded separately")
        expect("generated_tokens" in concurrency_records[0], "runs.jsonl retains generated tokens")
        expect("generated_tokens" not in summary["records"][0] and "text" not in summary["records"][0],
               "summary records omit generated tokens and text")
        manifest = json.loads((out / "env.json").read_text(encoding="utf-8"))
        expect(manifest["host"]["chip"] is not None or "platform" in manifest["host"], "host snapshot recorded")
        expect("uptime" in manifest["host"] and "disk_free_bytes" in manifest["host"] and "thermal" in manifest["host"],
               "host uptime/thermal/disk snapshot recorded")
        expect(len(manifest["script_sha256"]) == 64 and manifest["constancy"]["model_id"] == ["qwen4-35b-a3b"],
               "manifest pins script hash and constancy")
        expect("pins" in manifest and "script_repo_git_sha" in manifest["pins"] and "weights_path" in manifest["pins"],
               "provenance pins recorded")
        expect(manifest["env"]["forced_defaults"] == {"MLX_ENABLE_TF32": "0"}, "manifest records forced env defaults")
        expect(summary["statistics"]["decision_ready"] is False, "pilot run marked not decision-ready")
        expect("decode_tps" in summary["overall"]["paired_ratio_median_ci95"], "paired ratio CI recorded")
        expect("decode_tps_ci95" in summary["overall"]["arms"]["default"], "arm median CI recorded")
        if time_wrapper():
            expect(concurrency_records[0]["peak_rss_bytes"] > 0, "peak RSS captured via time wrapper")
        valid_record = dict(concurrency_records[0])
        expect(validate_run(valid_record, "qwen4-35b-a3b", "paged") == [], "valid record passes validation")
        bad_model = dict(valid_record, model_id="other-model")
        expect(validate_run(bad_model, "qwen4-35b-a3b", "paged") != [], "model mismatch invalidates run")
        bad_backend = dict(valid_record, resolved_backend="contiguous")
        expect(validate_run(bad_backend, "qwen4-35b-a3b", "paged") != [], "backend mismatch invalidates run")
        bad_weight = dict(valid_record, weight_hash=None)
        expect(validate_run(bad_weight, "qwen4-35b-a3b", "paged") != [], "missing weight hash invalidates run")
        failed_record = {"arm": "off", "cycle": 0, "position": "p1", "valid": False}
        expect(compare_runs([valid_record, failed_record])["mismatches"] == [], "compare ignores failed records")
        filtered = [dict(record) for record in concurrency_records]
        filtered[1]["valid"] = False
        expect(aggregate_stats(filtered)["overall"]["runs"] == 7, "aggregate excludes invalid runs")

        code, out = run_case("generation", ["--mode", "generation"])
        expect(code == EXIT_OK, f"generation run exits 0 (got {code})")
        gen_summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        expect(gen_summary["parity"] == "pass", "generation parity passes")
        record = gen_summary["records"][0]
        expected_decode = (128 - 1) * 1000.0 / (10000.0 -200.0)
        expect(abs(record["decode_tps"] - expected_decode) < 1e-6, "generation decode TPS excludes prefill")
        expect(abs(record["e2e_tps"] - 128 * 1000.0 / 10000.0) < 1e-6, "generation e2e TPS")
        gen_runs = [
            json.loads(line) for line in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        expect(gen_runs[0]["prompt_tokens"] == [1, 2, 3], "generation prompt token IDs parsed")
        expect("prompt_tokens" not in record, "summary omits prompt token IDs")
        expect(gen_runs[0]["e2e_tps_source"] == "measured_total_ms", "generation e2e source recorded")

        code, out = run_case("parity-break", ["--env", "STUB_BREAK=1"])
        expect(code == EXIT_PARITY, f"token mismatch exits 4 (got {code})")
        broken = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        expect(broken["parity"] == "fail" and len(broken["mismatches"]) >= 1, "mismatch recorded")
        expect("Token identity mismatches" in (out / "summary.md").read_text(encoding="utf-8"), "mismatch in markdown")

        code, out = run_case("inactive", ["--env", "STUB_INACTIVE=1"])
        expect(code == EXIT_INVALID_RUN, f"inactive MTP exits 3 (got {code})")
        inactive = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        expect(not inactive["valid"] and inactive["invalid_runs"], "inactive run recorded invalid")

        code, out = run_case("bad-env", ["--env", f"{SWITCH_KEY}=1"])
        expect(code == EXIT_USAGE, "env cannot override switch arm")

        held_lock = temp / "held.lock"
        held_lock.write_text("held", encoding="utf-8")
        code, out = run_case("host-locked", ["--host-lock", str(held_lock)])
        expect(code == EXIT_GUARD, f"host lock exits 5 (got {code})")

        code, out = run_case("timeout", ["--env", "STUB_SLEEP=1", "--timeout", "1"])
        expect(code == EXIT_BENCH, f"benchmark timeout exits 6 (got {code})")

        code, out = run_case("no-copy", ["--env", "STUB_NO_COPY=1"])
        expect(code == EXIT_INVALID_RUN, f"zero copy witness exits 3 (got {code})")
        no_copy = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        expect(no_copy["copy_witness"]["ok"] is False and any("copy witness" in item for item in no_copy["invalid_runs"]),
               "zero copy witness recorded invalid")

        code, out = run_case("no-copy-warn", ["--env", "STUB_NO_COPY=1", "--no-require-copy-witness"])
        expect(code == EXIT_OK, f"copy witness can be downgraded to warning (got {code})")
        no_copy_warn = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        expect(no_copy_warn["copy_witness"]["ok"] and not no_copy_warn["copy_witness"]["require_copy_witness"],
               "downgraded copy witness recorded")

        code, out = run_case("partial-fail", ["--env", "STUB_FAIL=1"])
        expect(code == EXIT_INVALID_RUN, f"failed provider cell exits 3 with partial summary (got {code})")
        partial = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        expect(len(partial["records"]) == 8 and len(partial["invalid_runs"]) == 4,
               "partial summary keeps valid and failed records")
        expect(partial["overall"]["arms"]["default"]["runs"] == 4 and partial["overall"]["arms"]["off"]["runs"] == 0,
               "partial summary stats exclude failed arm runs")
        expect((out / "summary.md").exists(), "partial summary markdown written")

        bad_prompts = temp / "bad-prompts"
        bad_prompts.mkdir()
        (bad_prompts / "bad name.txt").write_text("unsafe filename", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            bad_name_code = main([
                "--prompts-dir", str(bad_prompts), "--bench-cmd", bench_cmd,
                "--out-dir", str(temp / "bad-name"), "--lock-file", str(temp / "bad-name.lock"),
                "--no-nice", "--allow-contended",
            ])
        expect(bad_name_code == EXIT_USAGE, "unsafe prompt filename rejected")
        with contextlib.redirect_stderr(io.StringIO()):
            bad_stratum_code = main([
                "--prompt", str(prompts / "free-text__01.txt"), "--stratum", "../escape",
                "--bench-cmd", bench_cmd, "--out-dir", str(temp / "bad-stratum"),
                "--lock-file", str(temp / "bad-stratum.lock"), "--no-nice", "--allow-contended",
            ])
        expect(bad_stratum_code == EXIT_USAGE, "stratum cannot escape out-dir")

        rel_dir = temp / "rel-prompts"
        rel_dir.mkdir()
        (rel_dir / "rel.txt").write_text("relative prompt text", encoding="utf-8")
        rel_cwd = temp / "rel-cwd"
        rel_cwd.mkdir()
        saved_cwd = os.getcwd()
        try:
            os.chdir(rel_dir)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rel_code = main([
                    "--prompt", "rel.txt", "--stratum", "relative",
                    "--cwd", str(rel_cwd),
                    "--bench-cmd", bench_cmd,
                    "--out-dir", str(temp / "relative-out"),
                    "--lock-file", str(temp / "relative.lock"),
                    "--no-nice", "--allow-contended",
                    "--max-tokens", "128", "--render-date", "2026-12-16",
                ])
        finally:
            os.chdir(saved_cwd)
        expect(rel_code == EXIT_OK, f"relative prompt works with --cwd (got {rel_code})")
        rel_record = json.loads((temp / "relative-out" / "runs.jsonl").read_text(encoding="utf-8").splitlines()[0])
        expect(Path(rel_record["prompt_file"]).is_absolute(), "prompt path resolved absolute before --cwd")
        expect(sorted(path.name for path in rel_dir.iterdir()) == ["rel.txt"], "harness writes only under --out-dir")

    print(f"self-test OK: {len(checks)} checks passed")
    return EXIT_OK


# MARK: - CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paired ABBA benchmark of Qwen4 context-copy drafts "
        f"({SWITCH_KEY} unset vs 0).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--prompts-dir", help="directory of .txt prompts; <stratum>__<id>.txt")
    parser.add_argument("--prompt", action="append", help="one prompt file (repeatable)")
    parser.add_argument("--stratum", help="stratum name for explicit --prompt files")
    parser.add_argument("--out-dir", default="qwen4-context-copy-out", help="output directory")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"provider model ID (default {DEFAULT_MODEL})")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="generated tokens per cell")
    parser.add_argument("--expect-backend", default="paged", help="required resolvedBackend (default paged)")
    parser.add_argument("--require-copy-witness", dest="require_copy_witness", action="store_true", default=True,
                        help="fail when the default arm records zero context_copy rounds (default)")
    parser.add_argument("--no-require-copy-witness", dest="require_copy_witness", action="store_false",
                        help="downgrade a zero copy witness to a recorded warning")
    parser.add_argument("--cycles", type=int, default=1, help="ABBA cycles per prompt (1 = 4 runs)")
    parser.add_argument("--mode", choices=("concurrency", "generation"), default="concurrency",
                        help="provider report schema: warmed B=1 concurrency (default) or single generation")
    parser.add_argument("--render-date", help="fixed template date YYYY-MM-DD (default: UTC today)")
    parser.add_argument("--darkbloom-bin", default="darkbloom", help="path to the companion provider binary")
    parser.add_argument("--config", help="provider TOML config path passed as -c")
    parser.add_argument("--source-repo", help="companion provider checkout path (records its git HEAD)")
    parser.add_argument("--weights-path", help="staged model snapshot path (recorded pin)")
    parser.add_argument("--metallib", help="metallib path (records its SHA-256)")
    parser.add_argument("--bench-cmd", help="override command template; placeholders: {model} {max_tokens} "
                        "{prompt_file} {render_date} {mode} {darkbloom_bin} {config_args}")
    parser.add_argument("--env", action="append", default=[], help="extra env KEY=VALUE (repeatable)")
    parser.add_argument("--home", help="HOME for benchmark subprocesses (lab-private HOME)")
    parser.add_argument("--cwd", help="working directory for benchmark subprocesses")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="seconds per cell")
    parser.add_argument("--lock-file", default=DEFAULT_LOCK_FILE, help="shared GPU bench lock file")
    parser.add_argument("--host-lock", help="refuse to run when this lock file/directory exists")
    parser.add_argument("--no-lock", action="store_true", help="skip the flock lock (not for GPU runs)")
    parser.add_argument("--allow-contended", action="store_true", help="skip the darkbloom/omlx process guard")
    parser.add_argument("--no-nice", dest="nice", action="store_false", default=True,
                        help="do not wrap with taskpolicy -b nice -n 19")
    parser.add_argument("--self-test", action="store_true", help="run the CPU-only self-test and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        try:
            return self_test()
        except AssertionError as error:
            print(f"self-test FAILED: {error}", file=sys.stderr)
            return 1
    try:
        if args.max_tokens < 16:
            raise HarnessError("--max-tokens must be at least 16", EXIT_USAGE)
        if args.cycles < 1:
            raise HarnessError("--cycles must be at least 1", EXIT_USAGE)
        if args.timeout < 1:
            raise HarnessError("--timeout must be positive", EXIT_USAGE)
        return run_measurement(args)
    except HarnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code


if __name__ == "__main__":
    sys.exit(main())
