"""Provenance, host snapshot and fail-closed hardware lane guards."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .common import (
    UNIT,
    IdentityError,
    ValidationError,
    is_hex40,
    parse_utc,
    read_json,
    require,
    sha256_text,
    utc_now,
)

SERVICE_BASENAMES = {
    "omlx",
    "omlx-server",
    "mlx-server",
    "darkbloom",
    "darkbloom-dev",
}


def git_command(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    git = shutil.which("git") or "/usr/bin/git"
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    result = subprocess.run(
        [git, *args], cwd=str(repo), env=env, capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise IdentityError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def parse_process_table(text: str, own_pid: int | None = None) -> list[dict[str, Any]]:
    services: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if own_pid is not None and pid == own_pid:
            continue
        comm = parts[1]
        args = parts[2] if len(parts) > 2 else ""
        basename = Path(comm).name.lower()
        lowered = args.lower()
        first_token = Path(args.split()[0]).name.lower() if args.split() else ""
        token = basename if basename in SERVICE_BASENAMES else first_token
        if token not in SERVICE_BASENAMES and (
            "darkbloom.app/contents/macos/darkbloom" in lowered
            or "darkbloom dev.app/contents/macos/darkbloom-dev" in lowered
            or "darkbloom helper" in lowered
        ):
            token = "darkbloom-dev" if "darkbloom dev.app" in lowered else "darkbloom"
        if token in SERVICE_BASENAMES:
            services.append({"pid": pid, "name": token})
    return services


def scan_services(own_pid: int | None = None) -> list[dict[str, Any]]:
    try:
        result = subprocess.run(
            ["ps", "-axo", "pid=,comm=,args="],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_process_table(
        result.stdout, own_pid=os.getpid() if own_pid is None else own_pid
    )


def _sysctl(name: str) -> str | None:
    try:
        result = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    if result.returncode == 0 and value:
        return value
    return None


def _os_version() -> str:
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["sw_vers", "-productVersion"], capture_output=True, text=True, check=False, timeout=10
            )
            if result.returncode == 0 and result.stdout.strip():
                return "macOS " + result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return f"{platform.system()} {platform.release()}"


def host_snapshot(process_table: str | None = None) -> dict[str, Any]:
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown"
    cores_text = _sysctl("hw.ncpu")
    cores = int(cores_text) if cores_text and cores_text.isdigit() else (os.cpu_count() or 1)
    memory_text = _sysctl("hw.memsize")
    memory = int(memory_text) if memory_text and memory_text.isdigit() else None
    load = os.getloadavg()
    if process_table is None:
        services = scan_services()
    else:
        services = parse_process_table(process_table, own_pid=-1)
    return {
        "captured_at": utc_now(),
        "chip": chip,
        "cpu_cores": cores,
        "memory_bytes": memory,
        "os": _os_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "load_1": round(load[0], 2),
        "load_5": round(load[1], 2),
        "load_15": round(load[2], 2),
        "load_per_core": round(load[0] / max(1, cores), 3),
        "provider_services": services,
    }


def load_lane_assignment(path: Path | None) -> tuple[dict[str, Any] | None, list[str]]:
    if path is None:
        return None, ["no lane assignment file supplied"]
    try:
        data = read_json(path)
    except ValidationError as error:
        return None, [str(error)]
    errors: list[str] = []
    if not isinstance(data, dict):
        return None, ["lane assignment must be a JSON object"]
    if data.get("unit") != UNIT:
        errors.append(f"lane assignment unit is not {UNIT}")
    lane_id = data.get("lane_id")
    if not isinstance(lane_id, str) or not lane_id.strip():
        errors.append("lane assignment needs a non-empty lane_id")
    authorized_by = data.get("authorized_by")
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        errors.append("lane assignment needs a non-empty authorized_by")
    try:
        expires = parse_utc(data.get("expires_at"))
        if expires <= parse_utc(utc_now()):
            errors.append("lane assignment is expired")
    except ValidationError as error:
        errors.append(f"lane assignment expires_at: {error}")
    return data, errors


def hardware_doctor(
    snapshot: dict[str, Any],
    registry: dict[str, Any],
    lane_id: str | None = None,
    lane_assignment_path: Path | None = None,
    expected_head: str | None = None,
    provenance: dict[str, Any] | None = None,
    load_limit: float | None = None,
    require_chip: str | None = None,
) -> dict[str, Any]:
    policy = registry.get("lane_policy", {})
    limit = float(load_limit if load_limit is not None else policy.get("load_per_core_limit", 1.0))
    failures: list[str] = []
    if not lane_id or not str(lane_id).strip():
        failures.append("no assigned lane id")
    if snapshot.get("system") != "Darwin" or snapshot.get("machine") != "arm64":
        failures.append("hardware runs require macOS arm64 Apple Silicon")
    if "apple" not in str(snapshot.get("chip", "")).lower():
        failures.append("hardware runs require an Apple Silicon chip")
    assignment = None
    if lane_id:
        assignment, assignment_errors = load_lane_assignment(lane_assignment_path)
        failures.extend(assignment_errors)
        if assignment is not None and assignment.get("lane_id") != lane_id:
            failures.append("lane assignment lane_id does not match --lane-id")
        chip_prefix = None if assignment is None else assignment.get("chip_prefix")
        if chip_prefix and not str(snapshot.get("chip", "")).startswith(str(chip_prefix)):
            failures.append(f"lane assignment requires chip prefix {chip_prefix!r}")
    if require_chip and not str(snapshot.get("chip", "")).startswith(require_chip):
        failures.append(f"chip scope requires prefix {require_chip!r}")
    services = snapshot.get("provider_services", [])
    if services:
        names = ", ".join(sorted({str(item.get("name", "service")) for item in services}))
        failures.append(f"provider or oMLX process running ({names})")
    if float(snapshot.get("load_per_core", 0)) > limit:
        failures.append(
            f"load per core {snapshot.get('load_per_core')} exceeds lane limit {limit}"
        )
    if provenance is not None:
        if not provenance.get("worktree_clean"):
            failures.append("worktree has uncommitted changes")
        if not provenance.get("base_is_ancestor"):
            failures.append("base commit is not an ancestor of HEAD")
        if expected_head and provenance.get("head_sha") != expected_head:
            failures.append("HEAD does not match expected head")
    return {
        "ok": not failures,
        "lane_id": lane_id,
        "authorized_by": None if assignment is None else assignment.get("authorized_by"),
        "assignment_expires_at": None if assignment is None else assignment.get("expires_at"),
        "load_per_core_limit": limit,
        "failures": failures,
    }


def resolve_provenance(
    repo: Path, base_branch: str, base_sha: str | None = None
) -> dict[str, Any]:
    head = git_command(repo, "rev-parse", "HEAD").stdout.strip()
    if not is_hex40(head):
        raise IdentityError(f"HEAD is not a 40-hex commit: {head!r}")
    branch_result = git_command(repo, "symbolic-ref", "--short", "-q", "HEAD", check=False)
    branch = branch_result.stdout.strip() if branch_result.returncode == 0 else "(detached)"
    if base_sha is None:
        base_result = git_command(
            repo, "rev-parse", "--verify", f"refs/remotes/origin/{base_branch}^{{commit}}", check=False
        )
        if base_result.returncode != 0:
            base_result = git_command(
                repo, "rev-parse", "--verify", f"refs/heads/{base_branch}^{{commit}}", check=False
            )
        if base_result.returncode != 0:
            raise IdentityError(f"cannot resolve base branch {base_branch!r}")
        base = base_result.stdout.strip()
    else:
        base = base_sha
    if not is_hex40(base):
        raise IdentityError(f"base commit is not a 40-hex SHA: {base!r}")
    exists = git_command(repo, "cat-file", "-e", f"{base}^{{commit}}", check=False)
    if exists.returncode != 0:
        raise IdentityError(f"base commit does not exist in this repository: {base}")
    ancestor = git_command(repo, "merge-base", "--is-ancestor", base, head, check=False)
    base_is_ancestor = ancestor.returncode == 0
    if not base_is_ancestor:
        raise IdentityError(f"base {base} is not an ancestor of HEAD {head}")
    changed = git_command(repo, "diff", "--name-only", f"{base}..{head}").stdout.splitlines()
    tree = git_command(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    ahead = git_command(repo, "rev-list", "--count", f"{base}..{head}").stdout.strip()
    status = git_command(repo, "status", "--porcelain=v1", "--untracked-files=all").stdout
    dirty_paths = []
    for line in status.splitlines():
        if len(line) >= 4:
            dirty_paths.append(line[3:])
    diff = git_command(repo, "diff", "--binary", f"{base}..{head}").stdout
    return {
        "repo": "Layr-Labs/mlx-swift-lm",
        "base_branch": base_branch,
        "base_sha": base,
        "head_sha": head,
        "head_branch": branch or "(detached)",
        "git_tree": tree,
        "commits_ahead": int(ahead) if ahead.isdigit() else 0,
        "base_is_ancestor": base_is_ancestor,
        "changed_files": sorted(changed),
        "diff_sha256": sha256_text(diff),
        "worktree_clean": not dirty_paths,
        "dirty_paths": sorted(dirty_paths),
    }
