"""Host guards and exact identity pinning (repo, binary, metallib, weights, prompt)."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from .common import (
    SHORT_REV,
    QualifyError,
    read_json,
    require,
    require_clean_string,
    require_sha256,
    sha256_file,
    utc_now,
)

PROVIDER_NAMES = {
    "darkbloom",
    "darkbloom-dev",
    "darkbloom-server",
    "omlx",
    "mlx-server",
    "mlx_lm.server",
    "llama-server",
    "llama-server-mlx",
    "vllm",
}
HEAVY_BUILD_NAMES = {
    "swift-build",
    "swift-frontend",
    "swift-driver",
    "swiftc",
    "swift-test",
    "xcodebuild",
    "clang",
    "clang++",
    "rustc",
    "cargo",
    "go",
}
LOAD_PER_CORE_LIMIT = 0.5
MIN_FREE_DISK_GB = 20.0


def _run(argv, timeout=30):
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError:
        return None
    except subprocess.TimeoutExpired:
        return None


def _ancestor_pids():
    pids = set()
    pid = os.getpid()
    while pid and pid not in pids:
        pids.add(pid)
        result = _run(["/bin/ps", "-o", "ppid=", "-p", str(pid)], timeout=5)
        if result is None or result.returncode != 0:
            break
        try:
            pid = int(result.stdout.strip() or 0)
        except ValueError:
            break
    return pids


def parse_process_table(text):
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            raise QualifyError("cannot parse process table line")
        rows.append((int(parts[0]), parts[1]))
    return rows


def _executable_token(command_line):
    token = command_line.strip().split(" ", 1)[0] if command_line.strip() else ""
    return os.path.basename(token.strip("\"'"))


def scan_processes(process_table_text=None):
    if process_table_text is None:
        result = _run(["/bin/ps", "-axo", "pid=,args="])
        require(result is not None and result.returncode == 0, "process table unavailable; refusing to run")
        process_table_text = result.stdout
    rows = parse_process_table(process_table_text)
    own = _ancestor_pids()
    blockers, heavy = [], []
    current_pid = os.getpid()
    for pid, command in rows:
        if pid == current_pid or pid in own:
            continue
        name = _executable_token(command).lower()
        if name in PROVIDER_NAMES or name.startswith("darkbloom"):
            blockers.append({"pid": pid, "name": name})
        elif name in HEAVY_BUILD_NAMES:
            heavy.append({"pid": pid, "name": name})
    return {"provider_blockers": blockers, "other_builds": heavy}


def _sysctl(name):
    result = _run(["/usr/sbin/sysctl", "-n", name], timeout=5)
    if result is None or result.returncode != 0:
        return None
    return result.stdout.strip()


def _power_source():
    result = _run(["/usr/bin/pmset", "-g", "batt"], timeout=5)
    if result is None or result.returncode != 0:
        return None
    text = result.stdout
    if "AC Power" in text:
        return "ac"
    if "Battery Power" in text:
        return "battery"
    return "unknown"


def host_snapshot():
    stat = os.statvfs(str(Path.home()))
    free_disk_gb = stat.f_bavail * stat.f_frsize / float(1 << 30)
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError as error:
        raise QualifyError(f"load average unavailable: {error}") from error
    cores = os.cpu_count() or 0
    processes = scan_processes()
    return {
        "captured_at": utc_now(),
        "platform": os.uname().sysname,
        "machine": os.uname().machine,
        "chip": _sysctl("machdep.cpu.brand_string") or "unknown",
        "cores": cores,
        "load1": load1,
        "load5": load5,
        "load15": load15,
        "load_per_core": load1 / float(cores) if cores else float("inf"),
        "free_disk_gb": free_disk_gb,
        "power_source": _power_source(),
        "provider_blockers": processes["provider_blockers"],
        "other_builds": processes["other_builds"],
    }


def doctor_failures(snapshot, load_limit=LOAD_PER_CORE_LIMIT):
    failures = []
    if snapshot.get("provider_blockers"):
        failures.append("provider/running-service process present")
    if snapshot.get("other_builds"):
        failures.append("other heavy build/test process present")
    if not (snapshot.get("load_per_core", float("inf")) <= load_limit):
        failures.append(f"host load per core above {load_limit}")
    if not (snapshot.get("free_disk_gb", 0.0) >= MIN_FREE_DISK_GB):
        failures.append(f"free disk below {MIN_FREE_DISK_GB:g} GiB")
    if snapshot.get("power_source") != "ac":
        failures.append("Mac AC power source is not confirmed")
    return failures


def hard_doctor_failures(snapshot):
    failures = []
    if snapshot.get("provider_blockers"):
        failures.append("provider/running-service process present")
    if snapshot.get("other_builds"):
        failures.append("other heavy build/test process present")
    return failures


def git_head(repo):
    result = _run(["/usr/bin/git", "-C", str(repo), "rev-parse", "HEAD"])
    require(result is not None and result.returncode == 0, f"cannot read git HEAD in {repo}")
    return result.stdout.strip()


def git_dirty(repo):
    result = _run(["/usr/bin/git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"])
    if result is None or result.returncode != 0:
        return True
    return bool(result.stdout.strip())


def bench_revision(binary):
    result = _run([str(binary), "--print-revision"], timeout=60)
    require(result is not None and result.returncode == 0, "bench binary --print-revision failed")
    revision = result.stdout.strip()
    require(SHORT_REV.fullmatch(revision) is not None, "bench --print-revision is not a clean hex revision")
    return revision


def metallib_digest(paths):
    require(isinstance(paths, (list, tuple)) and len(paths) > 0, "metallib_paths must be nonempty")
    entries = []
    names = set()
    for raw in paths:
        path = Path(raw).resolve()
        require(path.is_file(), f"metallib missing: {path}")
        name = path.name
        require(name not in names, "metallib basenames must be unique")
        names.add(name)
        entries.append({"name": name, "path": str(path), "sha256": sha256_file(path), "size": path.stat().st_size})
    lines = "".join(f"{entry['sha256']}  {entry['name']}\n" for entry in sorted(entries, key=lambda item: item["name"]))
    import hashlib

    return {"digest": hashlib.sha256(lines.encode("utf-8")).hexdigest(), "files": entries}


def model_weight_files(model_dir):
    root = Path(model_dir).resolve()
    require(root.is_dir(), f"model directory missing: {root}")
    files = sorted(
        [path for path in root.rglob("*.safetensors") if path.is_file()],
        key=lambda path: str(path.relative_to(root)),
    )
    require(len(files) > 0, f"no .safetensors weight files under {root}")
    return root, files


def model_artifact_digest(model_dir):
    import hashlib

    root, files = model_weight_files(model_dir)
    digest = hashlib.sha256()
    stats = {}
    total_bytes = 0
    for path in files:
        rel = str(path.relative_to(root))
        stat = path.stat()
        file_sha = sha256_file(path)
        digest.update(f"{file_sha}  {rel}\n".encode("utf-8"))
        stats[rel] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        total_bytes += stat.st_size
    return {
        "digest": digest.hexdigest(),
        "files": stats,
        "total_bytes": total_bytes,
        "root": str(root),
    }


def identity_digest(snapshot):
    from .common import canonical_sha256

    return canonical_sha256(
        {
            "sdk_commit": snapshot["sdk_commit"],
            "chip": snapshot["chip"],
            "mlx_swift_commit": snapshot["mlx_swift_commit"],
            "bench_binary_sha256": snapshot["bench_binary_sha256"],
            "bench_revision": snapshot["bench_revision"],
            "metallib_digest": snapshot["metallib_digest"],
            "metallib_files": [
                {"name": item["name"], "sha256": item["sha256"]}
                for item in snapshot["metallib_files"]
            ],
            "model_revision": snapshot["model_revision"],
            "weights_sha256": snapshot["weights_sha256"],
            "prompt_sha256": snapshot["prompt_sha256"],
        }
    )


def verify_identity(plan, repo, chip=None):
    sdk = plan["sdk"]
    model = plan["model"]
    prompt = plan["prompt"]
    chip = chip or _sysctl("machdep.cpu.brand_string") or "unknown"
    require(chip != "unknown", "host chip is unknown; refusing M5 scope claim")
    require(chip.startswith(plan["machine"]["chip_prefix"]),
            f"host chip {chip!r} does not match plan machine.chip_prefix {plan['machine']['chip_prefix']!r}")
    head = git_head(repo)
    require(head == sdk["commit"], f"repo HEAD {head} does not match pinned sdk commit")
    require(not git_dirty(repo), "repo worktree is dirty; clean build required")
    binary = Path(sdk["bench_binary"]).resolve()
    require(binary.is_file(), f"bench binary missing: {binary}")
    binary_sha = sha256_file(binary)
    require(binary_sha == sdk["bench_binary_sha256"], "bench binary SHA-256 differs from pin")
    revision = bench_revision(binary)
    require(sdk["commit"].startswith(revision), "bench build revision is not a prefix of the pinned commit")
    metallibs = metallib_digest(sdk["metallib_paths"])
    require(metallibs["digest"] == sdk["metallib_sha256"], "metallib digest differs from pin")
    weights = model_artifact_digest(model["path"])
    require(weights["digest"] == model["weights_sha256"], "model weights digest differs from pin")
    prompt_path = Path(prompt["path"]).resolve()
    require(prompt_path.is_file(), f"prompt file missing: {prompt_path}")
    prompt_sha = sha256_file(prompt_path)
    require(prompt_sha == prompt["sha256"], "prompt SHA-256 differs from pin")
    snapshot = {
        "captured_at": utc_now(),
        "repo": str(Path(repo).resolve()),
        "sdk_commit": head,
        "chip": chip,
        "cores": os.cpu_count() or 0,
        "mlx_swift_commit": sdk["mlx_swift_commit"],
        "bench_binary": str(binary),
        "bench_binary_sha256": binary_sha,
        "bench_revision": revision,
        "metallib_files": metallibs["files"],
        "metallib_digest": metallibs["digest"],
        "model_path": str(Path(model["path"]).resolve()),
        "model_revision": model["revision"],
        "weights_sha256": weights["digest"],
        "weight_files": weights["files"],
        "prompt_path": str(prompt_path),
        "prompt_sha256": prompt_sha,
    }
    snapshot["identity_sha256"] = identity_digest(snapshot)
    return snapshot


def recheck_identity(snapshot):
    binary = Path(snapshot["bench_binary"])
    require(binary.is_file() and sha256_file(binary) == snapshot["bench_binary_sha256"], "bench binary changed during run")
    for entry in snapshot["metallib_files"]:
        path = Path(entry["path"])
        require(path.is_file() and sha256_file(path) == entry["sha256"], "metallib changed during run")
    root = Path(snapshot["model_path"])
    for rel, expected in snapshot["weight_files"].items():
        path = root / rel
        require(path.is_file(), "model weight file missing after run")
        stat = path.stat()
        require(
            stat.st_size == expected["size"] and stat.st_mtime_ns == expected["mtime_ns"],
            "model weight file changed during run",
        )
    require(sha256_file(snapshot["prompt_path"]) == snapshot["prompt_sha256"], "prompt file changed during run")
