#!/usr/bin/env python3
"""Report what a macOS CI job writes to its disk. Report-only: it never fails a job.

  disk-use.py start   after the checkout: records the disk counters and a time marker
  disk-use.py end     last step: prints the bytes written since the start and where they went

Bytes written come from the VM's block storage counters (`ioreg`, "Bytes (Write)"
since boot), which is what the host's SSD receives. Where they went is the size
of the job's folders (`du`) and the files changed since the start marker,
summed by folder. Files that a job wrote and then deleted count in the
counters only.
"""

import json
import os
from pathlib import Path
import re
import stat as kinds
import subprocess
import sys
import time

HOME = Path.home()
TEMP = Path(os.environ.get("RUNNER_TEMP", "/tmp"))
WORKSPACE = Path(os.environ.get("GITHUB_WORKSPACE", os.getcwd()))
STATE = TEMP / "disk-use-start.json"
MARKER = TEMP / "disk-use-start.marker"
FOLDERS = [
    WORKSPACE, WORKSPACE / ".build", TEMP, TEMP / "test-products", TEMP / "metallib", TEMP / "profraw",
    TEMP / "results", HOME / "Library/Caches", HOME / ".cache", HOME / "Library/Developer/Xcode/DerivedData",
    HOME / "Library/Logs/DiagnosticReports", Path("/private/tmp"),
    Path(os.environ.get("TMPDIR", "/private/var/folders")), Path("/System/Volumes/VM"),
]
ROOTS = [HOME, Path("/private/tmp"), Path("/private/var/folders"), Path("/System/Volumes/VM")]
DEPTH = 5
# The end step stops each du and the file walk at these budgets, so it can never hold a job.
DU_SECONDS = 10
WALK_SECONDS = 60
TOP = 20
MIB = 2**20


def counters():
    """{"read": bytes, "write": bytes} since boot, summed over the block storage drivers."""
    text = subprocess.run(["ioreg", "-r", "-c", "IOBlockStorageDriver", "-k", "Statistics"],
                          capture_output=True, text=True, timeout=30).stdout
    return {kind.lower(): sum(int(value) for value in re.findall(rf'"Bytes \({kind}\)"=(\d+)', text))
            for kind in ("Read", "Write")}


def used_kib():
    """KiB in use on the volumes of / and the workspace, from `df -k`."""
    text = subprocess.run(["df", "-k", "/", str(WORKSPACE)], capture_output=True, text=True, timeout=30).stdout
    print(text, end="")
    return {line.split()[-1]: int(line.split()[2]) for line in text.splitlines()[1:] if len(line.split()) > 5}


def du_kib(path):
    try:
        result = subprocess.run(["du", "-skx", str(path)], capture_output=True, text=True, timeout=DU_SECONDS)
    except subprocess.TimeoutExpired:
        return None
    fields = result.stdout.split()
    return int(fields[0]) if fields and fields[0].isdigit() else None


def changed_files(since):
    """({folder (DEPTH path parts): bytes} of the regular files changed after `since`, complete).

    The walk stays on each root's volume, follows no link and stops after WALK_SECONDS.
    """
    sums = {}
    seen = set()
    deadline = time.monotonic() + WALK_SECONDS
    for root in ROOTS:
        try:
            device = os.lstat(root).st_dev
        except OSError:
            continue
        for directory, folders, files in os.walk(root, onerror=lambda _: None):
            if time.monotonic() > deadline:
                return sums, False
            kept = []
            for name in folders:
                try:
                    if os.lstat(os.path.join(directory, name)).st_dev == device:
                        kept.append(name)
                except OSError:
                    pass
            folders[:] = kept
            for name in files:
                path = os.path.join(directory, name)
                try:
                    info = os.lstat(path)
                except OSError:
                    continue
                # ctime: tar keeps an unpacked file's mtime, not its ctime.
                if not kinds.S_ISREG(info.st_mode) or max(info.st_mtime, info.st_ctime) < since:
                    continue
                if (info.st_dev, info.st_ino) in seen:
                    continue
                seen.add((info.st_dev, info.st_ino))
                folder = "/" + "/".join(Path(path).parts[1:DEPTH + 1])
                sums[folder] = sums.get(folder, 0) + info.st_blocks * 512
    return sums, True


def start():
    state = {"time": time.time(), "counters": counters(), "used_kib": used_kib()}
    STATE.write_text(json.dumps(state))
    MARKER.touch()
    print(f"Disk counters since boot: {state['counters']['write'] / MIB:.0f} MiB written, "
          f"{state['counters']['read'] / MIB:.0f} MiB read.")


def end():
    now = counters()
    used = used_kib()
    print(f"Disk counters since boot: {now['write'] / MIB:.0f} MiB written, {now['read'] / MIB:.0f} MiB read.")
    lines = []
    try:
        state = json.loads(STATE.read_text())
    except (OSError, ValueError):
        state = None
    if state:
        written = (now["write"] - state["counters"]["write"]) / MIB
        lines.append(f"Written since the start step: {written:.0f} MiB "
                     f"(the start step saw {state['counters']['write'] / MIB:.0f} MiB since boot).")
        for volume, kib in used.items():
            if volume in state["used_kib"]:
                lines.append(f"Use of {volume} grew by {(kib - state['used_kib'][volume]) / 1024:.0f} MiB.")
    lines.append("")
    lines.append("| Folder | MiB |")
    lines.append("|---|---|")
    for folder in FOLDERS:
        kib = du_kib(folder) if folder.exists() else None
        if kib is not None:
            lines.append(f"| `{folder}` | {kib / 1024:.0f} |")
    if state:
        began = time.monotonic()
        sums, complete = changed_files(state["time"])
        walked = time.monotonic() - began
        lines.append("")
        lines.append(f"Files changed since the start step, largest {TOP} folders:")
        lines.append("")
        lines.append("| Folder | MiB |")
        lines.append("|---|---|")
        for folder, size in sorted(sums.items(), key=lambda item: -item[1])[:TOP]:
            lines.append(f"| `{folder}` | {size / MIB:.0f} |")
        lines.append(f"| all | {sum(sums.values()) / MIB:.0f} |")
        if not complete:
            lines.append(f"The walk stopped after {WALK_SECONDS} s; the table is partial.")
        else:
            lines.append(f"The walk took {walked:.0f} s.")
    text = "\n".join(lines)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as handle:
            handle.write("### Disk use\n\n" + text + "\n")


def main():
    try:
        {"start": start, "end": end}[sys.argv[1]]()
    except Exception as error:  # Report-only: print and go on.
        print(f"disk-use: {error!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
