#!/usr/bin/env python3
"""Report what a macOS CI job writes to its disk. Report-only: it never fails a job.

  disk-use.py start   after the checkout: records the disk counters and the folder sizes
  disk-use.py end     last step: prints the bytes written since the start and the folders that grew

Bytes written come from the VM's block storage counters (`ioreg`, "Bytes (Write)"
since boot), which is what the host's SSD receives. Where they went is the
growth of each folder under ROOTS, from `du -xk -d DEPTH` at the start and at
the end; `df` gives the total.
Files that a job wrote and then deleted count in the counters only.

Every command runs in its own session with a time limit. At the limit it is
killed and not waited for, so a slow or stuck folder cannot hold the job.
"""

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

HOME = Path.home()
TEMP = Path(os.environ.get("RUNNER_TEMP", "/tmp"))
WORKSPACE = Path(os.environ.get("GITHUB_WORKSPACE", os.getcwd()))
STATE = TEMP / "disk-use-start.json"
# Only the folders that CI jobs write. A walk of all of $HOME does not end in
# 20 s on these VMs; df gives the total.
ROOTS = [str(HOME / "actions-runner/_work"), str(HOME / "Library/Caches"), str(HOME / ".cache"),
         str(HOME / "Library/Developer"), str(HOME / "Library/Logs"), "/private/var/folders", "/private/tmp"]
DEPTH = 3
SECONDS = 20
TOP = 25
MIB = 2**20


def say(text):
    print(text, flush=True)


def command(argv, seconds=SECONDS):
    """The stdout of argv, or None when it fails to finish in `seconds`."""
    with tempfile.TemporaryFile(mode="w+") as out:
        process = subprocess.Popen(argv, stdout=out, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                   start_new_session=True)
        deadline = time.monotonic() + seconds
        while process.poll() is None:
            if time.monotonic() > deadline:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                say(f"{argv[0]} stopped after {seconds} s: {' '.join(argv[1:])}")
                return None
            time.sleep(0.2)
        out.seek(0)
        return out.read()


def counters():
    """Bytes written since boot, summed over the block storage drivers."""
    text = command(["ioreg", "-r", "-c", "IOBlockStorageDriver", "-k", "Statistics"]) or ""
    return sum(int(value) for value in re.findall(r'"Bytes \(Write\)"=(\d+)', text))


def used_kib():
    """KiB in use on the volumes of / and the workspace, from `df -k`."""
    text = command(["df", "-k", "/", str(WORKSPACE)]) or ""
    return {line.split()[-1]: int(line.split()[2]) for line in text.splitlines()[1:] if len(line.split()) > 5}


def sizes():
    """{folder: KiB} for the folders down to DEPTH under each root."""
    found = {}
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        text = command(["du", "-xk", "-d", str(DEPTH), root]) or ""
        for line in text.splitlines():
            kib, _, folder = line.partition("\t")
            if kib.isdigit():
                found[folder] = int(kib)
    return found


def snapshot():
    began = time.monotonic()
    state = {"written": counters(), "used_kib": used_kib(), "sizes": sizes()}
    say(f"Disk counters: {state['written'] / MIB:.0f} MiB written since boot "
        f"(measured in {time.monotonic() - began:.0f} s).")
    for volume, kib in state["used_kib"].items():
        say(f"{volume}: {kib / 1024:.0f} MiB in use.")
    return state


def start():
    STATE.write_text(json.dumps(snapshot()))


def end():
    now = snapshot()
    swap = command(["sysctl", "-n", "vm.swapusage"])
    if swap:
        say(f"Swap: {swap.strip()}")
    try:
        before = json.loads(STATE.read_text())
    except (OSError, ValueError):
        say("No start record: the start step did not run.")
        return
    lines = [f"Written since the start step: {(now['written'] - before['written']) / MIB:.0f} MiB "
             f"(the start step saw {before['written'] / MIB:.0f} MiB since boot)."]
    for volume, kib in now["used_kib"].items():
        if volume in before["used_kib"]:
            lines.append(f"Use of {volume} grew by {(kib - before['used_kib'][volume]) / 1024:.0f} MiB.")
    growth = {folder: kib - before["sizes"].get(folder, 0) for folder, kib in now["sizes"].items()}
    lines += ["", f"Folders that grew most (down to {DEPTH} levels; a folder includes its subfolders):", "",
              "| Folder | MiB grown | MiB now |", "|---|---|---|"]
    for folder, kib in sorted(growth.items(), key=lambda item: -item[1])[:TOP]:
        lines.append(f"| `{folder}` | {kib / 1024:.0f} | {now['sizes'][folder] / 1024:.0f} |")
    text = "\n".join(lines)
    say(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as handle:
            handle.write("### Disk use\n\n" + text + "\n")


def main():
    try:
        {"start": start, "end": end}[sys.argv[1]]()
    except Exception as error:  # Report-only: print and go on.
        say(f"disk-use: {error!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
