"""Shared fail-closed helpers for the paged checkpoint qualification harness."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UNIT = "W2-08"
SCHEMA_VERSION = 1
RECEIPT_KIND = "paged-kv-ssd-checkpoint-qualification-receipt"

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
PLACEHOLDER = re.compile(r"<[^>]+>|REPLACE_ME")


class PCQError(Exception):
    """Base error for invalid input, provenance or receipts."""


class ValidationError(PCQError):
    """A manifest, plan, registry or receipt failed validation."""


class GuardError(PCQError):
    """A hardware or lane guard refused the run."""


class IdentityError(PCQError):
    """A pin or provenance check failed."""


class CommandError(PCQError):
    """A required command could not be run."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(value: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValidationError("timestamp must be a non-empty string")
    try:
        text = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValidationError(f"invalid ISO-8601 timestamp: {value!r}") from error
    if parsed.tzinfo is None:
        raise ValidationError(f"timestamp has no timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_hex40(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX40.fullmatch(value))


def is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def is_placeholder(value: Any) -> bool:
    return isinstance(value, str) and bool(PLACEHOLDER.search(value))


def reject_placeholders(value: Any, where: str = "receipt") -> None:
    if isinstance(value, str):
        if PLACEHOLDER.search(value):
            raise ValidationError(f"{where}: placeholder value is not evidence: {value!r}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "log_tail":
                continue
            reject_placeholders(item, f"{where}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            reject_placeholders(item, f"{where}[{index}]")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256_bytes(data)


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValidationError(f"missing JSON file: {path}") from error
    except json.JSONDecodeError as error:
        raise ValidationError(f"invalid JSON in {path}: {error}") from error


def write_json(path: Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def clean_relative_path(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or value.startswith("/") or "\\" in value:
        raise ValidationError(f"{name}: expected a relative POSIX path")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValidationError(f"{name}: unsafe relative path {value!r}")
    return value


def tail_text(text: str, limit: int = 2000) -> str:
    cleaned = "".join(ch if ch in "\n\t" or ord(ch) >= 32 else "?" for ch in text)
    return cleaned[-limit:]


def monotonic_ms(start: float) -> int:
    return max(0, int(round((time.monotonic() - start) * 1000)))


def path_under_repo(repo: Path, value: str) -> Path:
    path = (repo / value).resolve()
    root = repo.resolve()
    if path != root and root not in path.parents:
        raise ValidationError(f"path escapes repository: {value}")
    return path


def environment_without_switches(switches: list[dict[str, Any]], base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    for entry in switches:
        env.pop(entry["key"], None)
    return env
