"""Fail-closed helpers shared by the inexact quality-proof harness."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path

SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40,64}$")

OFF_WORDS = frozenset({"0", "false", "no", "off"})


class ProofError(Exception):
    """Invalid plan, corpus, arm observation, pin, or tampered evidence."""


def require(condition, message):
    if not condition:
        raise ProofError(message)


def utc_now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_nonnegative_number(value):
    return is_finite_number(value) and value >= 0


def require_sha256(value, name):
    require(isinstance(value, str) and SHA256.fullmatch(value), f"{name} must be 64 lowercase hex")
    require(len(set(value)) > 1, f"{name} must not be a placeholder/repeated hash")
    return value


def require_commit(value, name):
    require(isinstance(value, str) and COMMIT.fullmatch(value), f"{name} must be a 40-64 char lowercase hex commit")
    return value


def require_nonempty(value, name):
    require(isinstance(value, str) and value.strip() != "", f"{name} must be a nonempty string")
    return value


def is_off(value):
    return value is None or str(value).strip().lower() in OFF_WORDS


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as error:
        raise ProofError(f"cannot read {path}: {error.strerror or error}") from error
    except json.JSONDecodeError as error:
        raise ProofError(f"invalid JSON in {path}: line {error.lineno} column {error.colno}") from error


def write_json(path, payload, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        if indent is None:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
        else:
            json.dump(payload, handle, indent=indent, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_sha256(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def f32_to_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def bits_to_f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def round_f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]
