"""Small fail-closed helpers shared by the qualification harness."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40,64}$")
SHORT_REV = re.compile(r"^[0-9a-f]{7,64}$")
SECRET_KEY = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.I)


class QualifyError(Exception):
    """Invalid plan, receipt, pin or other fail-closed condition."""


class GuardError(QualifyError):
    """Host/lane guard refused execution."""


class IdentityError(QualifyError):
    """Pinned identity check failed."""


class ValidationError(QualifyError):
    """A driver receipt or metrics output failed validation."""


def require(condition, message):
    if not condition:
        raise QualifyError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def is_positive_number(value):
    return is_finite_number(value) and value > 0


def is_nonnegative_number(value):
    return is_finite_number(value) and value >= 0


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_placeholder_hash(value):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        return True
    return len(set(value)) == 1


def require_sha256(value, name):
    require(isinstance(value, str) and SHA256.fullmatch(value), f"{name} must be 64 lowercase hex")
    require(not is_placeholder_hash(value), f"{name} must not be a placeholder/repeated hash")
    return value


def require_commit(value, name):
    require(isinstance(value, str) and COMMIT.fullmatch(value), f"{name} must be a 40-64 char lowercase commit")
    return value


def require_clean_string(value, name):
    require(isinstance(value, str) and value.strip() != "", f"{name} must be a nonempty string")
    return value


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as error:
        raise QualifyError(f"cannot read {path}: {error.strerror or error}") from error
    except json.JSONDecodeError as error:
        raise QualifyError(f"invalid JSON in {path}: line {error.lineno} column {error.colno}") from error


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_sha256(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def token_list_sha256(tokens):
    """Digest of an integer token list without storing the tokens in summaries."""
    return hashlib.sha256(
        json.dumps(tokens, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
