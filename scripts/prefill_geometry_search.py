#!/usr/bin/env python3
"""Offline continuous search for CBv2 prefill chunk and solo-stripe geometry.

This is a planning and measurement harness, not an inference change. It never
mutates scheduler defaults, switches or serving profiles. Every geometry is an
explicit candidate: changing the partition changes forward shapes (and can
change numerics on recurrent / fixed-grid models), so any candidate reaching
production needs the quality and token-parity gates recorded in the output.

What it does:

* models the exact chunk partition of the base scheduler for text prompts
  (plain prefill chunk when in company, wider solo stripe when alone);
* reads real ``BenchCBv2`` campaign receipts (``schemaVersion == 2``) and
  aggregates prefill latency and peak memory by geometry and prompt length;
* fits a deterministic Gaussian-process surrogate over continuous
  ``(log2 chunk, log2 solo-chunk, log2 promptTokens)`` geometry space plus a
  linear peak-memory model, then optimises continuously and snaps to the
  executable granularity lattice;
* proposes the next hardware measurements by expected improvement and emits
  valid ``BenchCBv2`` campaign commands for an assigned GPU lane;
* can run a closed-loop campaign when given a benchmark command, adding each
  measured receipt back to the surrogate; GPU/M5 evidence is UNRUN here.

The historical Qwen 3.6 A3B ledger values are a separate, explicitly labelled
lab prior on a different artifact/chip, never a current-head measurement.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Sequence

BASE_COMMIT = "70a1522f847e706f9e9bb7052df9cfe4f2cb2d48"
SCHEMA = "prefill-geometry-search/v1"
PARENT_GEOMETRY = (512, None)
GIB = 1024**3
GPU_EVIDENCE = "UNRUN"
SWIFT_EVIDENCE = "UNRUN"
PYTHON_EVIDENCE = "device-cpu-unittest"
HISTORICAL_SOURCE = "benchmarks/qwen36-a3b/OPTIMIZATION_LEDGER.md"

# Matched-median prefill latencies (ms) from the historical Qwen 3.6 35B-A3B
# ledger for chunk/stripe N/N configurations. Used only as a labelled offline
# prior so the continuous search has real measured shape to calibrate against.
HISTORICAL_PREFILL_MS: dict[int, dict[int, float]] = {
    8192: {
        512: 2986.7,
        1024: 2207.0,
        2048: 2061.0,
        4096: 1734.9,
        8192: 1714.8,
        16384: 1682.0,
    },
    32768: {
        512: 14647.6,
        1024: 11442.3,
        2048: 10089.3,
        4096: 9962.8,
        8192: 9640.7,
        16384: 9752.3,
    },
}

# Peak memory reported by the same historical ledger (GiB).
HISTORICAL_PEAK_GIB: dict[tuple[int, int], float] = {
    (8192, 8192): 23.86,
    (32768, 8192): 29.09,
    (32768, 16384): 36.77,
}


class GeometrySearchError(ValueError):
    """Fail-closed input or search error."""


@dataclass(frozen=True)
class Geometry:
    prefill_chunk: int
    solo_stripe: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.prefill_chunk, int) or isinstance(self.prefill_chunk, bool):
            raise GeometrySearchError("prefill_chunk must be an integer")
        if self.prefill_chunk <= 0:
            raise GeometrySearchError("prefill_chunk must be positive")
        if self.solo_stripe is not None:
            if not isinstance(self.solo_stripe, int) or isinstance(self.solo_stripe, bool):
                raise GeometrySearchError("solo_stripe must be an integer or None")
            if self.solo_stripe <= 0:
                raise GeometrySearchError("solo_stripe must be positive")

    @property
    def canonical(self) -> "Geometry":
        """Match the scheduler: a stripe at or below the plain chunk is ignored."""
        if self.solo_stripe is None or self.solo_stripe <= self.prefill_chunk:
            return Geometry(self.prefill_chunk, None)
        return self

    @property
    def solo_chunk(self) -> int:
        canonical = self.canonical
        return canonical.solo_stripe or canonical.prefill_chunk

    @property
    def stripe_on(self) -> bool:
        return self.canonical.solo_stripe is not None

    def label(self) -> str:
        canonical = self.canonical
        stripe = canonical.solo_stripe if canonical.solo_stripe is not None else "off"
        return f"chunk={canonical.prefill_chunk},stripe={stripe}"

    def flags(self) -> list[str]:
        canonical = self.canonical
        flags = ["--prefill-chunk", str(canonical.prefill_chunk)]
        if canonical.solo_stripe is not None:
            flags += ["--solo-stripe", str(canonical.solo_stripe)]
        return flags

    def to_dict(self) -> dict[str, Any]:
        canonical = self.canonical
        return {
            "prefillChunk": canonical.prefill_chunk,
            "soloStripe": canonical.solo_stripe,
            "soloChunk": self.solo_chunk,
            "label": self.label(),
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Geometry":
        return Geometry(int(data["prefillChunk"]), data.get("soloStripe"))


@dataclass(frozen=True)
class SearchDomain:
    granularity: int = 128
    chunk_min: int = 128
    chunk_max: int = 32768
    stripe_max: int = 32768
    allow_stripe: bool = True

    def __post_init__(self) -> None:
        if self.granularity <= 0:
            raise GeometrySearchError("granularity must be positive")
        if self.chunk_min <= 0 or self.chunk_max < self.chunk_min:
            raise GeometrySearchError("invalid chunk bounds")
        if self.stripe_max < self.chunk_min:
            raise GeometrySearchError("stripe_max must be at least chunk_min")

    def aligned_bounds(self) -> tuple[int, int, int]:
        g = self.granularity
        low = ((self.chunk_min + g - 1) // g) * g
        high = (self.chunk_max // g) * g
        stripe_high = (self.stripe_max // g) * g
        if low > high or stripe_high < low:
            raise GeometrySearchError("search domain contains no aligned geometry")
        return low, high, stripe_high

    def validate_geometry(self, geometry: Geometry) -> Geometry:
        low, high, stripe_high = self.aligned_bounds()
        canonical = geometry.canonical
        if canonical.prefill_chunk % self.granularity != 0:
            raise GeometrySearchError(
                f"chunk {canonical.prefill_chunk} is not a multiple of {self.granularity}")
        if not (low <= canonical.prefill_chunk <= high):
            raise GeometrySearchError(
                f"chunk {canonical.prefill_chunk} is outside [{low}, {high}]")
        if canonical.solo_stripe is not None:
            if not self.allow_stripe:
                raise GeometrySearchError("solo stripe is disabled in this domain")
            if canonical.solo_stripe % self.granularity != 0:
                raise GeometrySearchError("stripe is not aligned to the granularity")
            if canonical.solo_stripe > stripe_high:
                raise GeometrySearchError(
                    f"stripe {canonical.solo_stripe} is outside the domain maximum {stripe_high}")
        return canonical

    def lattice(self) -> list[Geometry]:
        low, high, stripe_high = self.aligned_bounds()
        g = self.granularity
        out: list[Geometry] = []
        for chunk in range(low, high + 1, g):
            out.append(Geometry(chunk, None))
            if self.allow_stripe:
                start = chunk + g
                for stripe in range(start, stripe_high + 1, g):
                    out.append(Geometry(chunk, stripe))
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_chunks(
    prompt_tokens: int,
    geometry: Geometry,
    *,
    solo: bool = True,
    alignment: int | None = None,
    stripe_fits_capacity: bool = True,
) -> list[int]:
    """Return the forward chunk lengths the base scheduler gives a text prompt.

    ``solo`` selects the widened solo stripe when armed; in company the plain
    ``prefillChunkSize`` is used. This mirrors the uncapacitated text path;
    ``stripe_fits_capacity=False`` models the scheduler's one-shot capacity
    fallback that shrinks a striped solo chunk back to the plain chunk.
    ``alignment`` models the optional fixed-grid model capability, which cuts
    at multiples of alignment and the prompt end.
    """
    if type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise GeometrySearchError("prompt_tokens must be a positive integer")
    if alignment is not None:
        if type(alignment) is not int or alignment <= 0:
            raise GeometrySearchError("alignment must be positive")
        cuts: list[int] = []
        start = 0
        while start < prompt_tokens:
            end = min(((start // alignment) + 1) * alignment, prompt_tokens)
            cuts.append(end - start)
            start = end
        return cuts
    canonical = geometry.canonical
    if solo and canonical.solo_stripe is not None and not stripe_fits_capacity:
        cap = canonical.prefill_chunk
    else:
        cap = canonical.solo_chunk if solo else canonical.prefill_chunk
    cuts = []
    start = 0
    while start < prompt_tokens:
        n = min(cap, prompt_tokens - start)
        cuts.append(n)
        start += n
    return cuts


def partition_signature(
    geometry: Geometry,
    prompt_lengths: Sequence[int],
    *,
    solo: bool = True,
) -> tuple[tuple[int, ...], ...]:
    parts: list[tuple[int, ...]] = []
    for prompt_tokens in prompt_lengths:
        parts.append(tuple(plan_chunks(prompt_tokens, geometry, solo=solo)))
    return tuple(parts)


@dataclass(frozen=True)
class Observation:
    geometry: Geometry
    prompt_tokens: int
    prefill_ms: float
    peak_memory_bytes: int | None = None
    source: str = ""
    kind: str = "receipt"

    def __post_init__(self) -> None:
        if type(self.prompt_tokens) is not int or self.prompt_tokens <= 0:
            raise GeometrySearchError("observation prompt_tokens must be a positive integer")
        if not math.isfinite(self.prefill_ms) or self.prefill_ms <= 0:
            raise GeometrySearchError("observation prefill_ms must be finite and positive")
        if self.peak_memory_bytes is not None and (
            type(self.peak_memory_bytes) is not int or self.peak_memory_bytes <= 0
        ):
            raise GeometrySearchError("peak_memory_bytes must be a positive integer or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "geometry": self.geometry.canonical.to_dict(),
            "promptTokens": self.prompt_tokens,
            "prefillMs": self.prefill_ms,
            "peakMemoryBytes": self.peak_memory_bytes,
            "source": self.source,
            "kind": self.kind,
        }


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise GeometrySearchError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise GeometrySearchError(f"non-finite JSON constant: {value}")


def _check_json_finite(value: Any) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise GeometrySearchError("non-finite JSON number")
    elif isinstance(value, dict):
        for item in value.values():
            _check_json_finite(item)
    elif isinstance(value, list):
        for item in value:
            _check_json_finite(item)


def strict_json_loads(text: str, source: str = "json") -> Any:
    try:
        data = json.loads(
            text,
            object_pairs_hook=_strict_object_pairs,
            parse_constant=_reject_json_constant,
        )
    except GeometrySearchError as exc:
        raise GeometrySearchError(f"{source}: {exc}") from exc
    except (json.JSONDecodeError, ValueError, OverflowError) as exc:
        raise GeometrySearchError(f"{source}: invalid JSON: {exc}") from exc
    try:
        _check_json_finite(data)
    except GeometrySearchError as exc:
        raise GeometrySearchError(f"{source}: {exc}") from exc
    return data


def _require_string(data: dict[str, Any], field: str, source: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value:
        raise GeometrySearchError(f"{source}: missing or invalid string {field}")
    return value


def _require_hex(data: dict[str, Any], field: str, source: str,
                 minimum: int, maximum: int) -> str:
    value = data.get(field)
    if (
        not isinstance(value, str)
        or not (minimum <= len(value) <= maximum)
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise GeometrySearchError(f"{source}: invalid provenance {field}")
    return value


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def observation_from_receipt(data: Any, source: str = "receipt") -> Observation:
    """Validate and convert a prefill BenchCBv2 campaign receipt.

    Requires the full CampaignReceipt provenance and strict JSON types, and
    only accepts the prefill profile with MTP disabled: a decode/full profile
    receipt or an MTP receipt does not isolate prefill timing.
    """
    if not isinstance(data, dict):
        raise GeometrySearchError(f"{source}: receipt is not an object")
    if not _is_strict_int(data.get("schemaVersion")) or data["schemaVersion"] != 2:
        raise GeometrySearchError(f"{source}: unsupported receipt schema")
    if data.get("profile") != "prefill":
        raise GeometrySearchError(f"{source}: receipt profile must be prefill")
    if not _is_strict_int(data.get("mtpDepth")) or data["mtpDepth"] != 0:
        raise GeometrySearchError(f"{source}: receipt mtpDepth must be 0")
    if data.get("outputParity") is not None or data.get("verificationRoute") is not None:
        raise GeometrySearchError(f"{source}: prefill receipt cannot claim parity metadata")
    _require_string(data, "modelPath", source)
    _require_hex(data, "modelRevision", source, 40, 64)
    _require_hex(data, "sourceRevision", source, 7, 64)
    _require_hex(data, "mlxSwiftRevision", source, 40, 64)
    _require_hex(data, "promptSHA256", source, 64, 64)
    if not isinstance(data.get("generatedText"), str):
        raise GeometrySearchError(f"{source}: missing or invalid string generatedText")
    owner = _require_string(data, "gpuLockOwner", source)
    if not owner.strip():
        raise GeometrySearchError(f"{source}: empty gpuLockOwner")
    route_summary = data.get("routeSummary")
    if not isinstance(route_summary, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in route_summary.items()
    ):
        raise GeometrySearchError(f"{source}: missing or invalid routeSummary")
    prompt_ids = data.get("promptTokenIDs")
    if (
        not isinstance(prompt_ids, list)
        or not all(_is_strict_int(token) for token in prompt_ids)
        or not (80 <= len(prompt_ids) <= 70_000)
    ):
        raise GeometrySearchError(f"{source}: invalid promptTokenIDs")
    generated_ids = data.get("generatedTokenIDs")
    if (
        not isinstance(generated_ids, list)
        or not all(_is_strict_int(token) for token in generated_ids)
    ):
        raise GeometrySearchError(f"{source}: invalid generatedTokenIDs")
    requested = data.get("requestedGeneratedTokens")
    if not _is_strict_int(requested) or requested != 1_024:
        raise GeometrySearchError(f"{source}: requestedGeneratedTokens must be 1024")
    if len(generated_ids) != requested:
        raise GeometrySearchError(f"{source}: generatedTokenIDs length mismatch")
    phase = data.get("phaseMetrics")
    if not isinstance(phase, dict):
        raise GeometrySearchError(f"{source}: missing phaseMetrics")
    prompt_tokens = phase.get("promptTokens")
    submitted = phase.get("submittedAt")
    first = phase.get("firstTokenAt")
    last = phase.get("lastTokenAt")
    generated = phase.get("generatedTokens")
    if not _is_strict_int(prompt_tokens) or prompt_tokens <= 0:
        raise GeometrySearchError(f"{source}: invalid phaseMetrics promptTokens")
    if prompt_tokens != len(prompt_ids):
        raise GeometrySearchError(f"{source}: phaseMetrics promptTokens mismatch")
    if not (_is_finite_number(submitted) and _is_finite_number(first)
            and _is_finite_number(last)):
        raise GeometrySearchError(f"{source}: invalid phaseMetrics times")
    submitted_f = float(submitted)
    first_f = float(first)
    last_f = float(last)
    if first_f <= submitted_f:
        raise GeometrySearchError(f"{source}: non-positive prefill duration")
    if last_f < first_f:
        raise GeometrySearchError(f"{source}: lastTokenAt precedes firstTokenAt")
    if not _is_strict_int(generated) or generated != len(generated_ids):
        raise GeometrySearchError(f"{source}: phaseMetrics generatedTokens mismatch")
    chunk = data.get("prefillChunk")
    if not _is_strict_int(chunk) or chunk <= 0:
        raise GeometrySearchError(f"{source}: prefillChunk must be a positive integer")
    raw_stripe = data.get("soloStripe")
    if raw_stripe is not None and (not _is_strict_int(raw_stripe) or raw_stripe <= 0):
        raise GeometrySearchError(f"{source}: soloStripe must be a positive integer or null")
    peak = data.get("peakMemoryBytes")
    if not _is_strict_int(peak) or peak <= 0:
        raise GeometrySearchError(f"{source}: peakMemoryBytes must be a positive integer")
    return Observation(
        geometry=Geometry(chunk, raw_stripe).canonical,
        prompt_tokens=prompt_tokens,
        prefill_ms=(first_f - submitted_f) * 1000.0,
        peak_memory_bytes=peak,
        source=source,
        kind="receipt",
    )


def load_receipts(paths: Sequence[str]) -> tuple[list[Observation], list[str]]:
    observations: list[Observation] = []
    errors: list[str] = []
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            files.append(path)
        else:
            raise GeometrySearchError(f"receipt path does not exist: {raw}")
    for file in files:
        try:
            data = strict_json_loads(file.read_text(), source=str(file))
        except (OSError, GeometrySearchError, OverflowError) as exc:
            errors.append(str(exc))
            continue
        try:
            observations.append(observation_from_receipt(data, source=str(file)))
        except (GeometrySearchError, OverflowError) as exc:
            errors.append(str(exc))
    return observations, errors


def historical_observations() -> list[Observation]:
    rows: list[Observation] = []
    for prompt_tokens in sorted(HISTORICAL_PREFILL_MS):
        for chunk, ms in sorted(HISTORICAL_PREFILL_MS[prompt_tokens].items()):
            peak_gib = HISTORICAL_PEAK_GIB.get((prompt_tokens, chunk))
            peak_bytes = None if peak_gib is None else int(round(peak_gib * GIB))
            rows.append(
                Observation(
                    geometry=Geometry(chunk, None),
                    prompt_tokens=prompt_tokens,
                    prefill_ms=ms,
                    peak_memory_bytes=peak_bytes,
                    source=f"{HISTORICAL_SOURCE}#historical-qwen36-a3b",
                    kind="historical_ledger",
                ))
    return rows


def aggregate_observations(observations: Iterable[Observation]) -> list[Observation]:
    groups: dict[tuple[Geometry, int], list[Observation]] = {}
    for obs in observations:
        key = (obs.geometry.canonical, obs.prompt_tokens)
        groups.setdefault(key, []).append(obs)
    out: list[Observation] = []
    for (geometry, prompt_tokens), rows in sorted(
        groups.items(),
        key=lambda item: (item[0][0].prefill_chunk, item[0][0].solo_stripe or 0, item[0][1]),
    ):
        prefill = statistics.median(o.prefill_ms for o in rows)
        peaks = [o.peak_memory_bytes for o in rows if o.peak_memory_bytes is not None]
        peak = int(round(statistics.median(peaks))) if peaks else None
        sources = sorted({o.source for o in rows if o.source})
        kinds = sorted({o.kind for o in rows})
        out.append(
            Observation(
                geometry=geometry,
                prompt_tokens=prompt_tokens,
                prefill_ms=prefill,
                peak_memory_bytes=peak,
                source="; ".join(sources),
                kind=kinds[0] if len(kinds) == 1 else "mixed",
            ))
    return out


def _cholesky(matrix: list[list[float]]) -> list[list[float]]:
    n = len(matrix)
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            total = matrix[i][j] - sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                if total <= 0.0:
                    raise GeometrySearchError("matrix is not positive definite")
                chol[i][j] = math.sqrt(total)
            else:
                chol[i][j] = total / chol[j][j]
    return chol


def _chol_solve(chol: list[list[float]], rhs: Sequence[float]) -> list[float]:
    n = len(chol)
    y = [0.0] * n
    for i in range(n):
        y[i] = (rhs[i] - sum(chol[i][k] * y[k] for k in range(i))) / chol[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(chol[k][i] * x[k] for k in range(i + 1, n))) / chol[i][i]
    return x


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _normal_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class GPHyperparameters:
    length_geom: float
    length_prompt: float
    signal_variance: float
    noise_variance: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class GPModel:
    """Deterministic ARD-RBF Gaussian process on log per-token prefill latency."""

    _LENGTH_GEOM = (0.5, 1.0, 2.0, 4.0)
    _LENGTH_PROMPT = (1.0, 2.0, 4.0)
    _SIGNAL = (0.25, 1.0, 4.0)
    _NOISE = (1e-4, 1e-3, 1e-2)

    def __init__(self, observations: Sequence[Observation]) -> None:
        self.observations = aggregate_observations(observations)
        if not self.observations:
            raise GeometrySearchError("at least one observation is required")
        self.features = [
            self._features(o.geometry.prefill_chunk, o.geometry.solo_chunk, o.prompt_tokens)
            for o in self.observations
        ]
        self.targets = [
            math.log(o.prefill_ms / o.prompt_tokens) for o in self.observations
        ]
        self.mean_target = statistics.fmean(self.targets)
        self.centered = [y - self.mean_target for y in self.targets]
        self.hyperparameters = self._select_hyperparameters()
        self.chol, self.alpha = self._factor(self.hyperparameters)

    @staticmethod
    def _features(chunk: float, solo_chunk: float, prompt_tokens: float) -> tuple[float, float, float]:
        return (
            math.log2(chunk),
            math.log2(solo_chunk),
            math.log2(prompt_tokens),
        )

    def _kernel(self, a: tuple[float, float, float], b: tuple[float, float, float],
                hyper: GPHyperparameters) -> float:
        d0 = (a[0] - b[0]) / hyper.length_geom
        d1 = (a[1] - b[1]) / hyper.length_geom
        d2 = (a[2] - b[2]) / hyper.length_prompt
        return hyper.signal_variance * math.exp(-0.5 * (d0 * d0 + d1 * d1 + d2 * d2))

    def _factor(self, hyper: GPHyperparameters) -> tuple[list[list[float]], list[float]]:
        n = len(self.features)
        matrix = [
            [
                self._kernel(self.features[i], self.features[j], hyper)
                + (hyper.noise_variance if i == j else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        jitter = 1e-9
        for _ in range(8):
            try:
                chol = _cholesky(matrix)
                break
            except GeometrySearchError:
                for i in range(n):
                    matrix[i][i] += jitter
                jitter *= 10.0
        else:
            raise GeometrySearchError("could not factor GP covariance")
        alpha = _chol_solve(chol, self.centered)
        return chol, alpha

    def _select_hyperparameters(self) -> GPHyperparameters:
        n = len(self.features)
        best_score = -math.inf
        best: GPHyperparameters | None = None
        for lg, lp, sv, nv in product(
            self._LENGTH_GEOM, self._LENGTH_PROMPT, self._SIGNAL, self._NOISE
        ):
            hyper = GPHyperparameters(lg, lp, sv, nv)
            try:
                chol, alpha = self._factor(hyper)
            except GeometrySearchError:
                continue
            logdet = 2.0 * sum(math.log(chol[i][i]) for i in range(n))
            score = -0.5 * sum(
                self.centered[i] * alpha[i] for i in range(n)
            ) - 0.5 * logdet - 0.5 * n * math.log(2.0 * math.pi)
            if score > best_score + 1e-12:
                best_score = score
                best = hyper
        if best is None:
            raise GeometrySearchError("could not select GP hyperparameters")
        return best

    def predict_raw(
        self, chunk_log2: float, solo_log2: float, prompt_log2: float
    ) -> tuple[float, float]:
        query = (chunk_log2, solo_log2, prompt_log2)
        hyper = self.hyperparameters
        k = [self._kernel(query, f, hyper) for f in self.features]
        mu = self.mean_target + sum(k[i] * self.alpha[i] for i in range(len(k)))
        v = _chol_solve(self.chol, k)
        variance = hyper.signal_variance - sum(k[i] * v[i] for i in range(len(k)))
        return mu, math.sqrt(max(variance, 1e-12))

    def predict(self, geometry: Geometry, prompt_tokens: int) -> tuple[float, float]:
        canonical = geometry.canonical
        return self.predict_raw(
            math.log2(canonical.prefill_chunk),
            math.log2(canonical.solo_chunk),
            math.log2(prompt_tokens),
        )


@dataclass(frozen=True)
class MemoryModel:
    intercept_bytes: float
    slope_bytes_per_solo_chunk_token: float
    points: int
    r_squared: float | None
    min_observed_x: int
    max_observed_x: int

    def predict_bytes(self, geometry: Geometry, prompt_tokens: int) -> float:
        canonical = geometry.canonical
        value = (
            self.intercept_bytes
            + self.slope_bytes_per_solo_chunk_token
            * canonical.solo_chunk
            * prompt_tokens
        )
        return max(0.0, value)

    def extrapolates(self, geometry: Geometry, prompt_tokens: int) -> bool:
        canonical = geometry.canonical
        x = canonical.solo_chunk * prompt_tokens
        return not (self.min_observed_x <= x <= self.max_observed_x)

    def max_solo_chunk(self, budget_bytes: float, prompt_tokens: Sequence[int]) -> int:
        if not prompt_tokens:
            raise GeometrySearchError("prompt tokens are required")
        worst_prompt = max(prompt_tokens)
        if self.slope_bytes_per_solo_chunk_token <= 0.0:
            return int(1 << 60) if self.intercept_bytes <= budget_bytes else 0
        limit = (budget_bytes - self.intercept_bytes) / (
            self.slope_bytes_per_solo_chunk_token * worst_prompt
        )
        if limit < 0:
            return 0
        return int(math.floor(limit))

    def to_dict(self) -> dict[str, Any]:
        return {
            "interceptBytes": self.intercept_bytes,
            "slopeBytesPerSoloChunkToken": self.slope_bytes_per_solo_chunk_token,
            "points": self.points,
            "rSquared": self.r_squared,
            "observedSoloChunkTimesTokensRange": {
                "min": self.min_observed_x,
                "max": self.max_observed_x,
            },
            "formula": "peakBytes ~ intercept + slope * soloChunk * promptTokens",
        }


def fit_memory_model(observations: Sequence[Observation]) -> MemoryModel | None:
    grouped: dict[int, list[int]] = {}
    for obs in observations:
        if obs.peak_memory_bytes is None:
            continue
        if obs.peak_memory_bytes <= 0:
            raise GeometrySearchError("memory observations require positive peakMemoryBytes")
        x = obs.geometry.canonical.solo_chunk * obs.prompt_tokens
        grouped.setdefault(x, []).append(obs.peak_memory_bytes)
    points = [(x, statistics.median(values)) for x, values in sorted(grouped.items())]
    if len(points) < 2:
        return None
    n = len(points)
    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        return None
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    slope = max(0.0, slope)
    if intercept < 0.0 and sxx > 0.0:
        intercept = 0.0
        slope = max(0.0, sum(x * y for x, y in zip(xs, ys)) / sxx)
    predictions = [intercept + slope * x for x in xs]
    ss_tot = sum((y - statistics.fmean(ys)) ** 2 for y in ys)
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, predictions))
    r_squared = None if ss_tot <= 1e-12 else 1.0 - ss_res / ss_tot
    return MemoryModel(
        intercept, slope, n, r_squared, min(int(x) for x in xs), max(int(x) for x in xs)
    )


@dataclass(frozen=True)
class PerPromptPrediction:
    prompt_tokens: int
    mean_ms: float
    mean_log_ms: float
    sigma_log: float
    per_token_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "promptTokens": self.prompt_tokens,
            "meanMs": self.mean_ms,
            "meanLogMs": self.mean_log_ms,
            "sigmaLog": self.sigma_log,
            "perTokenMs": self.per_token_ms,
        }


@dataclass(frozen=True)
class ObjectivePrediction:
    geometry: Geometry
    mean_ms: float
    mean_log_ms: float
    sigma_log: float
    per_prompt: tuple[PerPromptPrediction, ...]
    memory_bytes: float | None
    memory_eligible: bool | None
    memory_extrapolated: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "geometry": self.geometry.canonical.to_dict(),
            "predictedMeanMs": self.mean_ms,
            "predictedSigmaLog": self.sigma_log,
            "perPrompt": [p.to_dict() for p in self.per_prompt],
            "memoryEligible": self.memory_eligible,
            "memoryExtrapolated": self.memory_extrapolated,
        }
        if self.memory_bytes is not None:
            data["predictedPeakMemoryBytes"] = self.memory_bytes
        return data


def evaluate_prediction(
    gp: GPModel,
    geometry: Geometry,
    prompt_lengths: Sequence[int],
    weights: Sequence[float],
    memory_model: MemoryModel | None = None,
    memory_budget_bytes: float | None = None,
) -> ObjectivePrediction:
    per_prompt: list[PerPromptPrediction] = []
    log_ms_total = 0.0
    var_total = 0.0
    for prompt_tokens, weight in zip(prompt_lengths, weights):
        mu_per_token, sigma = gp.predict(geometry, prompt_tokens)
        log_ms = mu_per_token + math.log(prompt_tokens)
        per_prompt.append(
            PerPromptPrediction(
                prompt_tokens=prompt_tokens,
                mean_ms=math.exp(log_ms),
                mean_log_ms=log_ms,
                sigma_log=sigma,
                per_token_ms=math.exp(mu_per_token),
            ))
        log_ms_total += weight * log_ms
        var_total += (weight * sigma) ** 2
    memory_bytes = None
    memory_eligible = None
    memory_extrapolated = None
    if memory_model is not None:
        memory_bytes = max(
            memory_model.predict_bytes(geometry, prompt) for prompt in prompt_lengths
        )
        memory_extrapolated = any(
            memory_model.extrapolates(geometry, prompt) for prompt in prompt_lengths
        )
        if memory_budget_bytes is not None:
            memory_eligible = memory_bytes <= memory_budget_bytes
    return ObjectivePrediction(
        geometry=geometry.canonical,
        mean_ms=math.exp(log_ms_total),
        mean_log_ms=log_ms_total,
        sigma_log=math.sqrt(max(var_total, 1e-12)),
        per_prompt=tuple(per_prompt),
        memory_bytes=memory_bytes,
        memory_eligible=memory_eligible,
        memory_extrapolated=memory_extrapolated,
    )


def normalize_weights(count: int, raw: Sequence[float] | None) -> list[float]:
    if count <= 0:
        raise GeometrySearchError("prompt lengths must be non-empty")
    if raw is None:
        weights = [1.0] * count
    else:
        if len(raw) != count:
            raise GeometrySearchError("prompt weights must match prompt lengths")
        weights = []
        for value in raw:
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise GeometrySearchError("prompt weights must be finite numbers")
            weights.append(float(value))
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise GeometrySearchError("prompt weights must be non-negative with a positive sum")
    total = sum(weights)
    return [w / total for w in weights]


def memory_limited_domain(
    domain: SearchDomain,
    memory_model: MemoryModel | None,
    memory_budget_bytes: float | None,
    prompt_lengths: Sequence[int],
) -> tuple[list[Geometry], int]:
    """Enumerate the executable lattice with the memory budget applied."""
    lattice = domain.lattice()
    if memory_model is None or memory_budget_bytes is None:
        return lattice, 0
    limit = memory_model.max_solo_chunk(memory_budget_bytes, prompt_lengths)
    low, high, _ = domain.aligned_bounds()
    feasible = [
        g for g in lattice
        if g.solo_chunk <= limit and g.prefill_chunk <= high and g.prefill_chunk >= low
    ]
    return feasible, len(lattice) - len(feasible)


def _snap_to_lattice(
    chunk_log2: float,
    solo_log2: float,
    domain: SearchDomain,
) -> list[Geometry]:
    low, high, stripe_high = domain.aligned_bounds()
    g = domain.granularity
    chunk_float = 2.0 ** chunk_log2
    solo_float = 2.0 ** solo_log2
    chunks = {
        max(low, min(high, int(round(chunk_float / g)) * g)),
        max(low, min(high, int(math.floor(chunk_float / g)) * g)),
        max(low, min(high, int(math.ceil(chunk_float / g)) * g)),
    }
    out: set[Geometry] = set()
    for chunk in sorted(chunks):
        if chunk < low or chunk > high or chunk % g != 0:
            continue
        if not domain.allow_stripe or solo_float <= chunk + 1e-9:
            out.add(Geometry(chunk, None))
        if domain.allow_stripe:
            base = int(round(solo_float / g)) * g
            for stripe in (base - g, base, base + g):
                stripe = max(chunk + g, min(stripe_high, stripe))
                if stripe % g == 0 and chunk < stripe <= stripe_high:
                    out.add(Geometry(chunk, stripe))
            out.add(Geometry(chunk, None))
    return sorted(
        (g for g in out if domain.validate_geometry(g) == g),
        key=lambda g: (g.prefill_chunk, g.solo_stripe or 0),
    )


def continuous_search(
    gp: GPModel,
    domain: SearchDomain,
    prompt_lengths: Sequence[int],
    weights: Sequence[float],
    memory_model: MemoryModel | None,
    memory_budget_bytes: float | None,
) -> dict[str, Any]:
    """Optimize the surrogate in continuous log2 geometry space, then snap."""
    feasible_lattice, memory_excluded = memory_limited_domain(
        domain, memory_model, memory_budget_bytes, prompt_lengths
    )
    if not feasible_lattice:
        raise GeometrySearchError("memory budget excludes every geometry in the domain")
    low, high, stripe_high = domain.aligned_bounds()
    u_min = math.log2(low)
    u_max = math.log2(high)
    memory_vmax = math.inf
    if memory_model is not None and memory_budget_bytes is not None:
        limit = memory_model.max_solo_chunk(memory_budget_bytes, prompt_lengths)
        if limit < low:
            raise GeometrySearchError("memory budget excludes every geometry in the domain")
        memory_vmax = math.log2(limit)
    if domain.allow_stripe:
        v_max = min(math.log2(stripe_high), memory_vmax)
        u_max = min(u_max, v_max)
    else:
        u_max = min(u_max, memory_vmax)
        v_max = u_max

    def continuous_mean_log_ms(u: float, v: float) -> float:
        if not domain.allow_stripe:
            v = u
        total = 0.0
        for prompt_tokens, weight in zip(prompt_lengths, weights):
            mu, _ = gp.predict_raw(u, max(u, v), math.log2(prompt_tokens))
            total += weight * (mu + math.log(prompt_tokens))
        return total

    def project(u: float, v: float) -> tuple[float, float]:
        u = min(u_max, max(u_min, u))
        if not domain.allow_stripe:
            return u, u
        v = min(v_max, max(v, u))
        return u, v

    # Coarse continuous starts, deterministic.
    starts: list[tuple[float, float]] = []
    if domain.allow_stripe:
        grid_n = 17
        for i in range(grid_n):
            u = u_min + (u_max - u_min) * i / (grid_n - 1)
            for j in range(grid_n):
                v = u + (v_max - u) * j / (grid_n - 1) if v_max > u else u
                starts.append((u, v))
    else:
        grid_n = 65
        starts = [
            (u_min + (u_max - u_min) * i / (grid_n - 1),) * 2 for i in range(grid_n)
        ]
    starts.sort(key=lambda uv: continuous_mean_log_ms(*uv))
    unique_starts: list[tuple[float, float]] = []
    for start in starts:
        if all(
            abs(start[0] - kept[0]) + abs(start[1] - kept[1]) > 1e-6
            for kept in unique_starts
        ):
            unique_starts.append(start)
        if len(unique_starts) >= 4:
            break
    best_u, best_v = unique_starts[0]
    best_value = continuous_mean_log_ms(best_u, best_v)
    for start_u, start_v in unique_starts:
        u, v = start_u, start_v
        value = continuous_mean_log_ms(u, v)
        step = 0.5
        while step > 1e-4:
            improved = False
            directions = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]
            if not domain.allow_stripe:
                directions = [(1, 0), (-1, 0)]
            for du, dv in directions:
                cand_u, cand_v = project(u + step * du, v + step * dv)
                cand_value = continuous_mean_log_ms(cand_u, cand_v)
                if cand_value < value - 1e-12:
                    u, v, value = cand_u, cand_v, cand_value
                    improved = True
                    break
            if not improved:
                step *= 0.5
        if value < best_value - 1e-12:
            best_u, best_v, best_value = u, v, value

    snapped: list[Geometry] = []
    for candidate in _snap_to_lattice(best_u, best_v, domain):
        if any(candidate.canonical == feasible.canonical for feasible in feasible_lattice):
            snapped.append(candidate)
    if snapped:
        snap = min(
            snapped,
            key=lambda g: evaluate_prediction(
                gp, g, prompt_lengths, weights, memory_model, memory_budget_bytes
            ).mean_log_ms,
        )
    else:
        snap = min(
            feasible_lattice,
            key=lambda g: evaluate_prediction(
                gp, g, prompt_lengths, weights, memory_model, memory_budget_bytes
            ).mean_log_ms,
        )
    snap_prediction = evaluate_prediction(
        gp, snap, prompt_lengths, weights, memory_model, memory_budget_bytes
    )

    predicted_pairs: list[tuple[float, Geometry]] = []
    for geometry in feasible_lattice:
        prediction = evaluate_prediction(
            gp, geometry, prompt_lengths, weights, memory_model, memory_budget_bytes
        )
        predicted_pairs.append((prediction.mean_log_ms, geometry))
    predicted_pairs.sort(key=lambda item: (item[0], item[1].prefill_chunk, item[1].solo_stripe or 0))
    best_lattice_log, best_lattice_geometry = predicted_pairs[0]
    best_lattice_prediction = evaluate_prediction(
        gp, best_lattice_geometry, prompt_lengths, weights, memory_model, memory_budget_bytes
    )
    return {
        "continuousOptimum": {
            "chunkLog2": best_u,
            "soloChunkLog2": best_v,
            "chunk": 2.0 ** best_u,
            "soloChunk": 2.0 ** best_v,
            "continuousPredictedMeanMs": math.exp(best_value),
            "snappedGeometry": snap.to_dict(),
            "snappedPredictedMeanMs": snap_prediction.mean_ms,
            "snappedMatchesLatticeOptimum": snap.canonical == best_lattice_geometry.canonical,
        },
        "best": best_lattice_prediction,
        "rankedLattice": predicted_pairs,
        "memoryExcludedCandidates": memory_excluded,
        "feasibleCandidateCount": len(feasible_lattice),
    }


def support_distance_log2(geometry: Geometry, observations: Sequence[Observation]) -> float:
    """Nearest observed geometry distance in (log2 chunk, log2 solo) space."""
    canonical = geometry.canonical
    gx = (math.log2(canonical.prefill_chunk), math.log2(canonical.solo_chunk))
    best = math.inf
    seen: set[Geometry] = set()
    for obs in observations:
        og = obs.geometry.canonical
        if og in seen:
            continue
        seen.add(og)
        ox = (math.log2(og.prefill_chunk), math.log2(og.solo_chunk))
        distance = math.hypot(gx[0] - ox[0], gx[1] - ox[1])
        if distance < best:
            best = distance
    return best


def propose_geometries(
    gp: GPModel,
    ranked_lattice: Sequence[tuple[float, Geometry]],
    domain: SearchDomain,
    prompt_lengths: Sequence[int],
    weights: Sequence[float],
    observations: Sequence[Observation],
    memory_model: MemoryModel | None,
    memory_budget_bytes: float | None,
    count: int,
    min_separation_log2: float,
) -> list[dict[str, Any]]:
    """Rank next solo-campaign measurements by expected improvement.

    BenchCBv2 campaign mode runs a single request, so it measures the solo
    partition only: two geometries with the same ``plan_chunks`` solo cuts
    are the same experiment. Candidates whose solo partition is already
    observed are excluded, and each proposal has a distinct solo partition.
    A company chunk axis below the solo stripe is not measured by this arm.
    """
    if count <= 0:
        return []
    observed = {obs.geometry.canonical for obs in observations}
    observed_partitions = {
        partition_signature(geometry, prompt_lengths, solo=True) for geometry in observed
    }
    incumbent_log = ranked_lattice[0][0] if ranked_lattice else None
    if incumbent_log is None:
        raise GeometrySearchError("no feasible geometry to score proposals against")
    by_partition: dict[tuple[tuple[int, ...], ...], list[Geometry]] = {}
    for _, geometry in ranked_lattice:
        canonical = geometry.canonical
        if canonical in observed:
            continue
        signature = partition_signature(canonical, prompt_lengths, solo=True)
        if signature in observed_partitions:
            continue
        by_partition.setdefault(signature, []).append(canonical)
    representatives: dict[tuple[tuple[int, ...], ...], Geometry] = {}
    for signature, geometries in by_partition.items():
        unique = sorted(
            set(geometries),
            key=lambda g: (g.prefill_chunk, g.solo_stripe or 0),
        )
        stripe_off = [g for g in unique if not g.stripe_on]
        representatives[signature] = stripe_off[0] if stripe_off else unique[0]
    scored: list[tuple[float, float, Geometry, ObjectivePrediction]] = []
    for signature, geometry in representatives.items():
        prediction = evaluate_prediction(
            gp, geometry, prompt_lengths, weights, memory_model, memory_budget_bytes
        )
        sigma = max(prediction.sigma_log, 1e-12)
        z = (incumbent_log - prediction.mean_log_ms) / sigma
        ei = sigma * (z * _normal_cdf(z) + _normal_pdf(z))
        scored.append((ei, prediction.mean_ms, geometry, prediction))
    scored.sort(key=lambda row: (-row[0], row[1], row[2].prefill_chunk, row[2].solo_stripe or 0))
    chosen: list[tuple[Geometry, ObjectivePrediction, float]] = []
    chosen_partitions: set[tuple[tuple[int, ...], ...]] = set()
    for ei, mean_ms, geometry, prediction in scored:
        if len(chosen) >= count:
            break
        signature = partition_signature(geometry, prompt_lengths, solo=True)
        if signature in chosen_partitions:
            continue
        if any(
            math.hypot(
                math.log2(geometry.prefill_chunk) - math.log2(other.prefill_chunk),
                math.log2(geometry.solo_chunk) - math.log2(other.solo_chunk),
            ) < min_separation_log2
            for other, _, _ in chosen
        ):
            continue
        chosen.append((geometry, prediction, ei))
        chosen_partitions.add(signature)
    if len(chosen) < count:
        used = {g.canonical for g, _, _ in chosen}
        for ei, mean_ms, geometry, prediction in scored:
            if len(chosen) >= count:
                break
            if geometry.canonical in used:
                continue
            signature = partition_signature(geometry, prompt_lengths, solo=True)
            if signature in chosen_partitions:
                continue
            chosen.append((geometry, prediction, ei))
            chosen_partitions.add(signature)
            used.add(geometry.canonical)
    proposals = []
    for geometry, prediction, ei in chosen:
        partitions = partition_signature(geometry, prompt_lengths, solo=True)
        proposals.append({
            "geometry": geometry.canonical.to_dict(),
            "expectedImprovementLogMs": ei,
            "predictedMeanMs": prediction.mean_ms,
            "predictedSigmaLog": prediction.sigma_log,
            "supportDistanceLog2": support_distance_log2(geometry, observations),
            "soloPartitions": {
                str(prompt): list(cuts)
                for prompt, cuts in zip(prompt_lengths, partitions)
            },
            "companyChunkAxisMeasuredBySoloCampaign": False,
            "predictedPeakMemoryBytes": prediction.memory_bytes,
            "memoryEligible": prediction.memory_eligible,
            "memoryExtrapolated": prediction.memory_extrapolated,
        })
    return proposals


def build_bench_command(
    bench_cmd: str | Sequence[str],
    *,
    model: str,
    prompt_file: str,
    receipt_path: str,
    geometry: Geometry,
    model_revision: str,
    mlx_swift_revision: str,
    gpu_lock_owner: str,
    kv_gb: int | None = None,
) -> list[str]:
    prefix = shlex.split(bench_cmd) if isinstance(bench_cmd, str) else list(bench_cmd)
    if not prefix:
        raise GeometrySearchError("benchmark command is empty")
    canonical = geometry.canonical
    args = [
        "--model", model,
        "--profile", "prefill",
        "--prompt-file", prompt_file,
        "--steps", "1024",
        *canonical.flags(),
        "--mtp-depth", "0",
        "--receipt", receipt_path,
        "--model-revision", model_revision,
        "--mlx-swift-revision", mlx_swift_revision,
        "--gpu-lock-owner", gpu_lock_owner,
    ]
    if kv_gb is not None:
        args += ["--kv-gb", str(kv_gb)]
    return prefix + args


def example_commands(
    search_result: dict[str, Any],
    *,
    model: str = "/path/to/model",
    model_revision: str = "0000000000000000000000000000000000000000",
    mlx_swift_revision: str = BASE_COMMIT,
    gpu_lock_owner: str = "assigned-T3-HW-lane",
    kv_gb: int | None = None,
) -> dict[str, Any]:
    objectives = search_result["objective"]
    prompt_lengths = objectives["promptTokens"]
    best_geometry = Geometry.from_dict(search_result["best"]["geometry"]).canonical
    geometries = [search_result["best"]["geometry"]]
    for proposal in search_result.get("proposals", []):
        geometries.append(proposal["geometry"])
    commands = []
    seen: set[tuple[str, int]] = set()
    for geometry_dict in geometries:
        geometry = Geometry.from_dict(geometry_dict).canonical
        target_prompts = prompt_lengths if geometry == best_geometry else prompt_lengths[-1:]
        for prompt_tokens in target_prompts:
            key = (geometry.label(), prompt_tokens)
            if key in seen:
                continue
            seen.add(key)
            receipt = f"/path/to/receipts/receipt-{geometry.label().replace(',', '-')}-L{prompt_tokens}.json"
            prompt_file = f"/path/to/prompts/prompt-{prompt_tokens}.txt"
            command = build_bench_command(
                "BenchCBv2",
                model=model,
                prompt_file=prompt_file,
                receipt_path=receipt,
                geometry=geometry,
                model_revision=model_revision,
                mlx_swift_revision=mlx_swift_revision,
                gpu_lock_owner=gpu_lock_owner,
                kv_gb=kv_gb,
            )
            commands.append({
                "geometry": geometry.to_dict(),
                "promptTokens": prompt_tokens,
                "executable": command[0],
                "arguments": command[1:],
            })
    return {"schema": SCHEMA, "baseCommit": BASE_COMMIT, "commands": commands}


def search(
    observations: Sequence[Observation],
    *,
    domain: SearchDomain,
    prompt_lengths: Sequence[int] | None = None,
    prompt_weights: Sequence[float] | None = None,
    memory_budget_gib: float | None = None,
    top_k: int = 5,
    proposals_count: int = 3,
    min_separation_log2: float = 0.5,
) -> dict[str, Any]:
    aggregated = aggregate_observations(observations)
    if not aggregated:
        raise GeometrySearchError("no valid observations")
    available_prompts = sorted({o.prompt_tokens for o in aggregated})
    objectives = list(prompt_lengths) if prompt_lengths is not None else available_prompts
    if not objectives:
        raise GeometrySearchError("objective prompt lengths are empty")
    for objective in objectives:
        if type(objective) is not int or objective <= 0:
            raise GeometrySearchError("objective prompt lengths must be positive integers")
    if len(set(objectives)) != len(objectives):
        raise GeometrySearchError("objective prompt lengths must be unique")
    weights = normalize_weights(len(objectives), prompt_weights)
    if memory_budget_gib is not None:
        if (
            type(memory_budget_gib) not in (int, float)
            or not math.isfinite(float(memory_budget_gib))
            or memory_budget_gib < 0
        ):
            raise GeometrySearchError("memory budget must be a finite non-negative GiB value")
    budget_bytes = None if memory_budget_gib is None else memory_budget_gib * GIB
    gp = GPModel(aggregated)
    memory_model = fit_memory_model(aggregated)
    if budget_bytes is not None and memory_model is None:
        raise GeometrySearchError(
            "--memory-budget-gib requires at least two peak-memory observations with distinct solo-chunk*L")
    memory_excluded = 0
    feasible_lattice, memory_excluded = memory_limited_domain(
        domain, memory_model, budget_bytes, objectives
    )
    continuous = continuous_search(
        gp, domain, objectives, weights, memory_model, budget_bytes
    )
    best_prediction: ObjectivePrediction = continuous["best"]
    parent_prediction = evaluate_prediction(
        gp, Geometry(*PARENT_GEOMETRY), objectives, weights, memory_model, budget_bytes
    )
    baseline_rows = [
        o for o in aggregated
        if o.geometry.canonical == Geometry(*PARENT_GEOMETRY).canonical
        and o.prompt_tokens in objectives
    ]
    baseline_observed = None
    if len(baseline_rows) == len(objectives):
        by_prompt = {o.prompt_tokens: o.prefill_ms for o in baseline_rows}
        baseline_observed = math.exp(
            sum(w * math.log(by_prompt[L]) for L, w in zip(objectives, weights))
        )
    top_candidates = []
    for log_ms, geometry in continuous["rankedLattice"][: max(top_k, 0)]:
        prediction = evaluate_prediction(
            gp, geometry, objectives, weights, memory_model, budget_bytes
        )
        top_candidates.append({
            **prediction.to_dict(),
            "speedupVsParent": parent_prediction.mean_ms / prediction.mean_ms,
            "supportDistanceLog2": support_distance_log2(geometry, aggregated),
        })
    proposals = propose_geometries(
        gp, continuous["rankedLattice"], domain, objectives, weights, aggregated,
        memory_model, budget_bytes, proposals_count, min_separation_log2,
    )
    best_rows = [
        o for o in aggregated
        if o.geometry.canonical == best_prediction.geometry.canonical
        and o.prompt_tokens in objectives
    ]
    best_observed = None
    measured_speedup = None
    if len(best_rows) == len(objectives):
        by_prompt = {o.prompt_tokens: o.prefill_ms for o in best_rows}
        best_observed = math.exp(
            sum(w * math.log(by_prompt[L]) for L, w in zip(objectives, weights))
        )
        if baseline_observed is not None:
            measured_speedup = baseline_observed / best_observed
    result = {
        "schema": SCHEMA,
        "baseCommit": BASE_COMMIT,
        "generatedBy": "scripts/prefill_geometry_search.py",
        "evidence": {
            "hardware": GPU_EVIDENCE,
            "swiftTests": SWIFT_EVIDENCE,
            "pythonTests": PYTHON_EVIDENCE,
            "observationKinds": sorted({o.kind for o in aggregated}),
            "note": "Surrogate predictions are estimates, never hardware measurements. "
                    "Historical ledger rows are a prior on a different artifact/chip.",
        },
        "searchDomain": domain.to_dict(),
        "objective": {
            "promptTokens": objectives,
            "weights": weights,
            "metric": "weighted geometric mean of predicted prefill ms",
        },
        "memoryBudgetGiB": memory_budget_gib,
        "memoryModel": None if memory_model is None else memory_model.to_dict(),
        "surrogate": {
            "kernel": "ard-rbf",
            "target": "log(prefillMs/promptTokens)",
            "hyperparameters": gp.hyperparameters.to_dict(),
            "observations": len(aggregated),
        },
        "observations": {
            "count": len(observations),
            "aggregatedCount": len(aggregated),
            "promptTokens": available_prompts,
            "geometries": [
                g.label()
                for g in sorted(
                    {o.geometry.canonical for o in aggregated},
                    key=lambda g: (g.prefill_chunk, g.solo_stripe or 0),
                )
            ],
            "sources": sorted({o.source for o in aggregated if o.source}),
            "rows": [o.to_dict() for o in aggregated],
        },
        "baseline": {
            "geometry": Geometry(*PARENT_GEOMETRY).to_dict(),
            "observedMeanMs": baseline_observed,
            "predictedMeanMs": parent_prediction.mean_ms,
        },
        "continuousSearch": {
            "continuousOptimum": continuous["continuousOptimum"],
            "memoryExcludedCandidates": memory_excluded,
            "feasibleCandidateCount": continuous["feasibleCandidateCount"],
            "latticeSize": len(domain.lattice()),
        },
        "best": {
            **best_prediction.to_dict(),
            "speedupVsParent": parent_prediction.mean_ms / best_prediction.mean_ms,
            "supportDistanceLog2": support_distance_log2(best_prediction.geometry, aggregated),
            "observedMeanMs": best_observed,
            "measuredSpeedupVsParent": measured_speedup,
        },
        "topCandidates": top_candidates,
        "proposals": proposals,
        "gates": {
            "defaultOff": True,
            "runtimeChanges": False,
            "numericProofRequired": True,
            "tokenParity": [
                "parent vs candidate greedy and seeded sampled token equality where the partition is token-invariant",
                "teacher-forced NLL/perplexity on >=32,768 real tokens at >=4 positions",
                "max/p99 logit error and first greedy divergence vs parent",
            ],
            "quality": [
                "verify any changed partition grid/recurrent state against the legacy path before ON",
                "geometry overrides drop reviewed provider serving profiles",
            ],
            "rollback": "Delete the offline harness/docs/changelog/fork.yaml entries; parent chunk=512 stripe=off remains byte-for-byte unchanged.",
            "hardwareStatus": GPU_EVIDENCE,
        },
        "caveats": [
            "Offline surrogate, not a throughput measurement; hardware/GPU run is UNRUN until a T3-HW lane executes the emitted commands.",
            "A stripe at or below prefillChunkSize is ignored by the parent scheduler and canonicalises to stripe=off.",
            "BenchCBv2 campaign mode runs one request: proposals are deduplicated by the actual solo plan_chunks partition and only measure the solo chunk axis; a company chunk axis below the solo stripe needs a separate concurrent/mixed-step arm.",
            "Prompt partition changes can alter numerics on recurrent/fixed-grid models; no default, switch or serving profile is changed here.",
        ],
    }
    return result


def format_observations_table(rows: Sequence[Observation]) -> str:
    lines = [
        "| geometry | prompt tokens | prefill ms | peak GiB | source |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        peak = "-" if row.peak_memory_bytes is None else f"{row.peak_memory_bytes / GIB:.2f}"
        lines.append(
            f"| {row.geometry.label()} | {row.prompt_tokens} | {row.prefill_ms:.1f} | {peak} | {row.source} |"
        )
    return "\n".join(lines)


def search_markdown(result: dict[str, Any]) -> str:
    best = result["best"]
    base = result["baseline"]
    cont = result["continuousSearch"]["continuousOptimum"]
    lines = [
        "# Prefill chunk/stripe geometry continuous search",
        "",
        f"Base: `{result['baseCommit']}`. Offline surrogate evidence; hardware/GPU: **{result['evidence']['hardware']}**.",
        "",
        "## Objective",
        "",
        f"- prompt tokens: {result['objective']['promptTokens']}; weights: {result['objective']['weights']}",
        f"- geometry domain: `{result['searchDomain']}`; memory budget GiB: {result['memoryBudgetGiB']}",
        f"- continuous optimum (log2): chunk={cont['chunkLog2']:.4f}, soloChunk={cont['soloChunkLog2']:.4f} "
        f"({cont['chunk']:.1f}, {cont['soloChunk']:.1f} tokens), snapped `{cont['snappedGeometry']['label']}`",
        f"- snapped matches lattice optimum: {cont['snappedMatchesLatticeOptimum']}",
        "",
        "## Best candidate",
        "",
        f"- geometry: `{best['geometry']['label']}`",
        f"- predicted geometric-mean prefill: {best['predictedMeanMs']:.1f} ms "
        f"(speedup vs parent prediction: {best['speedupVsParent']:.3f}x)",
        f"- parent observed mean ms: {base['observedMeanMs'] if base['observedMeanMs'] is not None else '-'}",
        f"- support distance to observed geometry (log2): {best['supportDistanceLog2']:.3f}",
        "",
        "| prompt tokens | predicted ms | sigma log |",
        "|---:|---:|---:|",
    ]
    for row in best["perPrompt"]:
        lines.append(f"| {row['promptTokens']} | {row['meanMs']:.1f} | {row['sigmaLog']:.3f} |")
    lines += [
        "",
        "## Top candidates",
        "",
        "| geometry | predicted ms | predicted sigma log | speedup vs parent | support distance log2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in result["topCandidates"]:
        lines.append(
            f"| {row['geometry']['label']} | {row['predictedMeanMs']:.1f} | "
            f"{row['predictedSigmaLog']:.3f} | {row['speedupVsParent']:.3f}x | {row['supportDistanceLog2']:.3f} |"
        )
    if result["proposals"]:
        lines += [
            "",
            "## Next measurement proposals (expected improvement)",
            "",
            "| geometry | EI (log ms) | predicted ms | predicted sigma log | support distance log2 |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in result["proposals"]:
            lines.append(
                f"| {row['geometry']['label']} | {row['expectedImprovementLogMs']:.4f} | "
                f"{row['predictedMeanMs']:.1f} | {row['predictedSigmaLog']:.3f} | "
                f"{row['supportDistanceLog2']:.3f} |"
            )
    lines += [
        "",
        "## Observations",
        "",
        format_observations_table([
            Observation(
                Geometry(o["geometry"]["prefillChunk"], o["geometry"]["soloStripe"]),
                o["promptTokens"],
                o["prefillMs"],
                o.get("peakMemoryBytes"),
                o.get("source", ""),
                o.get("kind", ""),
            ) for o in result["observations"]["rows"]
        ]),
        "",
        "## Gates and rollback",
        "",
        f"- default off, runtime changes: {result['gates']['runtimeChanges']}",
        f"- rollback: {result['gates']['rollback']}",
    ]
    for caveat in result["caveats"]:
        lines.append(f"- caveat: {caveat}")
    return "\n".join(lines)


@dataclass(frozen=True)
class PromptSpec:
    expected_tokens: int
    path: str


def parse_prompt_specs(raw_values: Sequence[str]) -> list[PromptSpec]:
    if not raw_values:
        raise GeometrySearchError("at least one --prompt L=path is required")
    specs: list[PromptSpec] = []
    seen: set[int] = set()
    for raw in raw_values:
        if "=" not in raw:
            raise GeometrySearchError(f"prompt must be L=path: {raw}")
        label_raw, path = raw.split("=", 1)
        try:
            label = int(label_raw)
        except ValueError as exc:
            raise GeometrySearchError(f"prompt label must be an integer: {raw}") from exc
        if label <= 0 or not path:
            raise GeometrySearchError(f"invalid prompt spec: {raw}")
        if label in seen:
            raise GeometrySearchError(f"duplicate prompt label: {label}")
        seen.add(label)
        specs.append(PromptSpec(label, path))
    return specs


def campaign(
    *,
    bench_cmd: str,
    model: str,
    prompts: Sequence[PromptSpec],
    receipt_dir: str,
    model_revision: str,
    gpu_lock_owner: str,
    domain: SearchDomain,
    seed_geometry: Geometry,
    max_geometry_evals: int,
    memory_budget_gib: float | None,
    min_improvement_ratio: float,
    patience: int,
    mlx_swift_revision: str = BASE_COMMIT,
    kv_gb: int | None = None,
    timeout: float = 3600.0,
) -> dict[str, Any]:
    if max_geometry_evals < 1:
        raise GeometrySearchError("max_geometry_evals must be >= 1")
    if not prompts:
        raise GeometrySearchError("campaign needs prompts")
    seed = domain.validate_geometry(seed_geometry)
    receipt_root = Path(receipt_dir)
    receipt_root.mkdir(parents=True, exist_ok=True)
    observations: list[Observation] = []
    actual_prompts: dict[int, int] = {}
    history: list[dict[str, Any]] = []
    evaluated: dict[Geometry, dict[str, Any]] = {}

    def run_geometry(geometry: Geometry, predicted_ms: float | None) -> dict[str, Any]:
        rows: list[Observation] = []
        for spec in prompts:
            label = spec.expected_tokens
            receipt_path = receipt_root / (
                f"receipt-L{label}-{geometry.label().replace(',', '-')}.json")
            command = build_bench_command(
                bench_cmd,
                model=model,
                prompt_file=spec.path,
                receipt_path=str(receipt_path),
                geometry=geometry,
                model_revision=model_revision,
                mlx_swift_revision=mlx_swift_revision,
                gpu_lock_owner=gpu_lock_owner,
                kv_gb=kv_gb,
            )
            try:
                completed = subprocess.run(
                    command, capture_output=True, text=True, timeout=timeout, check=False
                )
            except OSError as exc:
                raise GeometrySearchError(f"could not run benchmark: {exc}") from exc
            except subprocess.TimeoutExpired as exc:
                raise GeometrySearchError(f"benchmark timed out: {command}") from exc
            if completed.returncode != 0:
                raise GeometrySearchError(
                    f"benchmark failed rc={completed.returncode}: {command}\n{completed.stderr[-500:]}")
            if not receipt_path.is_file():
                raise GeometrySearchError(f"benchmark did not write receipt {receipt_path}")
            try:
                data = strict_json_loads(
                    receipt_path.read_text(), source=str(receipt_path))
            except (OSError, GeometrySearchError, OverflowError) as exc:
                raise GeometrySearchError(f"invalid receipt {receipt_path}: {exc}") from exc
            obs = observation_from_receipt(data, source=str(receipt_path))
            if obs.geometry.canonical != geometry.canonical:
                raise GeometrySearchError(
                    f"receipt geometry {obs.geometry.label()} != requested {geometry.label()}")
            if label in actual_prompts and actual_prompts[label] != obs.prompt_tokens:
                raise GeometrySearchError(
                    f"prompt {label} token count changed: {actual_prompts[label]} -> {obs.prompt_tokens}")
            actual_prompts.setdefault(label, obs.prompt_tokens)
            rows.append(obs)
            observations.append(obs)
        measured_ms = math.exp(
            statistics.fmean(math.log(obs.prefill_ms) for obs in rows))
        entry = {
            "geometry": geometry.canonical.to_dict(),
            "predictedMeanMs": predicted_ms,
            "measuredMeanMs": measured_ms,
            "perPrompt": [
                {"promptLabel": spec.expected_tokens, **obs.to_dict()}
                for spec, obs in zip(prompts, rows)
            ],
        }
        evaluated[geometry.canonical] = entry
        history.append(entry)
        return entry

    run_geometry(seed, None)
    objective_prompts: list[int] = []
    stop_reason = "max-geometry-evals"
    stagnant = 0
    while len(evaluated) < max_geometry_evals:
        if not objective_prompts:
            objective_prompts = [actual_prompts[spec.expected_tokens] for spec in prompts]
        aggregated = aggregate_observations(observations)
        gp = GPModel(aggregated)
        memory_model = fit_memory_model(aggregated)
        budget_bytes = None if memory_budget_gib is None else memory_budget_gib * GIB
        if budget_bytes is not None and memory_model is None:
            raise GeometrySearchError("memory budget requires peak-memory receipts")
        weights = normalize_weights(len(objective_prompts), None)
        feasible, _ = memory_limited_domain(domain, memory_model, budget_bytes, objective_prompts)
        if not feasible:
            stop_reason = "no-feasible-geometry"
            break
        continuous = continuous_search(
            gp, domain, objective_prompts, weights, memory_model, budget_bytes
        )
        best_prediction: ObjectivePrediction = continuous["best"]
        best_geometry = best_prediction.geometry.canonical
        observed_entries = [entry for entry in evaluated.values()]
        best_measured = min(observed_entries, key=lambda e: e["measuredMeanMs"])
        predicted_gain = (best_measured["measuredMeanMs"] - best_prediction.mean_ms) / best_measured["measuredMeanMs"]
        next_geometry: Geometry | None = None
        next_predicted_ms: float | None = None
        if best_geometry not in evaluated and predicted_gain > min_improvement_ratio:
            next_geometry = best_geometry
            next_predicted_ms = best_prediction.mean_ms
            stagnant = 0
        else:
            proposals = propose_geometries(
                gp, continuous["rankedLattice"], domain, objective_prompts, weights,
                aggregated, memory_model, budget_bytes, count=1, min_separation_log2=0.0,
            )
            if not proposals:
                stop_reason = "no-unmeasured-proposals"
                break
            relative_ei = math.expm1(proposals[0]["expectedImprovementLogMs"])
            if relative_ei <= min_improvement_ratio:
                stagnant += 1
                if stagnant >= patience:
                    stop_reason = "converged"
                    break
            else:
                stagnant = 0
            candidate = Geometry.from_dict(proposals[0]["geometry"]).canonical
            if candidate in evaluated:
                stop_reason = "no-unmeasured-proposals"
                break
            candidate_prediction = evaluate_prediction(
                gp, candidate, objective_prompts, weights, memory_model, budget_bytes
            )
            next_geometry = candidate
            next_predicted_ms = candidate_prediction.mean_ms
        if next_geometry is None:
            break
        run_geometry(next_geometry, next_predicted_ms)
    objective_prompts = objective_prompts or [
        actual_prompts[spec.expected_tokens] for spec in prompts
    ]
    aggregated = aggregate_observations(observations)
    best_measured = min(evaluated.values(), key=lambda e: e["measuredMeanMs"])
    seed_entry = evaluated[seed]
    return {
        "schema": SCHEMA,
        "baseCommit": BASE_COMMIT,
        "mode": "campaign",
        "evidence": {
            "hardware": "executed-by-campaign-runner",
            "note": "Receipts written by the supplied benchmark command; tests use a synthetic runner.",
        },
        "prompts": [
            {
                "label": spec.expected_tokens,
                "path": spec.path,
                "observedTokens": actual_prompts[spec.expected_tokens],
            } for spec in prompts
        ],
        "searchDomain": domain.to_dict(),
        "seedGeometry": seed.to_dict(),
        "stopReason": stop_reason,
        "geometryEvaluations": len(evaluated),
        "history": history,
        "bestMeasured": {
            **best_measured,
            "speedupVsSeed": seed_entry["measuredMeanMs"] / best_measured["measuredMeanMs"],
        },
        "observations": [o.to_dict() for o in aggregated],
    }


def campaign_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Prefill geometry campaign",
        "",
        f"Base: `{result['baseCommit']}`. Stop reason: `{result['stopReason']}`; "
        f"evaluations: {result['geometryEvaluations']}.",
        "",
        "| geometry | predicted ms | measured ms | speedup vs seed |",
        "|---|---:|---:|---:|",
    ]
    for entry in result["history"]:
        predicted = "-" if entry["predictedMeanMs"] is None else f"{entry['predictedMeanMs']:.1f}"
        speedup = result["bestMeasured"]["speedupVsSeed"] if entry is result["bestMeasured"] else ""
        lines.append(
            f"| {entry['geometry']['label']} | {predicted} | {entry['measuredMeanMs']:.1f} | "
            f"{speedup if speedup == '' else f'{speedup:.3f}x'} |"
        )
    return "\n".join(lines)


def self_test() -> None:
    assert plan_chunks(40, Geometry(16, 48)) == [40]
    assert plan_chunks(8192, Geometry(512, 2048)) == [2048, 2048, 2048, 2048]
    assert plan_chunks(600, Geometry(512, None), solo=False) == [512, 88]
    assert plan_chunks(600, Geometry(512, None), alignment=256) == [256, 256, 88]
    assert plan_chunks(4096, Geometry(512, 2048), stripe_fits_capacity=False) == [512] * 8
    assert Geometry(512, 512).canonical == Geometry(512, None)
    obs = historical_observations()
    assert len(obs) == sum(len(v) for v in HISTORICAL_PREFILL_MS.values())
    result = search(
        obs,
        domain=SearchDomain(granularity=512, chunk_min=512, chunk_max=16384, stripe_max=16384),
        prompt_lengths=[8192, 32768],
        memory_budget_gib=32.0,
        top_k=3,
        proposals_count=2,
    )
    assert result["best"]["geometry"]["prefillChunk"] > 0
    assert result["continuousSearch"]["continuousOptimum"]["snappedMatchesLatticeOptimum"]
    print("self-test ok")


def cmd_calibrate(args: argparse.Namespace) -> int:
    observations, errors = load_receipts(args.receipts)
    if not observations:
        raise GeometrySearchError(
            "no valid campaign receipts found" + (f": {errors[:3]}" if errors else ""))
    aggregated = aggregate_observations(observations)
    result = {
        "schema": SCHEMA,
        "baseCommit": BASE_COMMIT,
        "observations": [o.to_dict() for o in aggregated],
        "errors": errors,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    markdown = "# BenchCBv2 prefill geometry receipts\n\n" + format_observations_table(aggregated)
    if errors:
        markdown += "\n\nSkipped files:\n" + "\n".join(f"- {e}" for e in errors)
    if args.md_out:
        Path(args.md_out).write_text(markdown + "\n")
    print(markdown)
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    observations: list[Observation] = []
    errors: list[str] = []
    if args.historical_qwen36_a3b:
        observations.extend(historical_observations())
    if args.receipts:
        loaded, load_errors = load_receipts(args.receipts)
        observations.extend(loaded)
        errors.extend(load_errors)
    if not observations:
        raise GeometrySearchError(
            "no observations: pass --receipts and/or --historical-qwen36-a3b")
    try:
        prompt_lengths = (
            None if args.prompt_lengths is None
            else [int(x.strip()) for x in args.prompt_lengths.split(",") if x.strip()]
        )
        prompt_weights = (
            None if args.prompt_weights is None
            else [float(x.strip()) for x in args.prompt_weights.split(",") if x.strip()]
        )
    except ValueError as exc:
        raise GeometrySearchError(
            f"invalid --prompt-lengths/--prompt-weights: {exc}") from exc
    if args.prompt_lengths is not None and prompt_lengths == []:
        raise GeometrySearchError("objective prompt lengths are empty")
    if args.prompt_weights is not None and prompt_weights == []:
        raise GeometrySearchError("prompt weights are empty")
    domain = SearchDomain(
        granularity=args.granularity,
        chunk_min=args.chunk_min,
        chunk_max=args.chunk_max,
        stripe_max=args.stripe_max,
        allow_stripe=not args.no_stripe,
    )
    result = search(
        observations,
        domain=domain,
        prompt_lengths=prompt_lengths,
        prompt_weights=prompt_weights,
        memory_budget_gib=args.memory_budget_gib,
        top_k=args.top_k,
        proposals_count=args.proposals,
        min_separation_log2=args.min_separation_log2,
    )
    if errors:
        result["skippedReceipts"] = errors
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.fixture_out:
        fixture = example_commands(result, kv_gb=args.kv_gb)
        Path(args.fixture_out).write_text(json.dumps(fixture, indent=2, sort_keys=True) + "\n")
    markdown = search_markdown(result)
    if args.md_out:
        Path(args.md_out).write_text(markdown + "\n")
    print(markdown)
    return 0


def cmd_campaign(args: argparse.Namespace) -> int:
    prompts = parse_prompt_specs(args.prompt)
    domain = SearchDomain(
        granularity=args.granularity,
        chunk_min=args.chunk_min,
        chunk_max=args.chunk_max,
        stripe_max=args.stripe_max,
        allow_stripe=not args.no_stripe,
    )
    seed = Geometry(args.seed_chunk, args.seed_stripe)
    result = campaign(
        bench_cmd=args.bench_cmd,
        model=args.model,
        prompts=prompts,
        receipt_dir=args.receipt_dir,
        model_revision=args.model_revision,
        gpu_lock_owner=args.gpu_lock_owner,
        domain=domain,
        seed_geometry=seed,
        max_geometry_evals=args.max_geometry_evals,
        memory_budget_gib=args.memory_budget_gib,
        min_improvement_ratio=args.min_improvement_ratio,
        patience=args.patience,
        mlx_swift_revision=args.mlx_swift_revision,
        kv_gb=args.kv_gb,
        timeout=args.timeout,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    markdown = campaign_markdown(result)
    if args.md_out:
        Path(args.md_out).write_text(markdown + "\n")
    print(markdown)
    return 0


def _add_domain_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--granularity", type=int, default=128)
    parser.add_argument("--chunk-min", type=int, default=128)
    parser.add_argument("--chunk-max", type=int, default=32768)
    parser.add_argument("--stripe-max", type=int, default=32768)
    parser.add_argument("--no-stripe", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")

    calibrate = sub.add_parser("calibrate", help="aggregate BenchCBv2 campaign receipts")
    calibrate.add_argument("--receipts", nargs="+", required=True)
    calibrate.add_argument("--json-out")
    calibrate.add_argument("--md-out")
    calibrate.set_defaults(func=cmd_calibrate)

    search_parser = sub.add_parser("search", help="continuous surrogate search + proposals")
    search_parser.add_argument("--receipts", nargs="*", default=[])
    search_parser.add_argument("--historical-qwen36-a3b", action="store_true")
    search_parser.add_argument("--prompt-lengths")
    search_parser.add_argument("--prompt-weights")
    search_parser.add_argument("--memory-budget-gib", type=float)
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument("--proposals", type=int, default=3)
    search_parser.add_argument("--min-separation-log2", type=float, default=0.5)
    search_parser.add_argument("--json-out")
    search_parser.add_argument("--md-out")
    search_parser.add_argument("--fixture-out")
    search_parser.add_argument("--kv-gb", type=int)
    _add_domain_options(search_parser)
    search_parser.set_defaults(func=cmd_search)

    campaign_parser = sub.add_parser("campaign", help="closed-loop benchmark search")
    campaign_parser.add_argument("--bench-cmd", required=True)
    campaign_parser.add_argument("--model", required=True)
    campaign_parser.add_argument("--prompt", action="append", required=True, help="L=path")
    campaign_parser.add_argument("--receipt-dir", required=True)
    campaign_parser.add_argument("--model-revision", required=True)
    campaign_parser.add_argument("--gpu-lock-owner", required=True)
    campaign_parser.add_argument("--mlx-swift-revision", default=BASE_COMMIT)
    campaign_parser.add_argument("--seed-chunk", type=int, default=512)
    campaign_parser.add_argument("--seed-stripe", type=int)
    campaign_parser.add_argument("--max-geometry-evals", type=int, default=5)
    campaign_parser.add_argument("--memory-budget-gib", type=float)
    campaign_parser.add_argument("--min-improvement-ratio", type=float, default=0.005)
    campaign_parser.add_argument("--patience", type=int, default=2)
    campaign_parser.add_argument("--kv-gb", type=int)
    campaign_parser.add_argument("--timeout", type=float, default=3600.0)
    campaign_parser.add_argument("--json-out")
    campaign_parser.add_argument("--md-out")
    _add_domain_options(campaign_parser)
    campaign_parser.set_defaults(func=cmd_campaign)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "self-test":
            self_test()
            return 0
        return args.func(args)
    except GeometrySearchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
