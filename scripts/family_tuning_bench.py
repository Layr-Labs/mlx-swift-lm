#!/usr/bin/env python3
"""ABBA TTFT/decode benchmark for the model-level family tuning switch.

This harness starts its own local mlx-server for each profile (fresh process,
because the switches are read once at first use), waits for /health, runs fixed
streaming chat-completion requests and writes one JSON object per request to
--out.

Scope: mlx-server uses the single-request MLXModelContainerEngine. It reaches
model-level switches such as DeepSeek V4's
DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE, but it does not reach CBv2 adapters,
MTP round drivers or the native model adapters used by Inkling 2, GLM5 Next,
Muse Glimmer and MiMo V2.6. Those command-buffer/draft-cap switches need a CBv2
engine benchmark runner and are rejected here rather than measured through the
wrong engine.

The parent profile unsets every family tuning variable in the table. The tuned
profile sets the selected family's candidate variables (override with repeated
--tuned KEY=VALUE). Default order is ABBA: parent, tuned, tuned, parent,
repeated --runs times. The response text SHA-256 is recorded for every request
and the summary reports whether parent and tuned text matched. This harness
never talks to a running provider: it only stops the server process it started
itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request


FAMILY_PROFILES = {
    "inkling2": {
        "DARKBLOOM_INKLING2_DECODE_CB_OPS": "1000",
        "DARKBLOOM_INKLING2_MTP_CB_OPS": "1000",
        "DARKBLOOM_INKLING2_MTP_MAX_DRAFT": "5",
    },
    "glm5next": {
        "DARKBLOOM_GLM5NEXT_DECODE_CB_OPS": "400",
        "DARKBLOOM_GLM5NEXT_MTP_CB_OPS": "400",
    },
    "muse": {
        "DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS": "400",
        "DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS": "400",
    },
    "mimo": {
        "DARKBLOOM_MIMO_V26_DECODE_CB_OPS": "400",
        "DARKBLOOM_MIMO_V26_MTP_CB_OPS": "400",
    },
    "deepseek": {
        "DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE": "1",
    },
}

# Families whose switch is exercised by mlx-server's model-level forward.
MODEL_LEVEL_FAMILIES = {"deepseek"}

TUNING_KEYS = sorted(
    {
        "DARKBLOOM_INKLING2_DECODE_CB_OPS",
        "DARKBLOOM_INKLING2_MTP_CB_OPS",
        "DARKBLOOM_INKLING2_MTP_MAX_DRAFT",
        "DARKBLOOM_GLM5NEXT_DECODE_CB_OPS",
        "DARKBLOOM_GLM5NEXT_MTP_CB_OPS",
        "DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS",
        "DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS",
        "DARKBLOOM_MIMO_V26_DECODE_CB_OPS",
        "DARKBLOOM_MIMO_V26_MTP_CB_OPS",
        "DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE",
    }
    | {key for profile in FAMILY_PROFILES.values() for key in profile}
)

PROMPT_PARAGRAPH = (
    "Explain how a continuous batching inference engine schedules decode and "
    "prefill work on Apple silicon, covering command buffers, KV cache paging, "
    "prefix reuse, speculative decoding and the measurements that show whether "
    "a tuning change helps. Give concrete numbers and state any assumptions. "
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=sorted(FAMILY_PROFILES), required=True)
    p.add_argument("--server-bin", default=".build/release/mlx-server")
    p.add_argument("--model", required=True, help="Local model directory passed to mlx-server")
    p.add_argument("--model-name", default="default", help="model field in the request")
    p.add_argument("--port", type=int, default=18766)
    p.add_argument("--runs", type=int, default=2, help="ABBA repetitions")
    p.add_argument("--requests", type=int, default=2, help="timed requests per server process")
    p.add_argument("--warmup", type=int, default=1, help="warmup requests per server process")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--prompt-repetitions", type=int, default=32)
    p.add_argument("--request-timeout", type=float, default=600.0)
    p.add_argument("--startup-timeout", type=float, default=300.0)
    p.add_argument("--server-arg", action="append", default=[], help="extra mlx-server argument")
    p.add_argument("--tuned", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--out", default="family-tuning-bench.jsonl")
    return p


def wait_healthy(port: int, proc: subprocess.Popen, timeout: float) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited before becoming healthy: rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if 200 <= response.status < 300:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server did not answer {url} within {timeout:.0f}s")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def start_server(args, env: dict[str, str]) -> subprocess.Popen:
    log = tempfile.NamedTemporaryFile(
        prefix="family-tuning-bench-", suffix=".log", delete=False, mode="w"
    )
    command = [
        args.server_bin,
        "--model",
        args.model,
        "--port",
        str(args.port),
        *args.server_arg,
    ]
    proc = subprocess.Popen(
        command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    log.close()
    try:
        wait_healthy(args.port, proc, args.startup_timeout)
    except Exception:
        stop_server(proc)
        with open(log.name, "r", encoding="utf-8", errors="replace") as handle:
            sys.stderr.write(handle.read()[-4000:])
        os.unlink(log.name)
        raise
    os.unlink(log.name)
    return proc


def stream_request(
    args, prompt: str, profile: str, run_index: int, request_index: int
) -> dict:
    body = json.dumps(
        {
            "model": args.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_content = None
    chunks = 0
    content_chars = 0
    completion_tokens = None
    prompt_tokens = None
    finish_reason = None
    hasher = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=args.request_timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            usage = event.get("usage")
            if isinstance(usage, dict):
                completion_tokens = usage.get("completion_tokens", completion_tokens)
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
            for choice in event.get("choices", []):
                finish_reason = choice.get("finish_reason", finish_reason)
                delta = choice.get("delta") or {}
                piece = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or ""
                )
                if piece:
                    if first_content is None:
                        first_content = time.perf_counter()
                    chunks += 1
                    content_chars += len(piece)
                    hasher.update(piece.encode("utf-8"))
    ended = time.perf_counter()
    tokens = completion_tokens if completion_tokens else chunks
    ttft_ms = ((first_content if first_content is not None else ended) - started) * 1000.0
    total_ms = (ended - started) * 1000.0
    decode_ms = ((ended - first_content) * 1000.0) if first_content is not None else 0.0
    decode_tps = ((tokens - 1) / (decode_ms / 1000.0)) if tokens > 1 and decode_ms > 0 else 0.0
    e2e_tps = (tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0
    return {
        "family": args.family,
        "profile": profile,
        "run": run_index,
        "request": request_index,
        "ttft_ms": round(ttft_ms, 3),
        "total_ms": round(total_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "output_tokens": tokens,
        "usage_completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "stream_chunks": chunks,
        "content_chars": content_chars,
        "content_sha256": hasher.hexdigest(),
        "decode_tps": round(decode_tps, 3),
        "e2e_tps": round(e2e_tps, 3),
        "finish_reason": finish_reason,
        "timestamp": time.time(),
    }


def main() -> int:
    args = parser().parse_args()
    if args.family not in MODEL_LEVEL_FAMILIES:
        print(
            f"{args.family}: mlx-server serves one request through "
            "MLXModelContainerEngine and never reaches the CBv2 adapters, MTP "
            "round drivers or native model adapters for Inkling 2, GLM5 Next, "
            "Muse Glimmer or MiMo V2.6. Their command-buffer/draft-cap switches "
            "need a CBv2 engine benchmark runner; this harness supports only "
            "model-level switches (DeepSeek V4). Row is UNRUN.",
            file=sys.stderr,
        )
        return 2

    tuned = dict(FAMILY_PROFILES[args.family])
    for item in args.tuned:
        key, sep, value = item.partition("=")
        if not sep or not key:
            print(f"invalid --tuned item: {item!r}", file=sys.stderr)
            return 2
        tuned[key] = value
    for key, value in tuned.items():
        if key not in TUNING_KEYS:
            TUNING_KEYS.append(key)
        if key.endswith("_CB_OPS"):
            try:
                operations = int(value)
            except ValueError:
                operations = 0
            if operations > 4096:
                print(
                    f"warning: {key}={value} is a large command-buffer operation "
                    "limit; measure peak GPU memory before using it",
                    file=sys.stderr,
                )

    # Fail before starting a server if the selected port is already in use.
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", args.port))
    except OSError as error:
        print(f"port {args.port} is unavailable: {error}", file=sys.stderr)
        return 2
    finally:
        probe.close()

    base_env = {k: v for k, v in os.environ.items() if k not in TUNING_KEYS}
    profiles = [
        ("parent", base_env),
        ("tuned", {**base_env, **tuned}),
        ("tuned", {**base_env, **tuned}),
        ("parent", base_env),
    ]
    prompt = PROMPT_PARAGRAPH * args.prompt_repetitions
    records = []
    with open(args.out, "w", encoding="utf-8") as output:
        for run_index in range(args.runs):
            for order_index, (profile, env) in enumerate(profiles):
                proc = None
                print(
                    f"run {run_index} {order_index}: {profile} "
                    f"{tuned if profile == 'tuned' else 'parent defaults'}",
                    file=sys.stderr,
                )
                try:
                    proc = start_server(args, env)
                    for warm in range(args.warmup):
                        stream_request(args, prompt, profile, run_index, -1 - warm)
                    for request_index in range(args.requests):
                        record = stream_request(args, prompt, profile, run_index, request_index)
                        records.append(record)
                        output.write(json.dumps(record, sort_keys=True) + "\n")
                        output.flush()
                finally:
                    stop_server(proc)

    summary_hashes = {}
    for profile in ("parent", "tuned"):
        rows = [r for r in records if r["profile"] == profile]
        if not rows:
            continue
        ttft = statistics.median(r["ttft_ms"] for r in rows)
        decode = statistics.median(r["decode_tps"] for r in rows if r["decode_tps"] > 0)
        e2e = statistics.median(r["e2e_tps"] for r in rows)
        summary_hashes[profile] = sorted({r["content_sha256"] for r in rows})
        print(
            f"{profile}: n={len(rows)} median_ttft_ms={ttft:.2f} "
            f"median_decode_tps={decode:.2f} median_e2e_tps={e2e:.2f}"
        )
    if "parent" in summary_hashes and "tuned" in summary_hashes:
        parity = (
            "MATCH" if len(summary_hashes["parent"]) == 1
            and summary_hashes["parent"] == summary_hashes["tuned"] else "MISMATCH"
        )
        print(f"text_parity={parity}")
    print(f"wrote {len(records)} samples to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
