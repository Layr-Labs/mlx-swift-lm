#!/usr/bin/env python3
"""Generate a deterministic long qualification prompt at a requested word count."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

MAX_WORDS = 40000

PARAGRAPHS = [
    "Explain how unified memory on Apple silicon is shared by the central processor, graphics processor and neural engine. Describe why memory bandwidth often limits token generation for a dense model, how cache hierarchy and page size affect access patterns, and why tiled matrix multiplication keeps working sets resident in faster memory.",
    "Walk through one transformer block as if you were tracing a prompt through it. Cover tokenization, the embedding table, attention scores, the key and value caches, the feed-forward network, residual connections, normalization and the output projection. Name the tensors that grow with context length.",
    "Compare the prefill phase and the decode phase of language model inference. Explain why prefill processes many prompt tokens together while decode appends one token at a time and reuses a key value cache. Explain why prefill is often compute bound and decode is often bandwidth bound.",
    "Describe batching and continuous batching. Explain how a scheduler admits requests, how a decode step mixes rows from several requests, and why aggregate output tokens per second can rise while per-request latency also changes. Explain what a long prompt arrival does to requests that are already decoding.",
    "Describe speculative decoding and multi-token prediction. Explain drafting, verification, acceptance, rejection rollback, and why emitted tokens must match the baseline greedy output exactly. Explain why acceptance rate and verify width change decode speed, and why longer drafts are not always faster.",
    "Describe how a prefix cache works for repeated prompt prefixes. Explain block identity, cache keys, restoration, hit rate, prompt tokens saved, and why a false hit or mismatched identity is a correctness failure. Explain why time to first content and cache hit latency should be measured separately from decode throughput.",
    "Explain the measurement protocol for an ABBA experiment. Explain why alternating arms in balanced blocks controls drift, why warmups are excluded, why medians are paired per block, and why a confidence interval and minimum detectable effect matter more than a single ratio of averages.",
    "Explain the difference between lab measurements and production measurements. Discuss host load, background builds, power source, GPU memory peak, temperature and shared Macs. Explain why a number without pinned code, binary, metallib, model weights and prompt hashes is not evidence.",
    "Explain how a streaming response reaches a client. Cover token boundaries, framing, buffering, transport encryption, retries and cancellation. Explain why time to first token, time to first content, steady-state inter-token latency and total end-to-end tokens per second measure different parts of the user experience.",
    "Explain how to design a contention test for a shared Mac running more than one model. Describe incumbent decode streams, new arrivals with short, medium and long prompts, worst token gap, new arrival time to first token, aggregate output tokens per second and solo regression checks. Describe what a fair scheduler should preserve.",
]


def build_prompt(words):
    if words <= 0:
        raise ValueError("words must be positive")
    if words > MAX_WORDS:
        raise ValueError(f"words must be <= {MAX_WORDS} to stay below the 70k-token campaign cap")
    parts = []
    count = 0
    index = 0
    while count < words:
        paragraph = PARAGRAPHS[index % len(PARAGRAPHS)]
        tokens = paragraph.split()
        remaining = words - count
        if len(tokens) > remaining:
            tokens = tokens[:remaining]
        parts.append(" ".join(tokens))
        count += len(tokens)
        index += 1
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate a deterministic qualification prompt")
    parser.add_argument("--words", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    text = build_prompt(args.words)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {len(text.split())} words / {len(text.encode('utf-8'))} bytes to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
