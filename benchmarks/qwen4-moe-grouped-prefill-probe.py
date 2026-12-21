#!/usr/bin/env python3
"""CPU probe for the Qwen4 Flash-Next grouped MoE prefill route and tile math.

Simulates the one-launch stable counting sort / height-32 tile list used by
`Qwen4ExpMoEGroupedPrefill` (GLM5Next route kernel contract: order, inverse,
uint4(first, expert, count, 0) tiles) and the row-map vs replicated-row tile
addressing on tiny random inputs. No GPU or MLX runtime is used; the hardware
device tests live in
Tests/MLXLMTests/Kernel/Qwen4Exp/Qwen4ExpMoEGroupedPrefillTests.swift and are
UNRUN until an assigned lane runs them with
DARKBLOOM_QWEN4_MOE_GROUPED_DEVICE_TESTS=1.
"""

from __future__ import annotations

import argparse
import json
import random
import sys

EXPERTS = 512
TOPK = 10
HIDDEN = 2560
INTERMEDIATE = 640
BM = 32
MIN_ASSIGNMENTS = 2048


def stable_route(ids: list[int], experts: int, topk: int, bm: int):
    """The route kernel's counting-sort contract on host Python."""
    m = len(ids)
    order = sorted(range(m), key=lambda i: (ids[i], i))
    inverse = [0] * m
    for pos, route in enumerate(order):
        inverse[route] = pos
    tiles: list[tuple[int, int, int, int]] = []
    pos = 0
    while pos < m:
        expert = ids[order[pos]]
        end = pos
        while end < m and ids[order[end]] == expert:
            end += 1
        start = pos
        while start < end:
            count = min(bm, end - start)
            tiles.append((start, expert, count, 0))
            start += count
        pos = end
    maximum = (m + bm - 1) // bm + min(experts, m)
    return order, inverse, tiles, maximum


def make_route(tokens: int, seed: int, experts: int = EXPERTS, topk: int = TOPK) -> list[int]:
    rng = random.Random(seed)
    values: list[int] = []
    for token in range(tokens):
        # Distinct top-k experts per token, with a skewed hot expert on early
        # tokens and occasional ties/exhaustive expert coverage.
        if token < max(1, tokens // 4):
            picks = [7]
            pool = [e for e in range(experts) if e != 7]
            picks += rng.sample(pool, topk - 1)
        elif token % 17 == 0:
            picks = list(range(topk))
            rng.shuffle(picks)
        else:
            picks = rng.sample(range(experts), topk)
        values.extend(picks)
    return values


def check_route_cases() -> dict:
    cases = []
    for tokens in [205, 206, 300, 2048, 8192]:
        for seed in [1, 2, 3]:
            ids = make_route(tokens, seed)
            order, inverse, tiles, maximum = stable_route(ids, EXPERTS, TOPK, BM)
            reference_order = sorted(range(len(ids)), key=lambda i: (ids[i], i))
            assert order == reference_order, (tokens, seed, "order")
            for pos, route in enumerate(order):
                assert inverse[route] == pos, (tokens, seed, "inverse", route)
            covered = [False] * len(ids)
            sorted_ids = [ids[route] for route in order]
            assert sorted_ids == sorted(sorted_ids), (tokens, seed, "sorted ids")
            last_expert = -1
            for first, expert, count, _ in tiles:
                assert expert >= last_expert, (tokens, seed, "expert order")
                last_expert = expert
                assert 0 < count <= BM, (tokens, seed, "tile height", count)
                assert first >= 0 and first + count <= len(ids)
                for pos in range(first, first + count):
                    assert not covered[pos], (tokens, seed, "duplicate row", pos)
                    covered[pos] = True
                    assert ids[order[pos]] == expert, (tokens, seed, "tile expert")
            assert all(covered), (tokens, seed, "uncovered rows")
            plan_bound = (len(ids) + BM - 1) // BM + EXPERTS - 1
            assert len(tiles) <= plan_bound, (tokens, seed, "tile bound")
            assert len(tiles) <= maximum, (tokens, seed, "route kernel allocation bound")
            assert maximum == (len(ids) + BM - 1) // BM + min(EXPERTS, len(ids))
            cases.append({
                "tokens": tokens,
                "assignments": len(ids),
                "tiles": len(tiles),
                "plan_bound": plan_bound,
                "route_maximum": maximum,
                "max_tile": max(count for _, _, count, _ in tiles),
            })
    return {"cases": len(cases), "all_passed": True, "sample": cases[:3] + cases[-3:]}


def check_row_map_addressing() -> dict:
    try:
        import numpy as np
    except Exception as exc:  # pragma: no cover
        return {"skipped": f"numpy unavailable: {exc}"}
    rng = np.random.default_rng(72)
    tokens = 205
    hidden = 128
    out = 128
    ids = make_route(tokens, 72)
    order, inverse, tiles, maximum = stable_route(ids, EXPERTS, TOPK, BM)
    x = rng.standard_normal((tokens, hidden)).astype(np.float32)
    weights = rng.standard_normal((EXPERTS, out, hidden)).astype(np.float32) * 0.01
    sorted_rows = x[[r // TOPK for r in order], :]

    def row_product(vector, weight):
        # One fixed per-row arithmetic both addressing paths share, so the
        # comparison isolates row/expert addressing from BLAS reduction order.
        return np.sum(vector[None, :] * weight, axis=1)

    def grouped_from_replicated():
        y = np.zeros((len(ids), out), dtype=np.float32)
        for first, expert, count, _ in tiles:
            for row in range(count):
                sorted_pos = first + row
                y[sorted_pos] = row_product(sorted_rows[sorted_pos], weights[expert])
        return y

    def grouped_row_map():
        y = np.zeros((len(ids), out), dtype=np.float32)
        for first, expert, count, _ in tiles:
            for row in range(count):
                sorted_pos = first + row
                token = order[sorted_pos] // TOPK
                y[sorted_pos] = row_product(x[token], weights[expert])
        return y

    y_rep = grouped_from_replicated()
    y_map = grouped_row_map()
    bit_equal = y_rep.tobytes() == y_map.tobytes()
    assert bit_equal, "row-map and replicated addressing differ"
    # Every sorted row reads the token row recorded by order / topk.
    for pos, route in enumerate(order):
        assert np.array_equal(sorted_rows[pos], x[route // TOPK])
    return {
        "bit_equal": bit_equal,
        "tokens": tokens,
        "assignments": len(ids),
        "hidden": hidden,
        "output": out,
        "tiles": len(tiles),
    }


def traffic_estimate(tokens: int) -> dict:
    assignments = tokens * TOPK
    replicated_bytes = assignments * HIDDEN * 2  # bfloat16
    layers = 48
    return {
        "tokens": tokens,
        "assignments": assignments,
        "replicated_rows_bytes_per_layer": replicated_bytes,
        "replicated_rows_bytes_48_layers": replicated_bytes * layers,
        "replicated_rows_mib_per_large_window_48_layers": round(
            replicated_bytes * layers / (1024 * 1024), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = {
        "probe": "qwen4-exp-moe-grouped-prefill-cpu",
        "hardware": "CPU simulation only (no MLX/GPU); device tests UNRUN",
        "route_group": check_route_cases(),
        "row_map_tiles": check_row_map_addressing(),
        "replicated_rows_avoided": [traffic_estimate(t) for t in [205, 2048, 8192]],
    }
    if args.json:
        json.dump(result, sys.stdout, indent=2)
        print()
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
