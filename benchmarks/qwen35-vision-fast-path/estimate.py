#!/usr/bin/env python3
"""Analytical (CPU) cost model for DARKBLOOM_QWEN35_VISION_FAST_PATH.

Counts the parent graph work that the fast path removes, from the production
Qwen 3.5/3.6/3.8 vision geometry. It is not a hardware measurement: the GPU
timing harness lives in Tests/MLXLMTests/Qwen35VisionFastPathBenchTests.swift
and must run on an assigned T3-HW lane.
"""

import json
import math


def apply_rotary_shape(head_dim):
    # VisionRotaryEmbedding(dimension: headDim / 2) builds invFreq of length
    # len(range(0, dimension, 2)); rotaryPositionEmbedding concatenates the h
    # and w frequency rows (2x that width); applyRotary tiles [1, L, 1, 2] once.
    inner_dimension = head_dim // 2
    inv_freq_width = len(range(0, inner_dimension, 2))
    freqs_width = 2 * inv_freq_width
    tiled_width = 2 * freqs_width
    assert tiled_width == head_dim
    return freqs_width, tiled_width


def case_cost(name, grids, geometry):
    depth = geometry["depth"]
    hidden = geometry["hidden_size"]
    intermediate = geometry["intermediate_size"]
    out_hidden = geometry["out_hidden_size"]
    heads = geometry["num_heads"]
    head_dim = hidden // heads
    patch = geometry["patch_size"]
    temporal = geometry["temporal_patch_size"]
    merge = geometry["spatial_merge_size"]
    freqs_width, tiled_width = apply_rotary_shape(head_dim)

    patches = sum(t * h * w for t, h, w in grids)
    segments = 1 + sum(t for t, h, w in grids if h > 0 and w > 0 and t > 0)
    frames = segments - 1

    # Shared rotary table: parent calls applyRotary for Q and K in every block;
    # fast path builds cos/sin and their tiled views once per forward.
    parent_trig_calls = 2 * depth * 2  # Q and K, cos and sin
    fast_trig_calls = 2
    removed_trig_calls = parent_trig_calls - fast_trig_calls
    trig_elements = patches * freqs_width
    removed_trig_bytes = removed_trig_calls * 2 * 4 * trig_elements  # read+write f32

    parent_tile_calls = 2 * depth * 2  # Q and K, cos and sin
    fast_tile_calls = 2
    removed_tile_calls = parent_tile_calls - fast_tile_calls
    # tiled reads [L, 1, freqs_width] and writes [L, 1, tiled_width] f32.
    removed_tile_bytes = removed_tile_calls * 4 * patches * (freqs_width + tiled_width)

    # Parent builds cumulativeSequenceLengths as MLX ops and reads it back to
    # the host in every block's Attention (depth GPU->host asArray calls).
    removed_segment_graph_ops = 1 + len(grids) + 1 + 1  # tiled, concat, cumsum, padded
    removed_segment_syncs = depth

    # Parent positional table / rotary coordinate construction ops that move to
    # the host (counted from the parent expressions in Qwen3VL.swift: per-grid
    # linspace, floor/ceil/dh/dw, corner arithmetic and bilinear weights; plus
    # the four gathers/multiplies/adds that stay on the device in both paths).
    positional_table_parent_ops = 30 * len(grids) + 28
    rotary_coordinate_parent_ops = 13 * len(grids) + 6
    removed_host_table_graph_ops = positional_table_parent_ops + rotary_coordinate_parent_ops

    # Same-work GEMM/attention arithmetic stays in both paths (context only).
    linear_flops = depth * patches * (
        hidden * 3 * hidden * 2  # qkv
        + hidden * hidden * 2  # proj
        + hidden * intermediate * 2 * 2  # MLP gate/up + down
    )
    attention_flops = depth * 4 * patches * patches * heads * head_dim
    merged = patches // (merge * merge)
    merger_hidden = hidden * merge * merge
    merger_flops = merged * (merger_hidden * merger_hidden + merger_hidden * out_hidden) * 2
    total_flops = linear_flops + attention_flops + merger_flops

    return {
        "case": name,
        "grids": grids,
        "patches": patches,
        "attention_segments": frames,
        "merged_visual_tokens": merged,
        "removed_trig_launches": removed_trig_calls,
        "removed_tile_launches": removed_tile_calls,
        "removed_rotary_bytes_f32": removed_trig_bytes + removed_tile_bytes,
        "removed_segment_graph_ops": removed_segment_graph_ops,
        "removed_segment_device_syncs": removed_segment_syncs,
        "removed_host_table_graph_ops_modeled": removed_host_table_graph_ops,
        "unchanged_tower_gflops_modeled": round(total_flops / 1e9, 1),
    }


def main():
    geometry = {
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "out_hidden_size": 4096,
        "num_heads": 16,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
    }
    cases = [
        ("single_image_1280_vision_tokens", [[1, 80, 64]]),
        ("four_images_1280_vision_tokens_each", [[1, 80, 64]] * 4),
        ("video_512px_8_frames_single_block", [[4, 32, 32]]),
        ("image_plus_video_mixed", [[1, 80, 64], [4, 32, 32]]),
    ]
    receipt = {
        "schema": "darkbloom.qwen35_vision_fast_path.estimator.v1",
        "kind": "analytical-cpu-not-hardware",
        "base": "70a1522f847e706f9e9bb7052df9cfe4f2cb2d48",
        "geometry": geometry,
        "cases": [case_cost(name, grids, geometry) for name, grids in cases],
        "notes": [
            "Removed rotary bytes are standalone f32 cos/sin and tiled-view traffic only; GEMM and attention arithmetic is unchanged.",
            "removed_host_table_graph_ops_modeled is an expression-tree count, not a kernel trace.",
            "No GPU or M5 timing was run; see README for the T3-HW lane command.",
        ],
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
