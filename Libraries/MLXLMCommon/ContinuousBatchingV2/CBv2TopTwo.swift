// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

// MARK: - Hierarchical top-2

// Metal entry-point names remain stable so extraction preserves pipeline identity.
/// Shared exact ordering for the two-stage candidate-only top-2 reduction:
/// value descending, token id ascending on exact ties, and NaNs last.
let cbv2TopTwoHeader = """
        struct darkbloom_qwen35_mtp_top2_state {
            float first_value;
            float second_value;
            uint first_id;
            uint second_id;
            uint count;
        };

        inline darkbloom_qwen35_mtp_top2_state darkbloom_qwen35_mtp_top2_empty() {
            darkbloom_qwen35_mtp_top2_state state;
            state.first_value = 0.0f;
            state.second_value = 0.0f;
            state.first_id = 0;
            state.second_id = 0;
            state.count = 0;
            return state;
        }

        inline bool darkbloom_qwen35_mtp_top2_better(
            float candidate_value,
            uint candidate_id,
            float current_value,
            uint current_id
        ) {
            bool candidate_nan = isnan(candidate_value);
            bool current_nan = isnan(current_value);
            if (candidate_nan != current_nan) {
                return !candidate_nan;
            }
            if (candidate_value > current_value) {
                return true;
            }
            if (candidate_value < current_value) {
                return false;
            }
            return candidate_id < current_id;
        }

        inline void darkbloom_qwen35_mtp_top2_insert(
            thread darkbloom_qwen35_mtp_top2_state &state,
            float value,
            uint id
        ) {
            if (state.count > 0 && state.first_id == id) {
                return;
            }
            if (state.count > 1 && state.second_id == id) {
                return;
            }
            if (state.count == 0
                || darkbloom_qwen35_mtp_top2_better(
                    value, id, state.first_value, state.first_id)) {
                if (state.count > 0) {
                    state.second_value = state.first_value;
                    state.second_id = state.first_id;
                }
                state.first_value = value;
                state.first_id = id;
                state.count = min(state.count + 1, 2u);
                return;
            }
            if (state.count == 1
                || darkbloom_qwen35_mtp_top2_better(
                    value, id, state.second_value, state.second_id)) {
                state.second_value = value;
                state.second_id = id;
                state.count = 2;
            }
        }
    """

/// Stage one: 32 threadgroups per row reduce disjoint vocabulary stripes.
let cbv2TopTwoPartialSource = """
        uint lane = thread_position_in_threadgroup.x;
        uint group_index = threadgroup_position_in_grid.x;
        uint row = group_index / 32;
        uint group = group_index % 32;
        uint vocab = uint(logits_shape[2]);
        darkbloom_qwen35_mtp_top2_state local = darkbloom_qwen35_mtp_top2_empty();

        for (uint index = group * 256 + lane;
             index < vocab;
             index += 32 * 256) {
            ulong offset = ulong(row) * ulong(logits_strides[1])
                + ulong(index) * ulong(logits_strides[2]);
            darkbloom_qwen35_mtp_top2_insert(local, float(logits[offset]), index);
        }

        alignas(16) threadgroup darkbloom_qwen35_mtp_top2_state scratch[256];
        scratch[lane] = local;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (lane < stride) {
                darkbloom_qwen35_mtp_top2_state merged = scratch[lane];
                darkbloom_qwen35_mtp_top2_state other = scratch[lane + stride];
                if (other.count > 0) {
                    darkbloom_qwen35_mtp_top2_insert(
                        merged, other.first_value, other.first_id);
                }
                if (other.count > 1) {
                    darkbloom_qwen35_mtp_top2_insert(
                        merged, other.second_value, other.second_id);
                }
                scratch[lane] = merged;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            uint base = (row * 32 + group) * 2;
            uint sentinel_id = vocab + group * 2;
            float sentinel_value = as_type<float>(0x7fc00000u);
            partial_ids[base] = scratch[0].count > 0
                ? int(scratch[0].first_id) : int(sentinel_id);
            partial_ids[base + 1] = scratch[0].count > 1
                ? int(scratch[0].second_id) : int(sentinel_id + 1);
            partial_values[base] = scratch[0].count > 0
                ? scratch[0].first_value : sentinel_value;
            partial_values[base + 1] = scratch[0].count > 1
                ? scratch[0].second_value : sentinel_value;
        }
        threadgroup_clear(lane, 256, scratch);
    """

private let cbv2TopTwoPartialKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen35_mtp_top2_partial",
    inputNames: ["logits"],
    outputNames: ["partial_ids", "partial_values"],
    source: cbv2TopTwoPartialSource,
    header: ThreadgroupScratch.metalSource + cbv2TopTwoHeader,
    ensureRowContiguous: false
)

/// Stage two: one 32-lane threadgroup per row merges the partial pairs.
let cbv2TopTwoFinalizeSource = """
        uint lane = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        uint base = (row * 32 + lane) * 2;
        darkbloom_qwen35_mtp_top2_state local = darkbloom_qwen35_mtp_top2_empty();
        darkbloom_qwen35_mtp_top2_insert(
            local, partial_values[base], uint(partial_ids[base]));
        darkbloom_qwen35_mtp_top2_insert(
            local, partial_values[base + 1], uint(partial_ids[base + 1]));

        alignas(16) threadgroup darkbloom_qwen35_mtp_top2_state scratch[32];
        scratch[lane] = local;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 16; stride > 0; stride >>= 1) {
            if (lane < stride) {
                darkbloom_qwen35_mtp_top2_state merged = scratch[lane];
                darkbloom_qwen35_mtp_top2_state other = scratch[lane + stride];
                darkbloom_qwen35_mtp_top2_insert(
                    merged, other.first_value, other.first_id);
                darkbloom_qwen35_mtp_top2_insert(
                    merged, other.second_value, other.second_id);
                scratch[lane] = merged;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            uint output_base = row * 2;
            top_ids[output_base] = int(scratch[0].first_id);
            top_ids[output_base + 1] = int(scratch[0].second_id);
            top_values[output_base] = scratch[0].first_value;
            top_values[output_base + 1] = scratch[0].second_value;
        }
        threadgroup_clear(lane, 32, scratch);
    """

private let cbv2TopTwoFinalizeKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen35_mtp_top2_finalize",
    inputNames: ["partial_ids", "partial_values"],
    outputNames: ["top_ids", "top_values"],
    source: cbv2TopTwoFinalizeSource,
    header: ThreadgroupScratch.metalSource + cbv2TopTwoHeader,
    ensureRowContiguous: false
)

/// Exact top-2 token ids and logit values for every row of `[1, rows, vocab]`.
///
/// Returns lazy device arrays shaped `[rows, 2]`: ids are `int32`, values are
/// `float32`. No evaluation or host read occurs here. Results are ordered by
/// value descending, then token id ascending on exact ties, with NaNs last.
package func cbv2TopTwoRows(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray) {
    precondition(logits.ndim == 3 && logits.dim(0) == 1)
    let rows = logits.dim(1)
    let vocabularySize = logits.dim(2)
    precondition(rows > 0 && vocabularySize >= 2)

    let partials = cbv2TopTwoPartialKernel(
        [logits],
        grid: (rows * 32 * 256, 1, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[rows, 32, 2], [rows, 32, 2]],
        outputDTypes: [.int32, .float32]
    )
    let outputs = cbv2TopTwoFinalizeKernel(
        partials,
        grid: (rows * 32, 1, 1),
        threadGroup: (32, 1, 1),
        outputShapes: [[rows, 2], [rows, 2]],
        outputDTypes: [.int32, .float32]
    )
    return (outputs[0], outputs[1])
}

/// Fused stage one: 32 threadgroups per row reduce disjoint vocabulary stripes,
/// optionally applying the contiguous reserved-token mask in-register and
/// computing the exact per-row non-finite flag in the same single DRAM pass.
/// Credit: benbuschmann, submission 547322bc.
private let cbv2TopTwoAndNonFinitePartialKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_mtp_top2_nf_partial",
    inputNames: ["logits"],
    outputNames: ["partial_ids", "partial_values", "partial_nonfinite"],
    source: """
        uint lane = thread_position_in_threadgroup.x;
        uint group_index = threadgroup_position_in_grid.x;
        uint row = group_index / 32;
        uint group = group_index % 32;
        uint vocab = uint(logits_shape[2]);
        darkbloom_qwen35_mtp_top2_state local = darkbloom_qwen35_mtp_top2_empty();
        uint local_nf = 0u;

        float mask_fill = 0.0f;
        if (MASK_MODE == 1) {
            mask_fill = as_type<float>(0xFF7F0000u);
        } else if (MASK_MODE == 2) {
            mask_fill = -65504.0f;
        } else if (MASK_MODE == 3) {
            mask_fill = -FLT_MAX;
        }

        for (uint index = group * 256 + lane;
             index < vocab;
             index += 32 * 256) {
            ulong offset = ulong(row) * ulong(logits_strides[1])
                + ulong(index) * ulong(logits_strides[2]);
            float v = float(logits[offset]);
            if (MASK_MODE != 0 && index >= uint(MASK_START) && index <= uint(MASK_END)) {
                v = mask_fill;
            }
            if (!isfinite(v)) {
                local_nf = 1u;
            }
            darkbloom_qwen35_mtp_top2_insert(local, v, index);
        }

        alignas(16) threadgroup darkbloom_qwen35_mtp_top2_state scratch[256];
        alignas(16) threadgroup uint nf_scratch[256];
        scratch[lane] = local;
        nf_scratch[lane] = local_nf;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (lane < stride) {
                darkbloom_qwen35_mtp_top2_state merged = scratch[lane];
                darkbloom_qwen35_mtp_top2_state other = scratch[lane + stride];
                if (other.count > 0) {
                    darkbloom_qwen35_mtp_top2_insert(
                        merged, other.first_value, other.first_id);
                }
                if (other.count > 1) {
                    darkbloom_qwen35_mtp_top2_insert(
                        merged, other.second_value, other.second_id);
                }
                scratch[lane] = merged;
                nf_scratch[lane] |= nf_scratch[lane + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            uint group_flat = row * 32 + group;
            uint base = group_flat * 2;
            uint sentinel_id = vocab + group * 2;
            float sentinel_value = as_type<float>(0x7fc00000u);
            partial_ids[base] = scratch[0].count > 0
                ? int(scratch[0].first_id) : int(sentinel_id);
            partial_ids[base + 1] = scratch[0].count > 1
                ? int(scratch[0].second_id) : int(sentinel_id + 1);
            partial_values[base] = scratch[0].count > 0
                ? scratch[0].first_value : sentinel_value;
            partial_values[base + 1] = scratch[0].count > 1
                ? scratch[0].second_value : sentinel_value;
            partial_nonfinite[group_flat] = int(nf_scratch[0]);
        }
    \(KernelScratch.clear("scratch nf_scratch"))
    """,
    header: cbv2TopTwoHeader,
    ensureRowContiguous: false
)

/// Fused stage two: one 32-lane threadgroup per row merges partial top-2 and
/// non-finite flags into `[rows, 2]` + `[rows]`.
private let cbv2TopTwoAndNonFiniteFinalizeKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_mtp_top2_nf_finalize",
    inputNames: ["partial_ids", "partial_values", "partial_nonfinite"],
    outputNames: ["top_ids", "top_values", "non_finite"],
    source: """
        uint lane = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        uint group_flat = row * 32 + lane;
        uint base = group_flat * 2;
        darkbloom_qwen35_mtp_top2_state local = darkbloom_qwen35_mtp_top2_empty();
        darkbloom_qwen35_mtp_top2_insert(
            local, partial_values[base], uint(partial_ids[base]));
        darkbloom_qwen35_mtp_top2_insert(
            local, partial_values[base + 1], uint(partial_ids[base + 1]));

        alignas(16) threadgroup darkbloom_qwen35_mtp_top2_state scratch[32];
        alignas(16) threadgroup uint nf_scratch[32];
        scratch[lane] = local;
        nf_scratch[lane] = uint(partial_nonfinite[group_flat]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 16; stride > 0; stride >>= 1) {
            if (lane < stride) {
                darkbloom_qwen35_mtp_top2_state merged = scratch[lane];
                darkbloom_qwen35_mtp_top2_state other = scratch[lane + stride];
                darkbloom_qwen35_mtp_top2_insert(
                    merged, other.first_value, other.first_id);
                darkbloom_qwen35_mtp_top2_insert(
                    merged, other.second_value, other.second_id);
                scratch[lane] = merged;
                nf_scratch[lane] |= nf_scratch[lane + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            uint output_base = row * 2;
            top_ids[output_base] = int(scratch[0].first_id);
            top_ids[output_base + 1] = int(scratch[0].second_id);
            top_values[output_base] = scratch[0].first_value;
            top_values[output_base + 1] = scratch[0].second_value;
            non_finite[row] = int(nf_scratch[0] != 0u ? 1u : 0u);
        }
    \(KernelScratch.clear("scratch nf_scratch"))
    """,
    header: cbv2TopTwoHeader,
    ensureRowContiguous: false
)

private struct CBv2TopTwoNFPartialKey: Hashable {
    let rows: Int
    let maskMode: Int
    let maskStart: Int
    let maskEnd: Int
}

private let cbv2TopTwoNFPartialLock = NSLock()
nonisolated(unsafe) private var cbv2TopTwoNFPartialCache:
    [CBv2TopTwoNFPartialKey: MLXFast.MLXFastKernel.Launch] = [:]

private let cbv2TopTwoNFFinalizeLock = NSLock()
nonisolated(unsafe) private var cbv2TopTwoNFFinalizeCache:
    [Int: MLXFast.MLXFastKernel.Launch] = [:]

/// Exact top-2 token ids, top-2 float32 values, and per-row non-finite int32
/// flags for every row of `[1, rows, vocab]` in one single vocabulary scan,
/// optionally masking a contiguous reserved-token suffix in-register.
public func cbv2TopTwoAndNonFiniteRows(
    _ logits: MLXArray,
    maskReservedRange: ClosedRange<Int>? = nil
) -> (ids: MLXArray, values: MLXArray, nonFinite: MLXArray) {
    precondition(logits.ndim == 3 && logits.dim(0) == 1)
    let rows = logits.dim(1)
    let vocabularySize = logits.dim(2)
    precondition(rows > 0 && vocabularySize >= 2)

    let maskMode: Int
    let maskStart: Int
    let maskEnd: Int
    if let range = maskReservedRange {
        switch logits.dtype {
        case .bfloat16: maskMode = 1
        case .float16: maskMode = 2
        case .float32: maskMode = 3
        default: maskMode = 0
        }
        maskStart = range.lowerBound
        maskEnd = range.upperBound
    } else {
        maskMode = 0
        maskStart = 0
        maskEnd = 0
    }

    let partialKey = CBv2TopTwoNFPartialKey(
        rows: rows, maskMode: maskMode, maskStart: maskStart, maskEnd: maskEnd)
    let partialLaunch: MLXFast.MLXFastKernel.Launch = cbv2TopTwoNFPartialLock.withLock {
        if let cached = cbv2TopTwoNFPartialCache[partialKey] { return cached }
        let built = cbv2TopTwoAndNonFinitePartialKernel.prepare(
            template: [
                ("MASK_MODE", maskMode),
                ("MASK_START", maskStart),
                ("MASK_END", maskEnd),
            ],
            grid: (rows * 32 * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, 32, 2], [rows, 32, 2], [rows, 32]],
            outputDTypes: [.int32, .float32, .int32]
        )
        if cbv2TopTwoNFPartialCache.count < 64 {
            cbv2TopTwoNFPartialCache[partialKey] = built
        }
        return built
    }
    let partials = partialLaunch([logits])

    let finalizeLaunch: MLXFast.MLXFastKernel.Launch = cbv2TopTwoNFFinalizeLock.withLock {
        if let cached = cbv2TopTwoNFFinalizeCache[rows] { return cached }
        let built = cbv2TopTwoAndNonFiniteFinalizeKernel.prepare(
            grid: (rows * 32, 1, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[rows, 2], [rows, 2], [rows]],
            outputDTypes: [.int32, .float32, .int32]
        )
        if cbv2TopTwoNFFinalizeCache.count < 64 {
            cbv2TopTwoNFFinalizeCache[rows] = built
        }
        return built
    }
    let outputs = finalizeLaunch(partials)
    return (outputs[0], outputs[1], outputs[2])
}
