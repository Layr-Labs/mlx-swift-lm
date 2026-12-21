// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0
//
// Fused QSA prefill list-union sparse attention for `DARKBLOOM_QWEN4_QSA_ROW_LISTS`.
// One 256-thread threadgroup owns one 4-row block list for one KV head: M=32
// fused rows (4 query rows x GQA 8), walked in 32-entry list steps (128
// tokens). Each of the 8 simdgroups scores its 4 entries (16 tokens) through
// an M=32 x N=16 x K=32 tensor-unit product with keys read straight from the
// strided bf16 KV view (no key stage); values pass through a 16 KiB
// threadgroup stage (32 tokens x 256 bf16) for the M=32 x N=32 x K=32 PV
// product. Weights are FP16 online-softmax weights per M row, summed and
// rescaled across the 8 simdgroups.
//
// Portions of the structure, lane-quad layout, M=32 fused-row tile, online
// softmax/reduction and output-row store are adapted from Splash 1.9.0
// `runtime/metal/kernels/common/sparse_chunk_tile.h`,
// `runtime/metal/kernels/common/chunk_attention_tile.h`,
// `runtime/metal/kernels/common/matmul_lanes.h` and
// `runtime/metal/kernels/shared/sparse_attention.metal` (commit
// 5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd; Apache-2.0, Splash contributors;
// https://github.com/incoai/splash), adapted for DarkBloom's strided bf16 KV
// views. See ThirdPartyNotices/Splash.md and splash-Apache-2.0.txt; no pages,
// quantization scales, gates, splits or reductions are ported in v1.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpQSARowListAttend {
    static let threads = 256
    static let fusedRows = 32
    static let ownEntries = 4
    static let stepEntries = 32
    static let stepTokens = 128
    static let stageTokens = 32

    static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, lists: MLXArray, counts: MLXArray,
        qOffset: Int, kL: Int, qL: Int, scale: Float, stride: Int
    ) -> MLXArray? {
        guard qL >= Qwen4ExpQSARowLists.minimumQueries,
            qL % Qwen4ExpQSARowLists.listRows == 0, kL >= 1,
            queries.ndim == 4, queries.dim(0) == Qwen4ExpQSARowLists.kvHeads,
            queries.dim(1) == qL, queries.dim(2) == Qwen4ExpQSARowLists.gqa,
            queries.dim(3) == Qwen4ExpQSARowLists.headDim,
            keys.ndim == 4, keys.dim(0) == 1, keys.dim(1) == Qwen4ExpQSARowLists.kvHeads,
            keys.dim(3) == Qwen4ExpQSARowLists.headDim, values.shape == keys.shape,
            queries.dtype == .bfloat16, keys.dtype == .bfloat16, values.dtype == .bfloat16,
            lists.dtype == .uint32, counts.dtype == .uint32,
            lists.ndim == 2, lists.dim(1) == stride, counts.ndim == 1,
            counts.dim(0) == lists.dim(0)
        else { return nil }
        let listCount = (qL + Qwen4ExpQSARowLists.listRows - 1) / Qwen4ExpQSARowLists.listRows
        guard lists.dim(0) == listCount else { return nil }
        let params = MLXArray([
            Int32(clamping: qOffset), Int32(clamping: kL), Int32(clamping: qL),
            Int32(clamping: stride),
        ])
        let output = kernel(
            [queries, keys, values, lists, counts, params, MLXArray([scale])],
            template: [],
            // MLX's grid counts threads: one full group per list and KV head.
            grid: (listCount * threads, Qwen4ExpQSARowLists.kvHeads, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[1, qL, Qwen4ExpQSARowLists.kvHeads * Qwen4ExpQSARowLists.gqa,
                Qwen4ExpQSARowLists.headDim]],
            outputDTypes: [.bfloat16])[0]
        return output
    }

    private static let kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_row_list_attend",
        inputNames: ["queries", "keys", "values", "lists", "counts", "params", "scale"],
        outputNames: ["out"],
        source: source,
        header: header,
        ensureRowContiguous: false)

    private static let header = #"""
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;

        struct QsaRowListLaneQuads {
            static constexpr constant ushort Run = 4, Stride = 16;
            static ushort2 at(ushort lane) {
                return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4,
                               ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
            }
        };
        inline float qsa_row_list_sum(float value) {
            value += simd_shuffle_xor(value, 1);
            return value + simd_shuffle_xor(value, 8);
        }
        inline float qsa_row_list_max(float value) {
            value = max(value, simd_shuffle_xor(value, 1));
            return max(value, simd_shuffle_xor(value, 8));
        }
        """#

    private static let source = #"""
        // Adapted from Splash 1.9.0 (Apache-2.0, Splash contributors; commit
        // 5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd); see ThirdPartyNotices/Splash.md
        // and splash-Apache-2.0.txt.
        constexpr int GQA = 8;
        constexpr int M = 32;
        constexpr int D = 256;
        constexpr int BlockTokens = 4;
        constexpr int StepEntries = 32;
        constexpr int StepTokens = 128;
        constexpr int Simdgroups = 8;
        constexpr int OwnEntries = 4;
        constexpr int OwnRows = 4;
        constexpr int Slice = 32;
        constexpr int StageTokens = 32;
        constexpr int Stages = StepTokens / StageTokens;
        constexpr float Log2E = 1.44269504088896341f;
        constexpr uint kScratchBytes =
            M * StepTokens * 2 + StageTokens * D * 2 + (3 * M) * 4 + Simdgroups * M * 4;
        static_assert(kScratchBytes <= 32768, "row-list attention scratch exceeds 32 KiB");

        alignas(16) threadgroup half weights[M * StepTokens];
        alignas(16) threadgroup bfloat stage[StageTokens * D];
        alignas(16) threadgroup float reference[M];
        alignas(16) threadgroup float sums[M];
        alignas(16) threadgroup float rescale[M];
        alignas(16) threadgroup float reduced[Simdgroups * M];

        const int list = int(threadgroup_position_in_grid.x);
        const int kvh = int(threadgroup_position_in_grid.y);
        const ushort sg = simdgroup_index_in_threadgroup;
        const ushort lane = thread_index_in_simdgroup;
        const uint tid = thread_position_in_threadgroup.x;
        const int qOffset = params[0];
        const int kL = params[1];
        const int qL = params[2];
        const int stride = params[3];

        const int firstRow = list * 4;
        const int activeRows = min(4, qL - firstRow);
        if (activeRows != 4 || stride <= 0) { return; }
        const int entries = min(int(counts[list]), stride);
        const int firstPosition = qOffset + firstRow;
        const int historyBlocks = (firstPosition + activeRows + 3) / 4;

        const ushort2 at = QsaRowListLaneQuads::at(lane);
        const ushort x = at.x;
        const ushort y = at.y;
        const ushort own = x / BlockTokens;

        // Grouped queries [kvHeads, qL, GQA 8, 256], contiguous: this list's
        // 4 query rows x 8 heads are 32 consecutive rows (M=32).
        const device bfloat* qList =
            (const device bfloat*)queries +
            (size_t(kvh) * size_t(qL) + size_t(firstRow)) * size_t(GQA) * size_t(D);
        const int64_t ks1 = keys_strides[1];
        const int64_t ks2 = keys_strides[2];
        const int64_t vs1 = values_strides[1];
        const int64_t vs2 = values_strides[2];
        const device uint* listBase = lists + size_t(list) * size_t(stride);

        struct BlockRef {
            uint entry;
            uint block;
            bool held;
        };
        const auto resolve = [&](int entryIndex) __attribute__((always_inline)) {
            BlockRef result;
            result.entry = 0xffffffffu;
            result.block = 0u;
            result.held = false;
            if (entryIndex < 0 || entryIndex >= entries) { return result; }
            const uint value = listBase[entryIndex];
            result.entry = value;
            result.block = value >> 8;
            result.held = int(result.block) < historyBlocks;
            return result;
        };

        if (tid < uint(M)) {
            reference[tid] = -INFINITY;
            sums[tid] = 0.0f;
            rescale[tid] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
            M, 16, Slice, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk;
        constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
            M, 32, StageTokens, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv;

        const auto query_slice = [&](ushort dimension) __attribute__((always_inline)) {
            // A const element type fails the tensor-unit operand checks on macOS 27.
            return tensor(
                const_cast<device bfloat*>(qList) + dimension, extents<int, Slice, M>(),
                array<int, 2>{1, D});
        };
        const auto staged_weights = [&](ushort stageIndex) __attribute__((always_inline)) {
            return tensor(
                weights + stageIndex * StageTokens, extents<int, StageTokens, M>(),
                array<int, 2>{1, StepTokens});
        };
        auto valuesTensor = tensor(
            stage + sg * 32, extents<int, 32, StageTokens>(), array<int, 2>{1, D});
        using QSlice = decltype(query_slice(0));
        using KCoop = decltype(qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>());
        using SCoop = decltype(qk.template get_destination_cooperative_tensor<QSlice, KCoop, float>());
        using WeightsCoop = decltype(staged_weights(0));
        using ValuesCoop = decltype(valuesTensor);
        auto running = pv.template get_destination_cooperative_tensor<WeightsCoop, ValuesCoop, float>();
        #pragma unroll
        for (ushort e = 0; e < M; ++e) running[e] = 0.0f;

        const ushort tokenThreads = ushort(D * 2 / 64);
        const auto stageValues = [&](int first, ushort stageIndex) __attribute__((always_inline)) {
            const uint tokenInStage = tid / tokenThreads;
            const uint piece = tid % tokenThreads;
            const uint token = uint(stageIndex) * StageTokens + tokenInStage;
            const int entryIndex = first + int(token) / BlockTokens;
            const BlockRef block = resolve(entryIndex);
            const uint tokenInBlock = token % BlockTokens;
            const uint position = block.block * BlockTokens + tokenInBlock;
            threadgroup uint4* target =
                reinterpret_cast<threadgroup uint4*>(stage + tokenInStage * D) + piece * 4;
            if (block.held && int(position) < kL) {
                const device uint4* source = reinterpret_cast<const device uint4*>(
                    (const device bfloat*)values + size_t(kvh) * size_t(vs1) +
                    size_t(position) * size_t(vs2)) + piece * 4;
                #pragma unroll
                for (ushort i = 0; i < 4; ++i) target[i] = source[i];
            } else {
                #pragma unroll
                for (ushort i = 0; i < 4; ++i) target[i] = uint4(0);
            }
        };

        const float scoreScale = scale[0] * Log2E;
        for (int first = 0; first < entries; first += StepEntries) {
            const int end = min(entries, first + StepEntries);
            SCoop scores = qk.template get_destination_cooperative_tensor<QSlice, KCoop, float>();
            #pragma unroll
            for (ushort e = 0; e < M / 2; ++e) scores[e] = 0.0f;
            {
                const int nearIndex = first + int(sg) * OwnEntries + int(y) / BlockTokens;
                const int farIndex = nearIndex + 8 / BlockTokens;
                const BlockRef nearBlock = resolve(nearIndex);
                const BlockRef farBlock = resolve(farIndex);
                const ushort tokenInBlock = y % BlockTokens;
                const int nearRow =
                    nearBlock.held
                    ? min(int(nearBlock.block * BlockTokens + tokenInBlock), kL - 1) : -1;
                const int farRow =
                    farBlock.held
                    ? min(int(farBlock.block * BlockTokens + tokenInBlock), kL - 1) : -1;
                #pragma unroll
                for (ushort dimension = 0; dimension < D; dimension += Slice) {
                    KCoop keysCoop = qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
                    #pragma unroll
                    for (ushort t = 0; t < Slice / 16; ++t) {
                        const uint run = uint(dimension + 16 * t + int(x)) / 4u;
                        vec<bfloat, 4> a(bfloat(0)), b(bfloat(0));
                        if (nearRow >= 0) {
                            const device vec<bfloat, 4>* kp =
                                reinterpret_cast<const device vec<bfloat, 4>*>(
                                    (const device bfloat*)keys + size_t(kvh) * size_t(ks1) +
                                    size_t(nearRow) * size_t(ks2));
                            a = kp[run];
                        }
                        if (farRow >= 0) {
                            const device vec<bfloat, 4>* kp =
                                reinterpret_cast<const device vec<bfloat, 4>*>(
                                    (const device bfloat*)keys + size_t(kvh) * size_t(ks1) +
                                    size_t(farRow) * size_t(ks2));
                            b = kp[run];
                        }
                        #pragma unroll
                        for (ushort i = 0; i < 4; ++i) {
                            keysCoop[8 * t + i] = a[i];
                            keysCoop[8 * t + 4 + i] = b[i];
                        }
                    }
                    auto slice = query_slice(dimension);
                    qk.run(slice, keysCoop, scores);
                }
            }

            const BlockRef ownBlock = resolve(first + int(sg) * OwnEntries + int(own));
            const uint attending = ownBlock.held ? ownBlock.entry : 0u;
            const uint blockBase = (ownBlock.entry >> 8) * BlockTokens;
            float raw[OwnRows][4];
            #pragma unroll
            for (ushort r = 0; r < OwnRows; ++r) {
                const int ownerRow = int(y + 8 * r) / GQA;
                const bool rowBit = ((attending >> uint(ownerRow)) & 1u) != 0u;
                const int rowLimit = firstPosition + ownerRow;
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    const uint position = blockBase + uint(j);
                    const bool visible =
                        ownBlock.held && rowBit && int(position) < kL && int(position) <= rowLimit;
                    raw[r][j] = visible ? float(scores[4 * r + j]) * scoreScale : -INFINITY;
                }
                float localMax = max(max(raw[r][0], raw[r][1]), max(raw[r][2], raw[r][3]));
                localMax = qsa_row_list_max(localMax);
                if (x == 0) {
                    reduced[int(sg) * M + int(y) + 8 * int(r)] = localMax;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(M)) {
                const uint row = tid;
                float stepMax = -INFINITY;
                #pragma unroll
                for (ushort g = 0; g < Simdgroups; ++g) {
                    stepMax = max(stepMax, reduced[int(g) * M + int(row)]);
                }
                const float old = reference[row];
                const float newMax = max(old, stepMax);
                const float factor =
                    old == -INFINITY ? 0.0f : (newMax == old ? 1.0f : fast::exp2(old - newMax));
                reference[row] = newMax;
                rescale[row] = factor;
                sums[row] *= factor;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (ushort r = 0; r < OwnRows; ++r) {
                const int rowIndex = int(y) + 8 * int(r);
                const float ref = reference[rowIndex];
                float w[4];
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    w[j] = raw[r][j] == -INFINITY ? 0.0f : fast::exp2(raw[r][j] - ref);
                }
                const uint tokenBase = (uint(sg) * OwnEntries + uint(own)) * BlockTokens;
                *reinterpret_cast<threadgroup half4*>(
                    weights + rowIndex * StepTokens + tokenBase) =
                    half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const float rowSum = qsa_row_list_sum(w[0] + w[1] + w[2] + w[3]);
                if (x == 0) reduced[int(sg) * M + rowIndex] = rowSum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(M)) {
                const uint row = tid;
                float sum = sums[row];
                #pragma unroll
                for (ushort g = 0; g < Simdgroups; ++g) {
                    sum += reduced[int(g) * M + int(row)];
                }
                sums[row] = sum;
            }

            #pragma unroll
            for (ushort e = 0; e < M; ++e) {
                const int row = int(running.get_multidimensional_index(e)[1]);
                running[e] *= rescale[row];
            }

            stageValues(first, 0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (ushort stageIndex = 0; stageIndex < Stages; ++stageIndex) {
                if (stageIndex > 0) {
                    if (first + int(stageIndex) * (StageTokens / BlockTokens) >= end) { break; }
                    stageValues(first, stageIndex);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                auto wTensor = staged_weights(stageIndex);
                pv.run(wTensor, valuesTensor, running);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort e = 0; e < M; e += 4) {
            const auto index = running.get_multidimensional_index(e);
            const int fused = int(index[1]);
            const int ownerRow = fused / GQA;
            if (ownerRow >= activeRows) { continue; }
            const uint head = uint(kvh) * GQA + uint(fused % GQA);
            const uint column = uint(sg) * 32u + uint(index[0]);
            const float denominator = sums[fused];
            vec<bfloat, 4> value;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                value[i] = bfloat(denominator > 0.0f ? running[e + i] / denominator : 0.0f);
            }
            const uint queryRow = uint(firstRow + ownerRow);
            *reinterpret_cast<device vec<bfloat, 4>*>(
                (device bfloat*)out + (size_t(queryRow) * size_t(16) + size_t(head)) * size_t(D) +
                column) = value;
        }
        \#(KernelScratch.clear("weights stage reference sums rescale reduced"))
        """#
}
