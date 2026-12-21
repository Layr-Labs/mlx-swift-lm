// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0
//
// Portions of the per-4-row list builder (history-word masking, SIMD prefix
// sum, ascending `(block << 8) | rowBits` entry packing) are adapted from
// Splash 1.9.0 `runtime/metal/kernels/shared/sparse_attention.metal`
// (`attention_block_lists`; commit 5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd;
// Apache-2.0, Splash contributors; https://github.com/incoai/splash). See
// ThirdPartyNotices/Splash.md and splash-Apache-2.0.txt. No pages, quantization
// scales, gates, splits or reductions are ported.
//
// Default-OFF Qwen4 QSA prefill row-list path (`DARKBLOOM_QWEN4_QSA_ROW_LISTS`):
// exact selected block IDs -> per-row bitmap -> per-4-row block lists -> one
// fused list-union sparse prefill attention kernel (`Qwen4ExpQSARowListAttend`).
// Score, selection, tie order, chunking and the parent NAX/native/portable
// fallbacks are unchanged. Only qwen4_moe / qwen4_moe_text prefill chunks of at
// least 512 rows on Apple10/11 tensor-unit GPUs (the NAX probe), GQA 8 / D 256
// / 2 KV heads / bf16 / ratio 4 / Top-512, enter here; every other model, chip,
// dtype, layout or shape returns nil before any new allocation or kernel.

import Foundation
import MLX
import MLXLMCommon

/// Dispatch counts of `Qwen4ExpQSARowLists` (tests and activation evidence).
public enum Qwen4ExpQSARowListsInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var lastRows = 0
    nonisolated(unsafe) private static var lastLists = 0
    nonisolated(unsafe) private static var loggedFirst = false

    static func record(rows: Int, lists: Int) {
        let first = lock.withLock { () -> Bool in
            calls += 1
            lastRows = rows
            lastLists = lists
            let first = !loggedFirst
            loggedFirst = true
            return first
        }
        if first {
            FileHandle.standardError.write(
                Data(
                    "[qwen4-qsa-row-lists] dispatch rows=\(rows) lists=\(lists) kvHeads=2 stride=2053\n"
                        .utf8))
        }
    }

    public static func snapshot() -> Int { lock.withLock { calls } }

    public static func resetForTesting() {
        lock.withLock {
            calls = 0
            lastRows = 0
            lastLists = 0
            loggedFirst = false
        }
    }
}

enum Qwen4ExpQSARowLists {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_ROW_LISTS"
    static let listRows = 4
    static let rowBits = 8
    static let blockTokens = 4
    static let topK = 512
    static let listStride = 2053
    static let minimumQueries = 512
    static let headDim = 256
    static let kvHeads = 2
    static let gqa = 8
    static let groupThreads = 256
    static let maxMaskWords = 4096

    /// Tests only; production leaves these nil and reads the snapshot once at
    /// model load (`apply`) and re-checks at dispatch.
    @TaskLocal static var enabledOverride: Bool?
    @TaskLocal static var availableOverride: Bool?

    /// The NAX tensor-unit probe is the existing Apple10/11 chip-family gate
    /// (M5 family and later tensor-unit GPUs); unknown and Apple9 GPUs are false.
    static let tensorUnitsAvailable: Bool = Qwen4ExpQSANax.available

    static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    /// Model + chip + environment scope evaluated at model load. With the
    /// switch unset/off this returns false before probing the GPU.
    static func applies(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        tensorUnits: Bool? = nil
    ) -> Bool {
        guard isEnabled(environment: environment) else { return false }
        guard let modelType, modelType == "qwen4_moe" || modelType == "qwen4_moe_text" else {
            return false
        }
        return tensorUnits ?? availableOverride ?? tensorUnitsAvailable
    }

    static func alignedBF16(_ array: MLXArray) -> Bool {
        guard array.ndim == 4, array.dim(3) == headDim else { return false }
        let strides = array.strides
        guard strides.count == 4, strides[3] == 1, strides[1] >= 0, strides[2] >= 0,
            strides[1] % 8 == 0, strides[2] % 8 == 0
        else { return false }
        return true
    }

    /// Bitmap scatter + per-4-row list builder from exact parent selected IDs.
    /// Returns nil on geometry outside the authored kernels.
    static func buildLists(
        selected: MLXArray, rows: Int, qOffset: Int, maxBlocks: Int, maskWords: Int
    ) -> (lists: MLXArray, counts: MLXArray)? {
        guard rows > 0, maxBlocks > 0, maskWords > 0, maskWords <= maxMaskWords,
            selected.dtype == .int32, selected.size == rows * topK
        else { return nil }
        let listCount = (rows + listRows - 1) / listRows
        let bitmapParams = MLXArray([Int32(clamping: qOffset), Int32(clamping: maskWords)])
        // MLX's grid counts threads: one full 256-thread group per row and per list.
        let mask = bitmapKernel(
            [selected, bitmapParams], template: [], grid: (rows * groupThreads, 1, 1),
            threadGroup: (groupThreads, 1, 1), outputShapes: [[rows, maskWords]],
            outputDTypes: [.uint32])[0]
        let listParams = MLXArray([
            Int32(clamping: qOffset), Int32(clamping: rows), Int32(clamping: maskWords),
            Int32(clamping: listStride),
        ])
        let outputs = listKernel(
            [mask, listParams], template: [], grid: (listCount * groupThreads, 1, 1),
            threadGroup: (groupThreads, 1, 1),
            outputShapes: [[listCount, listStride], [listCount]],
            outputDTypes: [.uint32, .uint32])
        return (outputs[0], outputs[1])
    }

    /// `[1, qL, 16, 256]` for queries `[1, 16, qL, 256]` at absolute rows
    /// `qOffset ..< qOffset + qL`, bf16 K/V `[1, 2, kL, 256]` and ascending
    /// selected blocks `[1, qL, 512]`; nil where the row-list kernel is out of
    /// scope so the parent NAX/native/portable order runs unchanged.
    static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, selectedBlocks: MLXArray,
        qOffset: Int, scale: Float, compressRatio: Int
    ) -> MLXArray? {
        guard enabledOverride ?? isEnabled() else { return nil }
        guard availableOverride ?? tensorUnitsAvailable else { return nil }
        guard queries.ndim == 4, queries.dim(0) == 1, queries.dim(1) == kvHeads * gqa,
            queries.dim(2) >= minimumQueries, queries.dim(3) == headDim,
            keys.ndim == 4, keys.dim(0) == 1, keys.dim(1) == kvHeads, keys.dim(3) == headDim,
            values.shape == keys.shape,
            queries.dim(2) % listRows == 0,
            queries.dtype == .bfloat16, keys.dtype == .bfloat16, values.dtype == .bfloat16,
            compressRatio == blockTokens,
            selectedBlocks.ndim == 3, selectedBlocks.dim(0) == 1,
            selectedBlocks.dim(1) == queries.dim(2), selectedBlocks.dim(2) == topK,
            [.int32, .uint32].contains(selectedBlocks.dtype),
            alignedBF16(keys), alignedBF16(values),
            qOffset >= 0
        else { return nil }
        let qL = queries.dim(2)
        let kL = keys.dim(2)
        guard kL >= 1, qOffset + qL <= kL else { return nil }
        let maxBlocks = kL / compressRatio
        guard maxBlocks >= topK else { return nil }
        let maskWords = (maxBlocks + 1 + 31) / 32
        guard maskWords > 0, maskWords <= maxMaskWords else { return nil }
        let selected: MLXArray
        if selectedBlocks.dtype == .int32 {
            selected = selectedBlocks.reshaped([qL, topK]).contiguous()
        } else {
            selected = selectedBlocks.reshaped([qL, topK]).contiguous().view(dtype: .int32)
        }
        guard
            let listsCounts = buildLists(
                selected: selected, rows: qL, qOffset: qOffset, maxBlocks: maxBlocks,
                maskWords: maskWords)
        else { return nil }
        // One copy into [kvHeads, qL, GQA 8, D] makes each list's 32 fused rows
        // (4 query rows x 8 heads) contiguous for the M=32 kernel's query slice.
        let grouped = queries.reshaped([kvHeads, gqa, qL, headDim])
            .transposed(0, 2, 1, 3).contiguous()
        guard
            let output = Qwen4ExpQSARowListAttend.attend(
                queries: grouped, keys: keys, values: values, lists: listsCounts.lists,
                counts: listsCounts.counts, qOffset: qOffset, kL: kL, qL: qL, scale: scale,
                stride: listStride)
        else { return nil }
        Qwen4ExpQSARowListsInvocation.record(
            rows: qL, lists: (qL + listRows - 1) / listRows)
        return output
    }

    private static let kernelHeader = #"""
        #include <metal_stdlib>
        using namespace metal;
        """#

    private static let bitmapKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_row_bitmap",
        inputNames: ["selected", "params"],
        outputNames: ["mask"],
        source: bitmapSource,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let listKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_row_block_lists",
        inputNames: ["mask", "params"],
        outputNames: ["lists", "counts"],
        source: listSource,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let bitmapSource = #"""
        // One threadgroup per query row: threadgroup bitmap (at most 4096 words
        // = 16 KiB) scattered atomically from the exact parent selected IDs, then
        // the causal tail block bit for the row's partial block.
        constexpr uint kMaxWords = 4096u;
        static_assert(kMaxWords * sizeof(uint) <= 32768u, "row bitmap scratch exceeds 32 KiB");
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint rows = uint(selected_shape[0]);
        const uint topK = uint(selected_shape[1]);
        const int qOffset = params[0];
        const uint maskWords = uint(params[1]);
        if (row >= rows || maskWords == 0u || maskWords > kMaxWords) { return; }
        alignas(16) threadgroup atomic_uint bits[kMaxWords];
        for (uint w = tid; w < maskWords; w += 256u) {
            atomic_store_explicit(&bits[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int position = qOffset + int(row);
        const uint visible = uint(position + 1);
        const uint complete = visible / 4u;
        const uint tail = visible % 4u;
        const uint maxBit = maskWords * 32u;
        const device int32_t* selectedRow =
            (const device int32_t*)selected + size_t(row) * size_t(topK);
        for (uint i = tid; i < topK; i += 256u) {
            const int block = int(selectedRow[i]);
            if (block >= 0 && uint(block) < complete && uint(block) < maxBit) {
                atomic_fetch_or_explicit(
                    &bits[uint(block) >> 5], 1u << (uint(block) & 31u),
                    memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && tail > 0u && complete < maxBit) {
            atomic_fetch_or_explicit(
                &bits[complete >> 5], 1u << (complete & 31u), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uint* outRow = mask + size_t(row) * size_t(maskWords);
        for (uint w = tid; w < maskWords; w += 256u) {
            outRow[w] = atomic_load_explicit(&bits[w], memory_order_relaxed);
        }
        \#(KernelScratch.clear("bits"))
        """#

    private static let listSource = #"""
        // Adapted from Splash 1.9.0 `sparse_attention.metal` (`attention_block_lists`;
        // Apache-2.0; see ThirdPartyNotices/Splash.md and splash-Apache-2.0.txt).
        // One 256-thread threadgroup per 4-row block list. Rows' bitmap words
        // are OR'd over the 4 rows and their history bits, prefix-summed across
        // all 256 threads, and emitted in ascending block order as
        // `(block << 8) | rowBits`; counts[list] is capped at stride 2053.
        const uint list = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 31u;
        const uint sg = tid >> 5;
        const uint rows = uint(params[1]);
        const uint maskWords = uint(params[2]);
        const uint stride = uint(params[3]);
        const int qOffset = params[0];
        alignas(16) threadgroup uint simd_counts[8];
        const uint firstRow = list * 4u;
        if (firstRow >= rows) {
            if (tid == 0u) counts[list] = 0u;
            return;
        }
        const uint active = min(4u, rows - firstRow);
        const uint historyBlocks =
            uint((qOffset + int(firstRow) + int(active) + 3) / 4);
        const uint words = min((historyBlocks + 31u) / 32u, maskWords);
        const uint per = (words + 255u) / 256u;
        const uint w0 = min(tid * per, words);
        const uint w1 = min(w0 + per, words);
        const device uint* masks =
            (const device uint*)mask + size_t(firstRow) * size_t(maskWords);
        uint attended = 0u;
        for (uint w = w0; w < w1; ++w) {
            const uint remaining = w * 32u < historyBlocks ? historyBlocks - w * 32u : 0u;
            const uint historyBits =
                remaining >= 32u ? 0xffffffffu
                                 : (remaining == 0u ? 0u : ((1u << remaining) - 1u));
            uint any = 0u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < active) any |= masks[size_t(r) * size_t(maskWords) + w];
            }
            attended += popcount(any & historyBits);
        }
        const uint inclusive = simd_prefix_inclusive_sum(attended);
        if (lane == 31u) simd_counts[sg] = inclusive;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = inclusive - attended;
        for (uint g = 0u; g < sg; ++g) before += simd_counts[g];
        device uint* listOut = lists + size_t(list) * size_t(stride);
        for (uint w = w0; w < w1; ++w) {
            const uint remaining = w * 32u < historyBlocks ? historyBlocks - w * 32u : 0u;
            const uint historyBits =
                remaining >= 32u ? 0xffffffffu
                                 : (remaining == 0u ? 0u : ((1u << remaining) - 1u));
            uint rowBits[4];
            uint any = 0u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                rowBits[r] = (r < active) ? masks[size_t(r) * size_t(maskWords) + w] : 0u;
                any |= rowBits[r];
            }
            any &= historyBits;
            while (any != 0u) {
                const uint bit = ctz(any);
                any &= any - 1u;
                uint entry = ((w * 32u + bit) << 8);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    entry |= ((rowBits[r] >> bit) & 1u) << r;
                }
                if (before < stride) listOut[before] = entry;
                ++before;
            }
        }
        if (tid == 255u) counts[list] = min(before, stride);
        \#(KernelScratch.clear("simd_counts"))
        """#
}
