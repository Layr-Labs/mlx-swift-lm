// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Emit QSA's selected block IDs in ascending order. Every real ID occurs
/// at most once because the first stage reads disjoint source partitions.
enum Qwen4ExpBlockBitmap {
    static let key = "DARKBLOOM_QWEN4_QSA_BLOCK_BITMAP"
    private static let mergeWords = 3
    static let maxBlocks = mergeWords * 1024 * 32
    private static let lock = NSLock()
    nonisolated(unsafe) private static var passed: Bool?

    static func matches(_ text: Qwen4ExpTextConfiguration, gpu: String, arch: String) -> Bool {
        gpu == "Apple M5 Ultra" && arch == "applegpu_g17d"
            && (text.modelType == "qwen4_moe" || text.modelType == "qwen4_moe_text")
            && text.hiddenSize == 2048 && text.hiddenLayers == 40
            && text.numExperts == 256 && text.numExpertsPerTok == 8
            && text.moeIntermediateSize == 512 && text.sharedExpertIntermediateSize == 512
            && text.indexerCompressRatio == 4 && text.indexerBudget == 2048
            && text.indexerNHeads == 4 && text.indexerHeadDim == 128
    }

    static func requested(_ text: Qwen4ExpTextConfiguration) -> Bool {
        guard Qwen4ExpEnvironment.snapshot[key] == "1", Device.defaultDevice().deviceType == .gpu
        else { return false }
        return matches(
            text, gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture)
    }

    static func supports(rows: Int, width: Int, blocks: [Int], partitions: Int) -> Bool {
        guard rows == 3, width == 1 || width == 2, blocks.count == rows,
            blocks.allSatisfy({ (512 ... maxBlocks).contains($0) }),
            let longest = blocks.max()
        else { return false }
        if partitions == 1 { return longest <= 8192 }
        return (2 ... 32).contains(partitions)
    }

    static func kernel(
        rows: Int, width: Int, blocks: [Int], partitions: Int
    ) -> MLXFast.MLXFastKernel? {
        guard supports(rows: rows, width: width, blocks: blocks, partitions: partitions),
            lock.withLock({ passed == true })
        else { return nil }
        let result = partitions == 1 ? direct : merge
        if trace, result != nil {
            let line = "QSA_BLOCK_BITMAP_V1 rows=3 width=\(width) partitions=\(partitions)\n"
            try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
        }
        return result
    }

    private static let trace =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_BLOCK_BITMAP_TRACE"] == "1"

    static func preCheck() -> (Int, Int) {
        guard Device.defaultDevice().deviceType == .gpu else { return (0, 0) }
        return lock.withLock {
            if let passed { return (1, passed ? 0 : 1) }
            let valid = compareWithParent()
            passed = valid
            let status = valid ? "PASS" : "FAIL use-parent"
            let line = "QSA_BLOCK_BITMAP_CHECK_V1 narrow+wide widths=1,2 \(status)\n"
            try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
            return (1, valid ? 0 : 1)
        }
    }

    private static let direct = makeKernel(merged: false)
    private static let merge = makeKernel(merged: true)

    private static func makeKernel(merged: Bool) -> MLXFast.MLXFastKernel? {
        guard let body = source(merged: merged) else { return nil }
        return MLXFast.metalKernel(
            name: merged ? "darkbloom_qwen4_bitmap_merge" : "darkbloom_qwen4_bitmap_direct",
            inputNames: merged ? ["stage1_keys", "stage1_indices"] : ["scores", "row_blocks"],
            outputNames: ["indices"], source: body,
            header: qwen4IndexerScoreHeader + qwen4TopK1024Header, ensureRowContiguous: true)
    }

    // Preserve the parent's three radix passes and its float-to-key mapping.
    // Decline if a source edit makes the substitution ambiguous.
    static func source(merged: Bool) -> String? {
        let original = merged ? qwen4TwoStageTopKStage2Source : Qwen4ExpWideSelect.topKSource
        let parts = original.components(separatedBy: "if (eq_total <= tie_budget) {")
        guard parts.count == 2,
            original.contains("constexpr int THREADS = 1024;"),
            original.contains("constexpr int TOPK = 512;"),
            original.contains("constexpr int BINS = 2048;"),
            merged || original.contains("constexpr uint MAX_REG = 8u;"),
            parts[0].contains("const uint tie_budget = uint(TOPK) - greater_total;"),
            parts[1].contains("qsa_bitonic_sort_512_1024(sel_idx, tid);")
        else { return nil }
        var prefix = parts[0].replacingOccurrences(of: "alignas(16) threadgroup uint sel_idx", with: "threadgroup uint sel_idx")
        let replacements = [
            ("threadgroup atomic_uint hist[BINS];",
                "threadgroup atomic_uint hist[\(merged ? mergeWords * 1024 : 2048)];"),
            ("threadgroup uint sel_idx[TOPK];", ""),
            ("threadgroup atomic_uint out_count;", ""),
            ("if (tid == 0u) {\n        atomic_store_explicit(&out_count, 0, memory_order_relaxed);\n    }", ""),
        ]
        for (old, new) in replacements {
            guard prefix.components(separatedBy: old).count == 2 else { return nil }
            prefix = prefix.replacingOccurrences(of: old, with: new)
        }
        let input =
            merged
            ? """
                const uint idx = row_idx[pos];
                if (idx >= \(maxBlocks)u) continue;
                const uint key = row_keys[pos];
                """
            : """
                const uint idx = pos;
                const uint key = reg_keys[pos / uint(THREADS)];
                """
        return prefix + """
            // Reuse the radix histogram once all 1024 lanes have read the threshold.
            constexpr uint WORDS = \(merged ? mergeWords : 1)u;
            const uint first = tid * WORDS;
            const uint length = \(merged ? "M" : "K");
            for (uint j = 0u; j < WORDS; ++j) {
                atomic_store_explicit(&hist[first + j], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool split = eq_total > tie_budget;
            for (uint pos = tid; pos < length; pos += uint(THREADS)) {
                \(input)
                if (split ? key == threshold : key >= threshold) {
                    atomic_fetch_or_explicit(&hist[idx >> 5], 1u << (idx & 31u), memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // For a split tie, discard exactly the lowest original indices.
            // A slot's candidate position is unrelated to its original index.
            if (split) {
                uint mine = 0u;
                for (uint j = 0u; j < WORDS; ++j) {
                    mine += popcount(atomic_load_explicit(&hist[first + j], memory_order_relaxed));
                }
                const uint prior = qsa_exclusive_scan_1024(
                    mine, lane, simd, partial_a, partial_b);
                const uint drop = eq_total - tie_budget;
                uint remove = prior < drop ? min(mine, drop - prior) : 0u;
                for (uint j = 0u; j < WORDS && remove != 0u; ++j) {
                    uint bits = atomic_load_explicit(&hist[first + j], memory_order_relaxed);
                    while (bits != 0u && remove != 0u) {
                        bits &= bits - 1u;
                        --remove;
                    }
                    atomic_store_explicit(&hist[first + j], bits, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid; pos < length; pos += uint(THREADS)) {
                    \(input)
                    if (key > threshold) {
                        atomic_fetch_or_explicit(&hist[idx >> 5], 1u << (idx & 31u), memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint bits[WORDS];
            uint count = 0u;
            for (uint j = 0u; j < WORDS; ++j) {
                bits[j] = atomic_load_explicit(&hist[first + j], memory_order_relaxed);
                count += popcount(bits[j]);
            }
            uint out = qsa_exclusive_scan_1024(count, lane, simd, partial_a, partial_b);
            device int* row_out = indices + size_t(row) * size_t(TOPK);
            for (uint j = 0u; j < WORDS; ++j) {
                uint word = bits[j];
                while (word != 0u && out < uint(TOPK)) {
                    row_out[out++] = int((first + j) * 32u + ctz(word));
                    word &= word - 1u;
                }
            }
            \(KernelScratch.clear("hist partial_a partial_b state", width: 4))
            """
    }

    /// Exercise real stage 1, padding, cutoff ties, and both parents. Run
    /// at load only. No model weights or live request state are involved.
    private static func compareWithParent() -> Bool {
        do {
            return try withError { fault -> Bool in
                guard let direct, let merge else { return false }
                for width in [1, 2] {
                    let rows = 3 * width
                    for longest in [1024, 8192, 9217, 12_500, 32_768, 32_769, 75_000, maxBlocks] {
                        let sizes = [513, min(longest, 5125), longest]
                        let counts = MLXArray(sizes.flatMap {
                            repeatElement(Int32($0), count: width)
                        })
                        let parts = Qwen4ExpDecodeSelector.topKPartitions(blocks: longest)
                        guard supports(rows: 3, width: width, blocks: sizes, partitions: parts)
                        else { return false }
                        var values = [Float]()
                        values.reserveCapacity(rows * longest)
                        for row in 0 ..< rows {
                            for i in 0 ..< longest {
                                let score: Float
                                switch row / width {
                                case 0: score = i.isMultiple(of: 2) ? -0.0 : 0.0
                                case 1: score = i == 0 ? 2 : 1
                                default:
                                    score = row.isMultiple(of: 2)
                                        ? Float((i * 101) % 97 - 48) : Float(i - longest / 2)
                                }
                                values.append(score)
                            }
                        }
                        let scores = MLXArray(values, [1, rows, longest])
                        func reduce(_ replacement: MLXFast.MLXFastKernel?) -> MLXArray {
                            Qwen4ExpWideSelect.reduceBlocks(
                                scores: scores, counts: counts, totalRows: rows,
                                partitions: parts, replacement: replacement)
                        }
                        let narrow = Qwen4ExpBatchedSparseSelect.narrowBlocks(
                            scores: scores, counts: counts, totalQueries: rows)
                        let wide = reduce(nil)
                        let result = reduce(parts == 1 ? direct : merge)
                        eval(narrow, wide, result)
                        try fault.check()
                        let a = narrow.asArray(Int32.self)
                        let b = wide.asArray(Int32.self)
                        let c = result.asArray(Int32.self)
                        try fault.check()
                        guard a.count == rows * 512, a == b, a == c else { return false }
                    }
                }
                return true
            }
        } catch {
            return false
        }
    }
}
