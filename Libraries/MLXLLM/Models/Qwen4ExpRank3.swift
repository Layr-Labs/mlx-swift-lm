// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXFast
import MLXLMCommon

/// Both passes compact in original block order. Each slice has at least
/// 512 entries. A local loser therefore has at least 512 global predecessors
/// by (score descending, index descending) and can never survive the merge.
enum Qwen4ExpRank3Kernel {
    static let local = MLXFast.metalKernel(
        name: "darkbloom_qwen4_rank3_slice_v1",
        inputNames: ["scores", "counts"], outputNames: ["slice_keys", "slice_ids"],
        source: source(merge: false), header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
        ensureRowContiguous: true)

    static let finalIDs = MLXFast.metalKernel(
        name: "darkbloom_qwen4_rank3_merge_v1",
        inputNames: ["slice_keys", "slice_ids"], outputNames: ["indices"],
        source: source(merge: true), header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
        ensureRowContiguous: true)

    static func source(merge: Bool) -> String {
        let setup = merge ? """
            constexpr uint CAP = 12u;
            const uint row = threadgroup_position_in_grid.x;
            const uint count = uint(slice_keys_shape[2]);
            const size_t base = size_t(row) * size_t(count);
            const size_t output_base = size_t(row) * 512u;
            """ : """
            constexpr uint CAP = 4u;
            const uint row = threadgroup_position_in_grid.y;
            const uint part = threadgroup_position_in_grid.x;
            const uint parts = threadgroups_per_grid.x;
            const uint n = uint(counts[row]);
            const uint start = part * n / parts;
            const uint count = (part + 1u) * n / parts - start;
            const size_t base = size_t(row) * size_t(scores_shape[2]) + start;
            const size_t output_base = (size_t(row) * parts + part) * 512u;
            """
        let key = merge ? "slice_keys[base + off]" : "qwen4_ordered_key_32(scores[base + off])"
        let emit = merge ? "indices[output_base + slot] = int(slice_ids[base + off]);" : """
            slice_keys[output_base + slot] = word;
            slice_ids[output_base + slot] = start + off;
            """
        return """
            \(setup)
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = sg * 32u + lane;
            const uint steps = (count + 1023u) / 1024u;
            const uint first = sg * (32u * steps) + lane;
            alignas(16) threadgroup atomic_uint hist[2048];
            alignas(16) threadgroup uint partial_a[32];
            alignas(16) threadgroup uint partial_b[32];
            alignas(16) threadgroup uint state[3];

            // A SIMD group owns consecutive stripes of 32 keys. The score load
            // and the final write use exactly the same stripe-to-lane mapping.
            uint words[CAP];
            for (uint j = 0u; j < steps; ++j) {
                const uint off = first + j * 32u;
                words[j] = off < count ? \(key) : 0u;
            }
            uint threshold = 0u;
            uint above = 0u;
            for (int pass = 0; pass < 3; ++pass) {
                const uint shift = pass == 0 ? 21u : (pass == 1 ? 10u : 0u);
                const int bins = pass == 2 ? 1024 : 2048;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                if (bins == 2048) {
                    atomic_store_explicit(&hist[1024u + tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < steps; ++j) {
                    const uint word = words[j];
                    const uint mask = pass == 0 ? 0u : (pass == 1 ? 0xffe00000u : 0xfffffc00u);
                    if (first + j * 32u < count && (word & mask) == threshold) {
                        const uint bin = (word >> shift) & uint(bins - 1);
                        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_find_bin_1024(hist, bins, above, 512u, tid, lane, sg, partial_a, partial_b, state);
                threshold |= state[0] << shift;
                above = state[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Upper 16 bits count strict winners, lower 16 count ties.
            // Neither prefix can exceed 12,288. Drop the earliest ties.
            const uint skip = above + state[2] - 512u;
            uint mine = 0u;
            for (uint j = 0u; j < steps; ++j) {
                if (first + j * 32u < count) {
                    mine += words[j] > threshold ? 65536u : uint(words[j] == threshold);
                }
            }
            const uint total = metal::simd_sum(mine);
            if (lane == 0u) { partial_a[sg] = total; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint prefix = metal::simd_prefix_exclusive_sum(partial_a[lane]);
            uint prior = metal::simd_shuffle(prefix, ushort(sg));
            for (uint j = 0u; j < steps; ++j) {
                const uint off = first + j * 32u;
                const uint word = words[j];
                const uint inc = off >= count ? 0u : (word > threshold ? 65536u : uint(word == threshold));
                const uint before = prior + metal::simd_prefix_exclusive_sum(inc);
                prior += metal::simd_sum(inc);
                const uint ties = before & 65535u;
                if (inc == 65536u || (inc == 1u && ties >= skip)) {
                    const uint slot = (before >> 16) + (ties - metal::min(skip, ties));
                    \(emit)
                }
            }
            \(KernelScratch.clear("hist partial_a partial_b state"))
            """
    }

    static func run(_ scores: MLXArray, blocks: [Int], width: Int) -> MLXArray? {
        guard width == 1 || width == 2, scores.dtype == .float32,
            let parts = Qwen4ExpRank3.partitions(blocks), let n = blocks.max(),
            scores.ndim == 3, scores.shape3 == (1, 3 * width, n)
        else { return nil }
        let rows = 3 * width
        let counts = MLXArray(blocks.flatMap { repeatElement(Int32($0), count: width) })
        let shape = [1, rows, 512 * parts]
        let slices = local(
            [scores, counts], grid: (1024 * parts, rows, 1), threadGroup: (1024, 1, 1),
            outputShapes: [shape, shape], outputDTypes: [.uint32, .uint32])
        guard slices.count == 2 else { return nil }
        return finalIDs(
            slices, grid: (1024 * rows, 1, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[1, rows, 512]], outputDTypes: [.int32]).first
    }
}


/// Share the narrow selector's bank and stream lease, but retain the original scores.
enum Qwen4ExpRank3 {
    static let key = "DARKBLOOM_QWEN4_B3_RANK3"
    static let enabled = Qwen4ExpEnvironment.snapshot[key] == "1"

    static func partitions(_ blocks: [Int]) -> Int? {
        guard blocks.count == 3, blocks.allSatisfy({ (8193 ... 98_304).contains($0) }),
            let n = blocks.max(), let shortest = blocks.min()
        else { return nil }
        let p = (n + 4095) / 4096
        // The merge reads exactly 512 real entries from every slice.
        guard (3 ... 24).contains(p), shortest >= 512 * p else { return nil }
        return p
    }

    static func allowed(
        _ width: Int, _ e: [String: String], gpu: String, arch: String
    ) -> Bool {
        e[key] == "1" && e[Qwen4ExpScore3.key] == nil
            && Qwen4ExpScore3.narrowAllowed(width, e, gpu: gpu, arch: arch)
    }

    static func probe(_ width: Int) -> Bool {
        guard width == 1 || width == 2 else { return false }
        let checked: Bool? = try? withError { error -> Bool in
            let rows = 3 * width
            for (i, blocks) in [
                [8193, 8195, 12288], [12517, 12509, 12506], [32801, 32780, 32792],
                [75044, 75010, 75005], [98_304, 12288, 65537],
            ].enumerated() {
                let n = blocks.max()!
                let counts = blocks.flatMap { repeatElement(Int32($0), count: width) }
                let lengths = MLXArray(counts)
                let shape = [1, rows, n]
                let random = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0xB3_7300 + i)))
                var data = [Float](repeating: .greatestFiniteMagnitude, count: rows * n)
                for (row, count) in counts.enumerated() {
                    for j in 0 ..< Int(count) {
                        let zero: Float = j.isMultiple(of: 2) ? -0.0 : 0.0
                        data[row * n + j] = j + 2 >= Int(count) ? -.greatestFiniteMagnitude
                            : (row.isMultiple(of: 2) ? zero : Float((j * 7) % 23))
                    }
                }
                for scores in [random, MLXArray(data).reshaped(shape)] {
                    let parent = Qwen4ExpBatchedSparseSelect.narrowBlocks(
                        scores: scores, counts: lengths, totalQueries: rows)
                    guard let candidate = Qwen4ExpRank3Kernel.run(scores, blocks: blocks, width: width)
                    else { return false }
                    try error.check()
                    guard try Qwen4ExpExpertFront.matches([parent], [candidate]) else { return false }
                    try error.check()
                }
            }
            return true
        }
        return checked == true
    }

}
