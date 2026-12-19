import Foundation
import MLX
import MLXFast

/// Scalar fused kernels from 267068af09. Keep their original grid and template arguments.
enum Qwen4LegacyGather {

    /// The slot's token (or -1) and the copy or zero of every output row.
    private static let slotToken = """
            constexpr int kBudget = 512;
            constexpr int kRatio = 4;
            constexpr int kSlots = kBudget * kRatio + kRatio - 1;
            const int q = r / kSlots;
            const int slot = r - q * kSlots;
            const int q_abs = q_offset[0] + q;
            const int complete_blocks = (q_abs + 1) / kRatio;
            const int valid_blocks = complete_blocks < kBudget ? complete_blocks : kBudget;
            int token = -1;
            if (slot < kBudget * kRatio) {
                const int block_slot = slot / kRatio;
                if (block_slot < valid_blocks) {
                    const ulong candidate =
                        ulong(uint(selected[q * kBudget + block_slot])) * ulong(kRatio)
                        + ulong(slot % kRatio);
                    if (candidate < ulong(q_offset[1]) && candidate <= ulong(q_abs)) {
                        token = int(candidate);
                    }
                }
            } else {
                const int candidate = complete_blocks * kRatio + (slot - kBudget * kRatio);
                if (candidate < q_offset[1] && candidate <= q_abs) {
                    token = candidate;
                }
            }
        """

    static let monolithic = MLXFast.metalKernel(
        name: "cbv2_paged_selected_block_gather",
        inputNames: ["keys", "values", "table", "selected", "q_offset", "length", "previous"],
        outputNames: ["output", "fence"],
        source: """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            \(slotToken)
            const size_t target = ((size_t)h * R + r) * D + d;
            T k = T(0), v = T(0);
            if (token >= 0 && token < length[0]) {
                const int page = table[token / S];
                const size_t source = (((size_t)page * H + h) * S + token % S) * D + d;
                k = keys[source]; v = values[source];
            }
            output[target] = k;
            output[(size_t)H * R * D + target] = v;
            if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
            """, ensureRowContiguous: true)

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var segmentedKernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func segmentCopies(bindings: Int, zeroElse: Bool, batched: Bool = false)
        -> String
    {
        let copies = (0 ..< bindings).map { index in
            let branch = index == 0 ? "if" : "else if"
            return """
                    \(branch) (page > bounds[\(2 * index)] && page < bounds[\(2 * index + 1)]) {
                        const int local = page - bounds[\(2 * index)];
                        const size_t source = (((size_t)local * H + h) * S + token % S) * D + d;
                        k = segment\(index)[source];
                        v = segment\(index)[size_t(value_offsets[\(index)]) + source];
                        owned = true;
                    }
                """
        }.joined(separator: "\n")
        return """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            \(slotToken)
            const size_t target = \(batched ? "size_t(row_base[0]) + " : "")((size_t)h * R + r) * D + d;
            T k = T(0), v = T(0);
            bool owned = false;
            if (token >= 0 && token < length[0]) {
                const int page = table[token / S];
            \(copies)
            }
            if (\(zeroElse ? "true" : "owned")) {
                output[target] = k;
                output[\(batched ? "size_t(row_base[1])" : "(size_t)H * R * D") + target] = v;
            }
            if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
            """
    }

    /// `first`: writes every slot into a fresh output; otherwise writes its
    /// own rows into `output` in place.
    static func segmentedKernel(bindings: Int, first: Bool) -> MLXFast.MLXFastKernel {
        let key = "\(first ? "first" : "rest")\(bindings)"
        return kernelLock.withLock {
            if let cached = segmentedKernels[key] { return cached }
            let segments = (0 ..< bindings).map { "segment\($0)" }
            let rows = ["table", "selected", "q_offset", "length"]
            let kernel =
                first
                ? MLXFast.metalKernel(
                    name: "cbv2_segment_selected_block_gather_first\(bindings)",
                    inputNames: segments + rows + ["previous", "bounds", "value_offsets"],
                    outputNames: ["output", "fence"],
                    source: segmentCopies(bindings: bindings, zeroElse: true),
                    ensureRowContiguous: true)
                : MLXFast.metalKernel(
                    name: "cbv2_segment_selected_block_gather_rest\(bindings)",
                    inputNames: segments + rows + [
                        "output", "previous", "bounds", "value_offsets",
                    ],
                    outputNames: ["fence"],
                    source: segmentCopies(bindings: bindings, zeroElse: false),
                    ensureRowContiguous: true, mutableInputs: ["output"])
            segmentedKernels[key] = kernel
            return kernel
        }
    }

    /// `segmentedKernel` writing one row of a batch destination
    /// `[2, rows, H, R, D]` (`row_base`: the row's first element, the value
    /// block's start): `fresh` makes the destination (the batch's first row),
    /// otherwise the destination is written in place; `zeroElse` writes every
    /// slot of the row (its first pass), else only the pass's own rows.
    static func batchedKernel(bindings: Int, fresh: Bool, zeroElse: Bool)
        -> MLXFast.MLXFastKernel
    {
        let key = "batched-\(fresh ? "fresh" : (zeroElse ? "into" : "rest"))\(bindings)"
        return kernelLock.withLock {
            if let cached = segmentedKernels[key] { return cached }
            let segments = (0 ..< bindings).map { "segment\($0)" }
            let rows = ["table", "selected", "q_offset", "length"]
            let source = segmentCopies(bindings: bindings, zeroElse: zeroElse, batched: true)
            let kernel =
                fresh
                ? MLXFast.metalKernel(
                    name: "cbv2_segment_selected_block_gather_batch_first\(bindings)",
                    inputNames: segments + rows + [
                        "previous", "bounds", "value_offsets", "row_base",
                    ],
                    outputNames: ["output", "fence"], source: source, ensureRowContiguous: true)
                : MLXFast.metalKernel(
                    name:
                        "cbv2_segment_selected_block_gather_batch_\(zeroElse ? "into" : "rest")\(bindings)",
                    inputNames: segments + rows
                        + ["output", "previous", "bounds", "value_offsets", "row_base"],
                    outputNames: ["fence"], source: source, ensureRowContiguous: true,
                    mutableInputs: ["output"])
            segmentedKernels[key] = kernel
            return kernel
        }
    }
}
