// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Exact multirow decode attention in one launch: every owning row's one
// query against its own gathered key range, below MLX's two-pass threshold.
//
// `PagedLayerCache.decodeExactSharedTransfers` gathers every row's visible
// K/V in one pass (`[1, kvHeads, total, D]`, rows back to back) and then ran
// one mask-free `MLXFast.scaledDotProductAttention` per row. With one query
// and fewer than 1,024 keys MLX takes its one-pass vector kernel
// (`sdpa_vector`) on every Apple GPU class. This launch runs that kernel's
// per-(query head) threadgroup for every row's heads at once: threadgroup
// (row, head) reads the row's own key count and start in the shared gather,
// deals key i to simdgroup i mod 32, and runs the same score, online-softmax,
// output and cross-simdgroup reduction expressions in the same order (no
// mask, no sinks, no window, unscaled keys, the query scaled once). So every
// row keeps the bits of its own call. Rows at 1,024+ keys keep their own
// calls (MLX's two-pass kernel blocks by the key count).
// Kill: DARKBLOOM_CBV2_PAGED_ROWS_SDPA=0.

import Foundation
import MLX

enum PagedRowsVectorSDPA {
    /// MLX's one-pass vector kernel's key bound (1,024+ keys take the
    /// two-pass kernel on Max/Ultra GPUs).
    static let maximumKeys = 1023
    private static let partitionMixedRows =
        ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_PAGED_ROWS_SDPA_PARTITION"] == "1"

    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_PAGED_ROWS_SDPA"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabled }

    /// `queries [B, Hq, 1, D]` against each row's `counts[b]` keys starting
    /// at column `starts[b]` of `keys`/`values` `[1, Hkv, total, D]`; output
    /// `[B, Hq, 1, D]`. Mixed lengths require explicit opt-in and two short rows.
    static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        rows: [(start: Int, count: Int)], scale: Float
    ) -> MLXArray? {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            queries.ndim == 4, keys.ndim == 4, values.shape == keys.shape,
            keys.dim(0) == 1, queries.dim(2) == 1, queries.dim(0) == rows.count,
            rows.count > 1,
            [.bfloat16, .float16, .float32].contains(queries.dtype),
            keys.dtype == queries.dtype, values.dtype == queries.dtype
        else { return nil }
        let queryHeads = queries.dim(1)
        let kvHeads = keys.dim(1)
        let headDim = queries.dim(3)
        let total = keys.dim(2)
        guard kvHeads > 0, queryHeads % kvHeads == 0, keys.dim(3) == headDim,
            headDim % 32 == 0, headDim <= 256,
            rows.allSatisfy({
                $0.count >= 1 && $0.start >= 0 && $0.start + $0.count <= total
            })
        else { return nil }
        let short = rows.indices.filter { rows[$0].count <= maximumKeys }
        if short.count == rows.count {
            return launch(
                queries: queries, keys: keys, values: values, rows: rows, scale: scale)
        }
        // A row past the one-pass bound no longer refuses the whole batch:
        // rows within the bound run the vector kernel together, the rest keep
        // their own SDPA calls, and every row is scattered back to its index.
        guard enabledOverride ?? partitionMixedRows, short.count > 1 else { return nil }
        let shortIndices = MLXArray(short.map { Int32($0) })
        let shortRows = short.map { rows[$0] }
        guard
            let shortOutput = launch(
                queries: take(queries, shortIndices, axis: 0), keys: keys, values: values,
                rows: shortRows, scale: scale)
        else { return nil }
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(rows.count)
        var shortSlot = 0
        for (index, row) in rows.enumerated() {
            if row.count <= maximumKeys {
                outputs.append(
                    take(shortOutput, MLXArray([Int32(shortSlot)]), axis: 0))
                shortSlot += 1
            } else {
                let columns = row.start ..< row.start + row.count
                outputs.append(
                    MLXFast.scaledDotProductAttention(
                        queries: queries[index ..< index + 1],
                        keys: keys[0..., 0..., columns, 0...],
                        values: values[0..., 0..., columns, 0...],
                        scale: scale, mask: .none))
            }
        }
        return concatenated(outputs, axis: 0)
    }

    /// Every row is within `maximumKeys`: one launch for all of them.
    private static func launch(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        rows: [(start: Int, count: Int)], scale: Float
    ) -> MLXArray? {
        guard rows.count > 1 else { return nil }
        let batch = queries.dim(0)
        let queryHeads = queries.dim(1)
        let kvHeads = keys.dim(1)
        let headDim = queries.dim(3)
        let starts = MLXArray(rows.map { Int32($0.start) })
        let counts = MLXArray(rows.map { Int32($0.count) })
        let outputs = kernel(
            [queries, keys, values, starts, counts, MLXArray([scale])],
            template: [
                ("T", queries.dtype), ("D", headDim), ("GQA", queryHeads / kvHeads),
                ("HQ", queryHeads),
            ],
            grid: (1024 * batch * queryHeads, 1, 1),
            threadGroup: (1024, 1, 1),
            outputShapes: [[batch, queryHeads, 1, headDim]],
            outputDTypes: [queries.dtype])
        record()
        return outputs[0]
    }

    // MLX is Copyright © 2023-2024 Apple Inc. and licensed under the MIT
    // License. The body follows mlx/backend/metal/kernels/sdpa_vector.h
    // (`sdpa_vector`, no mask/causal/window/sinks) expression for expression;
    // only the row's key range comes from `starts`/`counts`. MLX's metallib
    // is compiled without fast math while this source is compiled with it:
    // the kernel's explicit `fast::exp` stays fast, its plain divide is
    // written `precise::divide`, and it has no other transcendental.
    static let source = """
        constexpr int BN = 32;
        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = D / BD;
        typedef float U;

        thread U qv[qk_per_thread];
        thread U kv[qk_per_thread];
        thread U o[v_per_thread];

        alignas(16) threadgroup U outputs[BN * BD];
        alignas(16) threadgroup U max_scores[BN];
        alignas(16) threadgroup U sum_exp_scores[BN];

        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const int q_batch_head_idx = int(threadgroup_position_in_grid.x);
        const int row = q_batch_head_idx / HQ;
        const int kv_head_idx = (q_batch_head_idx % HQ) / GQA;
        const int N = counts[row];
        const int total = int(k_shape[2]);
        const size_t k_head_stride = size_t(total) * D;
        const size_t k_seq_stride = D;
        const int inner_k_stride = BN * int(k_seq_stride);
        const int inner_v_stride = BN * int(k_seq_stride);

        const device T* queries = q + q_batch_head_idx * D + simd_lid * qk_per_thread;
        const device T* keys = k + kv_head_idx * k_head_stride
            + (size_t(starts[row]) + simd_gid) * k_seq_stride + simd_lid * qk_per_thread;
        const device T* values = v + kv_head_idx * k_head_stride
            + (size_t(starts[row]) + simd_gid) * k_seq_stride + simd_lid * v_per_thread;
        device T* o_ptr = out + q_batch_head_idx * D + simd_gid * v_per_thread;

        for (int i = 0; i < qk_per_thread; i++) {
          qv[i] = static_cast<U>(scale[0]) * queries[i];
        }
        for (int i = 0; i < v_per_thread; i++) {
          o[i] = 0;
        }

        U max_score = -metal::numeric_limits<U>::max();
        U sum_exp_score = 0;

        for (int i = int(simd_gid); i < N; i += BN) {
          for (int j = 0; j < qk_per_thread; j++) {
            kv[j] = keys[j];
          }
          U score = 0;
          for (int j = 0; j < qk_per_thread; j++) {
            score += qv[j] * kv[j];
          }
          score = simd_sum(score);

          U new_max = max(max_score, score);
          U factor = fast::exp(max_score - new_max);
          U exp_score = fast::exp(score - new_max);

          max_score = new_max;
          sum_exp_score = sum_exp_score * factor + exp_score;

          for (int j = 0; j < v_per_thread; j++) {
            o[j] = o[j] * factor + exp_score * values[j];
          }

          keys += inner_k_stride;
          values += inner_v_stride;
        }

        if (simd_lid == 0) {
          max_scores[simd_gid] = max_score;
          sum_exp_scores[simd_gid] = sum_exp_score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        max_score = max_scores[simd_lid];
        U new_max = simd_max(max_score);
        U factor = fast::exp(max_score - new_max);
        sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

        for (int i = 0; i < v_per_thread; i++) {
          outputs[simd_lid * BD + simd_gid] = o[i];
          threadgroup_barrier(mem_flags::mem_threadgroup);
          o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
          // MLX's metallib is built without fast math: an IEEE divide.
          o[i] = sum_exp_score == 0 ? o[i] : metal::precise::divide(o[i], sum_exp_score);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (simd_lid == 0) {
          for (int i = 0; i < v_per_thread; i++) {
            o_ptr[i] = static_cast<T>(o[i]);
          }
        }

        // The threadgroup is (BN * BD, 1, 1) of BD-wide simdgroups: every thread
        // reaches this clear, and simd_gid * BD + simd_lid is its index.
        threadgroup_clear(simd_gid * BD + simd_lid, BN * BD, outputs, max_scores, sum_exp_scores);
        """

    private static let kernel = MLXFast.metalKernel(
        name: "cbv2_rows_sdpa_vector",
        inputNames: ["q", "k", "v", "starts", "counts", "scale"],
        outputNames: ["out"],
        source: source,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    static func record() { lock.withLock { calls += 1 } }
    static func snapshot() -> Int { lock.withLock { calls } }
}
