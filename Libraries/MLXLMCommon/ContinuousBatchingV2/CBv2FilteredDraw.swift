// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXFast

/// The top-k-first draw (`LogitsPipelineV2.topKFirstRows`, then
/// `CBv2TopKFirstDraw`) with its filters inside its own two launches.
///
/// Between the candidates and the token, that tail runs thirteen launches one
/// after another over at most 64 values a row: the difference to the row's
/// `logSumExp`, exp, the running sum, three filters, the draw's first launch,
/// log1p, its negation, a maximum, a division and the pick. Each waits for the
/// one before and costs far more to start than to run. Here three do it:
///   1. `CBv2TopKFirstDraw.keptSource` with the filters in front of it: MLX's
///      `precise::exp`, its contiguous scan (up to 128 values one SIMD group
///      reads four a lane, so the order of the sums is fixed) and the filters'
///      comparisons, all in `filterSorted`'s order;
///   2. MLX's own `log1p`: a runtime compile does not reproduce its bits;
///   3. `pickSource` on the ratio it now forms itself.
/// Compared at load, output for output, with the launches it replaces.
public enum CBv2FilteredDraw {
    /// `DARKBLOOM_CBV2_FILTERED_DRAW=1`, with `DARKBLOOM_CBV2_TOPK_ROWS=1`; off
    /// unless it is exactly `1`.
    public static let environmentKey = "DARKBLOOM_CBV2_FILTERED_DRAW"
    static let enabledInProcess =
        ProcessInfo.processInfo.environment[environmentKey] == "1"
    /// Tests only (nil: the process's setting).
    @TaskLocal static var override: Bool?

    /// One row's filters each (`LogitsPipelineV2.filterSorted`), `[rows, 1]`.
    struct Filters {
        let topK: MLXArray
        let topP: MLXArray
        let minP: MLXArray
    }

    /// The tokens `[rows]` (int32) that `topKFirstRows` and
    /// `CBv2TopKFirstDraw.draw` give, or nil where not covered, not checked or
    /// off. `x [rows, vocab]` float32; `width` the plan's.
    static func draw(
        x: MLXArray, width: Int, filters: Filters, greedy: MLXArray?, keys: MLXArray
    ) -> MLXArray? {
        guard override ?? enabledInProcess, x.ndim == 2, verified(vocab: x.dim(1)),
            let best = CBv2TopKRows.select(x, k: width),
            let kept = keptList(x: x, best: best, filters: filters, greedy: greedy, keys: keys)
        else { return nil }
        CBv2WayCounts.took(.draw, x.dim(0))
        CBv2WayCounts.took(.filteredDraw, x.dim(0))
        return pick(kept)
    }

    static func keptList(
        x: MLXArray, best: (indices: MLXArray, values: MLXArray), filters: Filters,
        greedy: MLXArray?, keys: MLXArray
    ) -> CBv2TopKFirstDraw.KeptList? {
        let (rows, vocab, width) = (x.dim(0), x.dim(1), best.indices.dim(1))
        guard width <= CBv2TopKRows.maxWidth,
            CBv2TopKFirstDraw.covers(rows: rows, vocab: vocab, width: width),
            x.dtype == .float32, best.indices.dtype == .uint32, best.values.dtype == .float32,
            filters.topK.dtype == .int32, filters.topP.dtype == .float32,
            filters.minP.dtype == .float32,
            [filters.topK, filters.topP, filters.minP].allSatisfy({ $0.size == rows }),
            keys.shape == [rows, 2], keys.dtype == .uint32,
            greedy.map({ $0.size == rows }) ?? true
        else { return nil }
        let modes = greedy?.reshaped([rows]).asType(.int32) ?? MLXArray.zeros([rows], dtype: .int32)
        let threads = CBv2TopKFirstDraw.softmaxThreads
        let outputs = keptKernel(
            [
                x, best.indices, best.values, logSumExp(x, axis: -1, keepDims: true),
                filters.topK, filters.topP, filters.minP, keys, modes,
            ],
            template: [
                ("TPB", threads), ("NREADS", CBv2TopKFirstDraw.softmaxReads),
                ("OWN_MAX", CBv2TopKFirstDraw.ownedLimit), ("WORDS", (vocab + 31) / 32),
            ],
            grid: (threads, 1, rows), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, width], [rows, width], [rows, width], [rows]],
            outputDTypes: [.int32, .float32, .float32, .int32])
        return .init(
            indices: outputs[0], t: outputs[1], probabilities: outputs[2], special: outputs[3])
    }

    static func pick(_ kept: CBv2TopKFirstDraw.KeptList) -> MLXArray {
        let rows = kept.t.dim(0)
        return pickKernel(
            [kept.probabilities, log1p(kept.t), kept.indices, kept.special], template: [],
            grid: (32, 1, rows), threadGroup: (32, 1, 1),
            outputShapes: [[rows]], outputDTypes: [.int32])[0]
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var checked: [Int: Bool] = [:]

    /// Whether the launches gave the draw's own outputs at `vocab` (once per
    /// vocabulary and process; call it at load).
    static func verified(vocab: Int) -> Bool {
        if let known = lock.withLock({ checked[vocab] }) { return known }
        let ok = (try? withError { try selfCheck(vocab: vocab, $0) }) ?? false
        lock.withLock { checked[vocab] = ok }
        let result = ok ? "passed" : "FAILED, the separate launches stay"
        FileHandle.standardError.write(
            Data("[cbv2-filtered-draw] load-time check at vocab \(vocab) \(result)\n".utf8))
        return ok
    }

    /// Every output of both launches against `topKFirstRows` and
    /// `CBv2TopKFirstDraw`, on the rows `CBv2TopKRows` is checked with (ties,
    /// grammar masks, values that are not finite) under different filters.
    static func selfCheck(vocab: Int, _ error: ErrorBox) throws -> Bool {
        let x = CBv2TopKRows.probes(vocab: vocab, seed: 9_300)
        let rows = x.dim(0)
        let topPs: [Float] = [0.95, 0.5, 2, 0, 0.9, 0.999]
        let minPs: [Float] = [0, 0.05, 0, 0.3, 0, 0.01, 0]
        let words = (0 ..< rows).flatMap { row -> [UInt32] in
            let (a, b) = CBv2TopKFirstDraw.keyWords(UInt64(row) &* 0x9E37_79B9_7F4A_7C15 &+ 11)
            return [a, b]
        }
        let keys = MLXArray(words).reshaped([rows, 2])
        for (width, shift) in [(20, 0), (CBv2TopKRows.maxWidth, 1), (1, 2), (20, 3)] {
            // Row 4 is greedy; some rows ask for fewer than the batch's widest.
            let sampled = (0 ..< rows).map { $0 != 4 }
            let topKs = (0 ..< rows).map { row in
                sampled[row] ? Int32(row % 3 == 1 ? max(1, width / 2) : width) : Int32(vocab)
            }
            func column<T: HasDType>(_ values: [T]) -> MLXArray {
                MLXArray(values).reshaped([rows, 1])
            }
            let filters = Filters(
                topK: column(topKs),
                topP: column((0 ..< rows).map { topPs[($0 + shift) % topPs.count] }),
                minP: column((0 ..< rows).map { minPs[($0 + shift) % minPs.count] }))
            let greedy = MLXArray(sampled.map { !$0 })
            guard
                let plan = LogitsPipelineV2.TopKFirstPlan(
                    topKs: topKs, sampled: sampled, vocabSize: vocab, enabled: true),
                !plan.needsFullSort, plan.width == width, CBv2TopKRows.covers(x, k: width)
            else { return false }
            let best = CBv2TopKRows.launch(x, k: width)
            let today = LogitsPipelineV2.topKFirstRows(
                x, plan: plan, topK: filters.topK, topP: filters.topP, minP: filters.minP)
            guard
                let want = CBv2TopKFirstDraw.keptList(
                    x: x, sortedIndices: today.sortedIndices, keep: today.keep, greedy: greedy,
                    keys: keys),
                let got = keptList(x: x, best: best, filters: filters, greedy: greedy, keys: keys)
            else { return false }
            let same = [
                all(want.indices .== got.indices),
                all(want.t.view(dtype: .uint32) .== got.t.view(dtype: .uint32)),
                all(
                    want.probabilities.view(dtype: .uint32)
                        .== got.probabilities.view(dtype: .uint32)),
                all(want.special .== got.special),
                all(CBv2TopKFirstDraw.pick(want) .== pick(got)),
            ]
            try error.check()
            try checkedEval(same)
            guard same.allSatisfy({ $0.item(Bool.self) }) else { return false }
        }
        return true
    }

    /// `CBv2TopKFirstDraw.keptSource` reading its kept mask from the filters.
    static let keptSource: String = {
        func edit(_ text: String, _ old: String, _ new: String, times: Int) -> String {
            precondition(
                text.components(separatedBy: old).count == times + 1,
                "CBv2 filtered draw: the draw's source moved: \(old)")
            return text.replacingOccurrences(of: old, with: new)
        }
        var text = CBv2TopKFirstDraw.keptSource
        text = edit(text, "keep[cbase + j]", "(flag[j] != 0u)", times: 3)
        text = edit(
            text, "alignas(16) threadgroup atomic_uint crowded[1];",
            "alignas(16) threadgroup atomic_uint crowded[1];\n"
                + "alignas(16) threadgroup uint flag[64];", times: 1)
        text = edit(text, "local_idx, local_count);", "local_idx, local_count, flag);", times: 2)
        return edit(
            text, "// 1. The kept candidates, and each thread's own kept tokens: MLX's",
            filterSource
                + "// 1. The kept candidates, and each thread's own kept tokens: MLX's",
            times: 1)
    }()

    private static let filterSource = """
        // 0. The filters over the candidates, best first.
        if (simd_group_id == 0) {
          const uint first = simd_lane_id * 4u;
          float prob[4];
          float sum[4];
          for (uint i = 0; i < 4u; ++i) {
            const uint j = first + i;
            prob[i] = 0.0f;
            if (j < W) {
              const float above = values[cbase + j] - mass[row];
              prob[i] = metal::precise::exp(above);
            }
            sum[i] = prob[i];
          }
          for (uint i = 1; i < 4u; ++i) {
            sum[i] = sum[i] + sum[i - 1u];
          }
          const float before = simd_prefix_exclusive_sum(sum[3]);
          const float least = min_p[row] * simd_broadcast_first(prob[0]);
          for (uint i = 0; i < 4u; ++i) {
            const uint j = first + i;
            if (j < W) {
              const float through = sum[i] + before;
              const float preceding = through - prob[i];
              flag[j] = uint(
                  int(j) < top_k[row] && preceding <= top_p[row] && prob[i] >= least);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        """

    private static let pickSource = """
        constexpr uint EMPTY = 0xFFFFFFFFu;
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.z;
        const uint K = uint(p_shape[1]);
        const size_t base = size_t(row) * size_t(K);
        float bv = -metal::numeric_limits<float>::infinity();
        uint bi = EMPTY;
        for (uint s = lane; s < K; s += 32) {
          const float noise = cbv2_maximum(-logs[base + s], 0x1p-33f);
          const float r = p[base + s] / noise;
          const uint v = uint(idx[base + s]);
          if (cbv2_draw_takes(bv, bi, r, v)) {
            bv = r;
            bi = v;
          }
        }
        cbv2_draw_simd(bv, bi);
        if (lane == 0) {
          const int sp = special[row];
          tokens[row] = sp >= 0 ? sp : int(bi);
        }
        """

    private static let keptKernel = MLXFast.metalKernel(
        name: "cbv2_filtered_draw_kept",
        inputNames: ["x", "sidx", "values", "mass", "top_k", "top_p", "min_p", "keys", "modes"],
        outputNames: ["idx", "t", "p", "special"],
        source: keptSource, header: ThreadgroupScratch.metalSource + CBv2TopKFirstDraw.header,
        ensureRowContiguous: true)

    private static let pickKernel = MLXFast.metalKernel(
        name: "cbv2_filtered_draw_pick",
        inputNames: ["p", "logs", "idx", "special"], outputNames: ["tokens"],
        source: pickSource, header: CBv2TopKFirstDraw.header, ensureRowContiguous: true)
}
