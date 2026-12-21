// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXFast

/// MLX's `argMax(logits.asType(.float32), axis: -1)` and
/// `CBv2NonFiniteLogits.flags(logits)` of each row of `logits [rows, vocab]`
/// across many threadgroups. MLX computes both as single-threadgroup
/// reductions over the row (about 54 us and 18 us a decode step at a
/// 248,320-wide vocabulary on sd2).
///
/// `pick` computes the same two values on `vocab / chunk` threadgroups per
/// row and one SIMD group to combine them:
///   - the token: MLX's `ArgMax` comparator (`arg_reduce.metal`): a NaN
///     beats any number and the lower index wins between NaNs; otherwise the
///     greater value wins and the lower index wins a tie (`==`, so -0 ties
///     +0). That is a strict total order on (value, index) pairs, so its
///     maximum does not depend on how the reduction is grouped. Values are
///     read as FP32 (`asType(.float32)` is exact for BF16 / FP16);
///   - the flag: 1 exactly when some element is not finite, which is when
///     `sum(x - x)` is NaN (every finite `x - x` is +0).
///
/// Model-agnostic. A model opts in explicitly (Qwen4's certified greedy pick,
/// `Qwen4ExpGreedyPick`); nothing here reads a model type. The kernels keep
/// their names and sources, so their compiled libraries are the same.
public enum CBv2ParallelArgMax {
    public static let threads = 256
    /// Default values per threadgroup of the first pass (32 per thread).
    public static let chunk = 8_192
    public static let maxRows = 65_535

    /// Scoped opt-in for callers whose returned logits are strictly internal
    /// and immediately reduced by `CBv2ParallelArgMax.pick` (never exposed to
    /// diagnostics, constraints, logprobs, or external samplers). When set by a
    /// model whose reserved tail slots would otherwise be overwritten with
    /// lowest-finite, `pick` scans only `0 ..< limit` without copying the full
    /// vocabulary.
    package static let threePairHeadEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_B3_PLANE_HEAD"] == "1"

    public final class DeferredValidVocab: @unchecked Sendable {
        // Only the exact rectangular verifier can offer this reduction.
        package var permitsThreePairHead = false
        package var graphEvents: CBv2MTPGraphEvents?
        public var limit: Int?
        // Only a vetted three-request, exact depth-one verify may
        // short-circuit the full target head with the six-position route.
        package var permitsHead6 = false
        /// Set by a model that found the window's greedy tokens and non-finite
        /// flags (`[rows * width]` int32) itself: exactly the values `pick`
        /// gives on its logits. The returned logits are then a placeholder.
        public var picked: (tokens: MLXArray, nonFinite: MLXArray)?
        public init() {}
    }

    @TaskLocal public static var deferredValidVocab: DeferredValidVocab?
    static let head6Requested: Bool = {
        let env = ProcessInfo.processInfo.environment
        return env["DARKBLOOM_QWEN4_MTP_HEAD6"] == "1"
            && env["DARKBLOOM_QWEN4_MTP_ACCEPT3"] == nil
            && env["DARKBLOOM_CBV2_MTP_JOIN_PICK"] == nil
            && env["DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"] == nil
            && env["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"] == nil
    }()

    /// `(argMax(logits.asType(.float32), axis: -1).asType(.int32),
    /// CBv2NonFiniteLogits.flags(logits))` for `logits [rows, vocab]`, or nil
    /// where not covered. When `validVocab` is provided (`1 ... vocab`), scans
    /// only columns `0 ..< validVocab` while preserving the full row stride
    /// `vocab` — mathematically bit-identical to overwriting columns
    /// `validVocab ..< vocab` with lowest-finite before greedy argmax and
    /// non-finite checking.
    public static func pick(
        _ logits: MLXArray, validVocab: Int? = nil
    ) -> (tokens: MLXArray, nonFinite: MLXArray)? {
        guard Device.defaultDevice().deviceType == .gpu, logits.ndim == 2,
            [.bfloat16, .float16, .float32].contains(logits.dtype),
            logits.dim(0) >= 1, logits.dim(0) <= maxRows,
            logits.dim(1) >= 1, logits.dim(1) < Int(Int32.max) - chunk
        else { return nil }
        let rows = logits.dim(0)
        let vocab = logits.dim(1)
        let limit = validVocab ?? vocab
        guard limit >= 1, limit <= vocab else { return nil }
        let key = PickKey(rows: rows, width: vocab, limit: limit, dtype: logits.dtype)
        let plan = prepared(key)
        let partial = plan.reduce([logits, plan.bounds])
        guard partial.count == 3 else { return nil }
        let final = plan.merge([partial[0], partial[1], partial[2], plan.parts])
        guard final.count == 2 else { return nil }
        return (final[0], final[1])
    }

    /// The width is the source stride. The valid limit can be smaller.
    /// Cache only dispatch configuration and these integer constants.
    private struct PickKey: Hashable {
        let rows: Int
        let width: Int
        let limit: Int
        let dtype: DType
        /// `vectorKernel` for the first pass (set by `prepared`).
        var vector = false
    }

    private struct PickPlan {
        let reduce: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch
        let bounds: MLXArray
        let parts: MLXArray
    }

    private static let planLock = NSLock()
    nonisolated(unsafe) private static var plans: [PickKey: PickPlan] = [:]

    private static func prepared(_ asked: PickKey) -> PickPlan {
        var key = asked
        key.vector =
            vectorVerified && key.dtype.size == 2 && key.width % 8 == 0 && key.limit >= 64
        if let hit = planLock.withLock({ plans[key] }) { return hit }
        // At 49,152 columns the original partition exposes only six groups.
        // Increase parallelism for a single short row. The comparator and
        // the nonfinite reduction are independent of the partition.
        let block = key.rows == 1 && key.limit >= 16_384 && key.limit <= 65_536
            ? 1_024 : chunk
        let count = (key.limit + block - 1) / block
        let reduce = (key.vector ? vectorKernel ?? partialKernel : partialKernel).prepare(
            template: [("T", key.dtype), ("TPB", threads), ("CHUNK", block)],
            grid: (threads, count, key.rows), threadGroup: (threads, 1, 1),
            outputShapes: [[key.rows, count], [key.rows, count], [key.rows, count]],
            outputDTypes: [.uint32, .float32, .int32])
        let merge = finalKernel.prepare(
            grid: (32, 1, key.rows), threadGroup: (32, 1, 1),
            outputShapes: [[key.rows], [key.rows]], outputDTypes: [.int32, .int32])
        let bounds = MLXArray([Int32(key.width), Int32(key.limit)])
        let parts = MLXArray([Int32(count)])
        eval(bounds, parts)
        let plan = PickPlan(
            reduce: reduce, merge: merge,
            bounds: bounds,
            parts: parts)
        return planLock.withLock {
            if let hit = plans[key] { return hit }
            if plans.count < 128 { plans[key] = plan }
            return plan
        }
    }

    static let header = ThreadgroupScratch.metalSource + """
        // MLX ArgMax's `reduce` (arg_reduce.metal): whether `(cv, ci)`
        // replaces the best `(bv, bi)`.
        inline bool qwen4_pick_takes(float bv, uint bi, float cv, uint ci) {
          return (metal::isnan(cv) && (!metal::isnan(bv) || bi > ci))
              || (!metal::isnan(bv) && (bv < cv || (bv == cv && bi > ci)));
        }
        inline void qwen4_pick_simd(thread float& bv, thread uint& bi) {
          for (ushort offset = 16; offset > 0; offset /= 2) {
            const float nv = simd_shuffle_down(bv, offset);
            const uint ni = simd_shuffle_down(bi, offset);
            if (qwen4_pick_takes(bv, bi, nv, ni)) {
              bv = nv;
              bi = ni;
            }
          }
        }
        """

    static let partialSource = """
            constexpr uint EMPTY = 0xFFFFFFFFu;
            constexpr uint NSG = uint(TPB) / 32;
            alignas(16) threadgroup float tg_v[NSG];
            alignas(16) threadgroup uint tg_i[NSG];
            alignas(16) threadgroup int tg_bad[NSG];
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint part = threadgroup_position_in_grid.y;
            const uint parts = threadgroups_per_grid.y;
            const uint row = threadgroup_position_in_grid.z;
            const uint stride = uint(dims[0]);
            const uint limit = uint(dims[1]);
            const uint start = part * uint(CHUNK);
            const uint stop = metal::min(limit, start + uint(CHUNK));
            // `auto`: logits of fewer than eight values are bound in the
            // constant address space.
            auto xr = x + size_t(row) * size_t(stride);
            float bv = -metal::numeric_limits<float>::infinity();
            uint bi = EMPTY;
            int bad = 0;
            for (uint i = start + tid; i < stop; i += uint(TPB)) {
              const float v = static_cast<float>(xr[i]);
              bad |= metal::isfinite(v) ? 0 : 1;
              if (qwen4_pick_takes(bv, bi, v, i)) {
                bv = v;
                bi = i;
              }
            }
            qwen4_pick_simd(bv, bi);
            bad = simd_max(bad);
            if (lane == 0) {
              tg_v[sg] = bv;
              tg_i[sg] = bi;
              tg_bad[sg] = bad;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
              bv = lane < NSG ? tg_v[lane] : -metal::numeric_limits<float>::infinity();
              bi = lane < NSG ? tg_i[lane] : EMPTY;
              bad = lane < NSG ? tg_bad[lane] : 0;
              qwen4_pick_simd(bv, bi);
              bad = simd_max(bad);
              if (lane == 0) {
                const size_t out = size_t(row) * parts + part;
                pidx[out] = bi;
                pval[out] = bv;
                pbad[out] = bad;
              }
            }
                threadgroup_clear(tid, TPB, tg_v, tg_i, tg_bad);
            """

    private static let partialKernel = MLXFast.metalKernel(
        name: "qwen4_greedy_pick_partial",
        inputNames: ["x", "dims"],
        outputNames: ["pidx", "pval", "pbad"],
        source: partialSource,
        header: header,
        ensureRowContiguous: true)

    /// The first pass with eight values a load (16 bytes) where the row is
    /// 16-byte aligned, for 2-byte logits. Each threadgroup keeps its chunk,
    /// so the partial results are the same: the maximum of a strict total
    /// order does not depend on the order a thread visits its values, and
    /// the flag is an OR. Bench (rows of 248,320 bf16, partial + final, us):
    /// 1 / 2 / 3 / 4 rows 11.47 / 12.48 / 12.89 / 13.21 -> 5.43 / 6.38 /
    /// 7.39 / 8.30, partial outputs equal on 80 banks. Compared with the
    /// stock pass at load (`preCheckVector`, ties, NaN, infinities, signed
    /// zeros); a difference or a failed launch keeps it.
    /// Kill: `DARKBLOOM_QWEN4_PICK_VECTOR=0`.
    public static let vectorEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PICK_VECTOR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var vectorVerified = false
    private static let vectorKernel: MLXFast.MLXFastKernel? = {
        let old = """
            for (uint i = start + tid; i < stop; i += uint(TPB)) {
              const float v = static_cast<float>(xr[i]);
              bad |= metal::isfinite(v) ? 0 : 1;
              if (qwen4_pick_takes(bv, bi, v, i)) {
                bv = v;
                bi = i;
              }
            }
            """
        guard partialSource.components(separatedBy: old).count == 2 else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_greedy_pick_partial_vec",
            inputNames: ["x", "dims"],
            outputNames: ["pidx", "pval", "pbad"],
            source: partialSource.replacingOccurrences(
                of: old,
                with: """
                const bool wide = (reinterpret_cast<ulong>(xr) & 15ul) == 0;
                for (uint i0 = start + tid * 8u; wide && i0 < stop; i0 += uint(TPB) * 8u) {
                  if (i0 + 8u <= stop) {
                    const uint4 w = *(const device uint4*)(xr + i0);
                    const ushort2 h[4] = {
                        as_type<ushort2>(w.x), as_type<ushort2>(w.y), as_type<ushort2>(w.z), as_type<ushort2>(w.w)};
                    for (uint k = 0; k < 8u; ++k) {
                      const float v = static_cast<float>(as_type<T>(k % 2u == 0u ? h[k / 2u].x : h[k / 2u].y));
                      bad |= metal::isfinite(v) ? 0 : 1;
                      if (qwen4_pick_takes(bv, bi, v, i0 + k)) {
                        bv = v;
                        bi = i0 + k;
                      }
                    }
                  } else {
                    for (uint i = i0; i < stop; ++i) {
                      const float v = static_cast<float>(xr[i]);
                      bad |= metal::isfinite(v) ? 0 : 1;
                      if (qwen4_pick_takes(bv, bi, v, i)) {
                        bv = v;
                        bi = i;
                      }
                    }
                  }
                }
                for (uint i = start + tid; !wide && i < stop; i += uint(TPB)) {
                  const float v = static_cast<float>(xr[i]);
                  bad |= metal::isfinite(v) ? 0 : 1;
                  if (qwen4_pick_takes(bv, bi, v, i)) {
                    bv = v;
                    bi = i;
                  }
                }
                """),
            header: header,
            ensureRowContiguous: true)
    }()

    /// The vector first pass against the stock one on rows of every special
    /// value; returns the differing partial results (nil: not run).
    public static func preCheckVector() throws -> Int? {
        vectorVerified = false
        guard vectorEnabled, Device.defaultDevice().deviceType == .gpu, let vector = vectorKernel
        else { return nil }
        let width = 248_320
        var differing = 0
        for (rows, limit) in [(1, width), (4, 248_077), (3, 200_003)] {
            var values = (MLXRandom.normal([rows, width], key: MLXRandom.key(UInt64(4_100 + rows))) * 4)
                .asType(.bfloat16)
            // Exact ties (the lower index wins), NaN, infinities and signed zeros.
            let special: [(Int, Float)] = [
                (5, 30), (17, 30), (8_200, 30), (190_001, .nan), (190_017, .nan),
                (60_000, .infinity), (61_000, -.infinity), (70_000, -0.0), (70_001, 0.0),
            ]
            var flat = values.reshaped(-1).asType(.float32).asArray(Float.self)
            for row in 0 ..< rows {
                for (column, value) in special where row != 1 || !value.isNaN {
                    flat[row * width + column] = value
                }
            }
            values = MLXArray(flat).reshaped(rows, width).asType(.bfloat16)
            let count = (limit + chunk - 1) / chunk
            let bounds = MLXArray([Int32(width), Int32(limit)])
            func run(_ kernel: MLXFast.MLXFastKernel) -> [MLXArray] {
                kernel(
                    [values, bounds],
                    template: [("T", DType.bfloat16), ("TPB", threads), ("CHUNK", chunk)],
                    grid: (threads, count, rows), threadGroup: (threads, 1, 1),
                    outputShapes: [[rows, count], [rows, count], [rows, count]],
                    outputDTypes: [.uint32, .float32, .int32])
            }
            let stock = run(partialKernel)
            let wide = run(vector)
            guard stock.count == 3, wide.count == 3 else { return -1 }
            eval(stock + wide)
            for (a, b) in zip(stock, wide) {
                differing += notEqual(a.view(dtype: .uint32), b.view(dtype: .uint32))
                    .asType(.int32).sum().item(Int.self)
            }
        }
        vectorVerified = differing == 0
        return differing
    }

    private static let finalKernel = MLXFast.metalKernel(
        name: "qwen4_greedy_pick_final",
        inputNames: ["pidx", "pval", "pbad", "dims"],
        outputNames: ["tokens", "flags"],
        source: """
            constexpr uint EMPTY = 0xFFFFFFFFu;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.z;
            const uint parts = uint(dims[0]);
            float bv = -metal::numeric_limits<float>::infinity();
            uint bi = EMPTY;
            int bad = 0;
            for (uint p = lane; p < parts; p += 32) {
              const size_t at = size_t(row) * parts + p;
              bad |= pbad[at];
              if (qwen4_pick_takes(bv, bi, pval[at], pidx[at])) {
                bv = pval[at];
                bi = pidx[at];
              }
            }
            qwen4_pick_simd(bv, bi);
            bad = simd_max(bad);
            if (lane == 0) {
              tokens[row] = int(bi);
              flags[row] = bad;
            }
            """,
        header: header,
        ensureRowContiguous: true)
}

/// Device results that are useful to an assistant, scoped to the very arrays
/// used for this round. Finalization still reads the original acceptance packet.
package struct CBv2MTPPrefoldSelection {
    let targets: MLXArray
    let drafts: MLXArray
    let tokens: MLXArray
    let position: MLXArray

    package func inputs(matching targets: MLXArray, drafts: MLXArray)
        -> (tokens: MLXArray, position: MLXArray)?
    {
        guard targets === self.targets, drafts === self.drafts else { return nil }
        return (tokens, position)
    }
}

extension CBv2ParallelArgMax {
    struct Window {
        let packet: MLXArray
        let targets: MLXArray
        let tokens: MLXArray
        let position: MLXArray
    }

    /// Off: judged runs with it decoded no faster. `DARKBLOOM_CBV2_MTP_JOIN_PICK=1` turns it on.
    private static let joinedEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_JOIN_PICK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()
    private static let joinLock = NSLock()
    nonisolated(unsafe) private static var joins = [Int: MLXFast.MLXFastKernel.Launch]()

    // A single group has one SIMD group per column. Each column uses the
    // ordinary partial reduction and final comparator. The only inter-column
    // reduction is the first disagreement, needed by the assistant alone.
    private static let joinedKernel = MLXFast.metalKernel(
        name: "cbv2_greedy_window_merge",
        inputNames: ["pidx", "pval", "pbad", "dims", "window_ids"],
        outputNames: ["packet", "targets", "safe_ids", "position"],
        source: """
            constexpr uint EMPTY = 0xFFFFFFFFu;
            const uint lane = thread_index_in_simdgroup;
            const uint row = simdgroup_index_in_threadgroup;
            const uint parts = uint(dims[0]);
            alignas(16) threadgroup int mismatch[WIDTH];
            float bv = -metal::numeric_limits<float>::infinity();
            uint bi = EMPTY;
            int bad = 0;
            for (uint p = lane; p < parts; p += 32) {
              const size_t at = size_t(row) * parts + p;
              bad |= pbad[at];
              if (qwen4_pick_takes(bv, bi, pval[at], pidx[at])) {
                bv = pval[at];
                bi = pidx[at];
              }
            }
            qwen4_pick_simd(bv, bi);
            bad = simd_max(bad);
            if (lane == 0) {
              const int target = bad ? \(CBv2NonFiniteLogits.invalidTarget) : int(bi);
              const int safe = metal::max(0, target);
              targets[row] = target;
              packet[WIDTH - 1 + row] = target;
              safe_ids[row] = safe;
              int miss = WIDTH - 1;
              if (row + 1 < uint(WIDTH)) {
                const int draft = window_ids[row + 1];
                packet[row] = draft;
                if (draft != safe) { miss = int(row); }
              }
              mismatch[row] = miss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row == 0 && lane == 0) {
              int first = WIDTH - 1;
              for (int j = 0; j < WIDTH - 1; ++j) {
                first = metal::min(first, mismatch[j]);
              }
              position[0] = first;
            }
                threadgroup_clear(row * 32 + lane, WIDTH * 32, mismatch);
            """,
        header: header, ensureRowContiguous: true)

    /// Qualify each width with synthetic partial results at model load.
    /// No logits, draft IDs or request data survive a trial.
    package static func prepareGreedyWindows() {
        guard joinedEnabled, Device.defaultDevice().deviceType == .gpu else { return }
        var checked = [Int: MLXFast.MLXFastKernel.Launch]()
        for width in 2 ... 4 {
            let passed = try? withError { fault -> MLXFast.MLXFastKernel.Launch? in
                let launch = joinedKernel.prepare(
                    template: [("WIDTH", width)],
                    grid: (32, width, 1), threadGroup: (32, width, 1),
                    outputShapes: [[2 * width - 1], [1, width], [1, width], [1]],
                    outputDTypes: [.int32, .int32, .int32, .int32])
                try fault.check()
                for (probe, parts) in [31, 32, 1, 7, 31].enumerated() {
                    let k = width - 1
                    var ids = [UInt32](), values = [Float](), flags = [Int32]()
                    var expected = [Int32](), drafts = [Int32]()
                    for row in 0 ..< width {
                        let id = Int32(100 + row)
                        let bad = probe == 4 && row == k / 2
                        for part in 0 ..< parts {
                            ids.append(UInt32(id) + UInt32((parts - part - 1) * 256))
                            values.append(bad && part == 1 ? .nan : Float(part / 2))
                            flags.append(bad && part == 1 ? 1 : 0)
                        }
                        expected.append(bad ? CBv2NonFiniteLogits.invalidTarget : id)
                        if row < k { drafts.append(probe == row ? id + 7 : id) }
                    }
                    let safe = expected.map { max(0, $0) }
                    let mismatch = (0 ..< k).first { drafts[$0] != safe[$0] } ?? k
                    let partials = [
                        MLXArray(ids).reshaped(width, parts), MLXArray(values).reshaped(width, parts),
                        MLXArray(flags).reshaped(width, parts), MLXArray([Int32(parts)]),
                        MLXArray([Int32(6)] + drafts).reshaped(1, width),
                    ]
                    try fault.check()
                    let out = launch(partials)
                    try fault.check()
                    guard out.count == 4 else { return nil }
                    try checkedEval(out)
                    let wanted = [drafts + expected, expected, safe, [Int32(mismatch)]]
                    for (tensor, reference) in zip(out, wanted) {
                        guard tensor.dtype == .int32, tensor.size == reference.count,
                            tensor.asArray(Int32.self) == reference
                        else { return nil }
                    }
                }
                return launch
            }
            if let passed { checked[width] = passed }
        }
        joinLock.withLock { joins = checked }
    }

    static func greedyWindow(_ logits: MLXArray, packed: MLXArray, validVocab: Int?) -> Window? {
        guard joinedEnabled, Device.defaultDevice().deviceType == .gpu,
            logits.ndim == 3, logits.dim(0) == 1, (2 ... 4).contains(logits.dim(1)),
            [.bfloat16, .float16, .float32].contains(logits.dtype),
            packed.ndim == 2, packed.dim(0) == 1, packed.dim(1) == logits.dim(1),
            packed.dtype == .int32
        else { return nil }
        let rows = logits.dim(1), vocab = logits.dim(2)
        let limit = validVocab ?? vocab
        guard limit >= 1, limit <= vocab, limit <= chunk * 32,
            vocab < Int(Int32.max) - chunk,
            let merge = joinLock.withLock({ joins[rows] })
        else { return nil }
        let plan = prepared(PickKey(rows: rows, width: vocab, limit: limit, dtype: logits.dtype))
        let partial = plan.reduce([logits.reshaped(rows, vocab), plan.bounds])
        guard partial.count == 3 else { return nil }
        // The C bridge calls its error handler before returning a failed
        // launch. Scope the new primitive so construction can fall back to
        // the ordinary reduction on these same logits.
        guard let result = try? withError({ fault in
            let out = merge([partial[0], partial[1], partial[2], plan.parts, packed])
            try fault.check()
            return out
        }), result.count == 4 else { return nil }
        return Window(packet: result[0], targets: result[1], tokens: result[2], position: result[3])
    }
}

/// A single assistant and its actual target own the prepared launch. No
/// round-specific tensors are retained in the plan.
package protocol CBv2Accept3Source: AnyObject {
    func accept3Plan(for model: any CBv2MTPSteppableModel) -> CBv2ParallelArgMax.Accept3?
    func prefoldAccept3(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestStates: [any CBv2MTPRequestState], selection: CBv2MTPPrefoldSelection?
    ) -> [MLXArray]?
}

extension CBv2ParallelArgMax {
    private static let accept3Kernel = MLXFast.metalKernel(
        name: "cbv2_accept3_v1",
        inputNames: ["pidx", "pval", "pbad", "dims", "drafts"],
        outputNames: ["packet", "targets", "safe_ids", "accepted"],
        source: """
            constexpr uint EMPTY = 0xFFFFFFFFu;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.z;
            const uint parts = uint(dims[0]);
            float bv = -metal::numeric_limits<float>::infinity();
            uint bi = EMPTY;
            int bad = 0;
            for (uint p = lane; p < parts; p += 32) {
              const size_t at = size_t(row) * parts + p;
              bad |= pbad[at];
              if (qwen4_pick_takes(bv, bi, pval[at], pidx[at])) {
                bv = pval[at];
                bi = pidx[at];
              }
            }
            qwen4_pick_simd(bv, bi);
            bad = simd_max(bad);
            if (lane == 0) {
              const int target = bad ? \(CBv2NonFiniteLogits.invalidTarget) : int(bi);
              const int safe = metal::max(0, target);
              targets[row] = target;
              safe_ids[row] = safe;
              packet[3u + row] = target;
              if ((row & 1u) == 0u) {
                const uint request = row >> 1;
                const int draft = drafts[request];
                packet[request] = draft;
                accepted[request] = int(draft == safe);
              }
            }
            """,
        header: header, ensureRowContiguous: true)

    /// Three independent greedy D1 decisions. The host sees [3 drafts,
    /// 6 targets], including -1 on invalid logits. The assistant sees the
    /// same clamped tokens and equality it would compute before prefold.
    package final class Accept3: @unchecked Sendable {
        private let stream = StreamOrDevice.default
        // A later vector qualification need not invalidate a certified scalar
        // scan. A withdrawn vector qualification must disable its own plan.
        private let usesVector = vectorVerified
        private let merge: MLXFast.MLXFastKernel.Launch
        private let scan: PickPlan

        private init() {
            scan = prepared(PickKey(rows: 6, width: 248_320, limit: 248_077, dtype: .bfloat16))
            merge = accept3Kernel.prepare(
                grid: (32, 1, 6), threadGroup: (32, 1, 1),
                outputShapes: [[9], [3, 2], [3, 2], [3]],
                outputDTypes: [.int32, .int32, .int32, .int32])
        }

        func pick(_ logits: MLXArray, drafts: MLXArray, validVocab: Int?) -> Window? {
            guard validVocab == 248_077, logits.shape == [3, 2, 248_320],
                logits.dtype == .bfloat16, drafts.shape == [3, 1], drafts.dtype == .int32,
                (!usesVector || vectorVerified), stream == .default,
                Device.defaultDevice().deviceType == .gpu
            else { return nil }
            return try? withError { fault -> Window? in
                let partial = scan.reduce([logits.reshaped(6, 248_320), scan.bounds])
                try fault.check()
                guard partial.count == 3 else { return nil }
                let out = merge([partial[0], partial[1], partial[2], scan.parts, drafts])
                try fault.check()
                guard out.count == 4 else { return nil }
                return Window(packet: out[0], targets: out[1], tokens: out[2], position: out[3])
            }
        }

        /// Run the deployed two-pass path at load. Exercise every acceptance
        /// pattern, a cross-part tie, signed zero, the last valid token, and
        /// nonfinite rows on each side of the reserved boundary.
        package static func prepare() -> Accept3? {
            guard !joinedEnabled, Device.defaultDevice().deviceType == .gpu else { return nil }
            guard let plan = try? withError({ fault in
                let value = Accept3()
                try fault.check()
                return value
            }) else { return nil }
            let width = 248_320
            var data = [Float](repeating: -8, count: 6 * width)
            for row in 0 ..< 6 { data[row * width + 248_077] = .nan }
            data[0] = -0.0
            data[8192] = 0
            data[width + 248_076] = 3
            data[2 * width + 12] = 4
            data[2 * width + 8193] = 4
            data[3 * width] = 1
            data[4 * width + 33] = 6
            data[5 * width + 11] = 2
            let finite = MLXArray(data).reshaped(3, 2, width).asType(.bfloat16)
            data[2 * width + 200_000] = .nan
            data[3 * width] = .infinity
            data[5 * width + 11] = -.infinity
            let invalid = MLXArray(data).reshaped(3, 2, width).asType(.bfloat16)
            for mask in 0 ... 9 {
                let targets: [Int32] = mask < 8
                    ? [0, 248_076, 12, 0, 33, 11] : [0, 248_076, -1, -1, 33, -1]
                let safe = targets.map { max(0, $0) }
                let positions: [Int32]
                if mask < 8 {
                    positions = (0 ..< 3).map { Int32((mask >> $0) & 1) }
                } else {
                    positions = mask == 8 ? [0, 1, 0] : [0, 0, 0]
                }
                var ids = (0 ..< 3).map { safe[2 * $0] + 1 - positions[$0] }
                if mask == 9 { ids[1] = -1 }
                let logits = mask < 8 ? finite : invalid
                let drafts = MLXArray(ids).reshaped(3, 1)
                guard let result = plan.pick(logits, drafts: drafts, validVocab: 248_077)
                else { return nil }
                let tensors = [result.packet, result.targets, result.tokens, result.position]
                do { try checkedEval(tensors) } catch { return nil }
                for (x, y) in zip(tensors, [ids + targets, targets, safe, positions]) {
                    guard x.dtype == .int32, x.size == y.count, x.asArray(Int32.self) == y
                    else { return nil }
                }
            }
            return plan
        }
    }
}
