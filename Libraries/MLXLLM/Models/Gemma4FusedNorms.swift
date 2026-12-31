// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Gemma 4's norm chains around the feed-forward as two kernels per layer:
// `attentionTail` (post-attention norm, residual add, the sum's norms) and
// `feedforwardTail` (branch post-norms, their sum, post-norm, residual add,
// layer scalar, and the next layer's input norm). Each value is the expression
// MLX's kernels write (`rms_single_row`, N_READS = 4, with the mean form of
// `RMSNormMeanForm.measured`; `T + T`, `T * T`), one thread group per row, so
// the outputs are the unfused ops' bits whatever the row count.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

#if canImport(os)
import os
#endif

enum Gemma4FusedNorms {
    /// Opt in to the M5 decode kernels with `DARKBLOOM_GEMMA4_FUSED_NORMS=1`.
    static func enabled(environment: [String: String]) -> Bool {
        environment["DARKBLOOM_GEMMA4_FUSED_NORMS"] == "1"
    }
    static let enabledByEnvironment = enabled(environment: ProcessInfo.processInfo.environment)
    /// A test or bench's own choice (nil: the environment's).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }
    /// Tests only: observes a model prepare() call before the gate check.
    @TaskLocal static var prepareObserverForTesting: (@Sendable () -> Void)?

    /// GPU families where the kernels were checked against MLX's norm on
    /// real weights (M5). Others keep the unfused ops.
    static let verifiedFamilies: Set<Int> = [17]

    /// Tests only: the mean form the kernels use (nil: the measured one).
    @TaskLocal static var meanFormOverride: RMSNormMeanForm?

    #if canImport(os)
    private static let logger = Logger(subsystem: "darkbloom", category: "Gemma4FusedNorms")
    #else
    private static let logger = LinuxLogger(subsystem: "darkbloom", category: "Gemma4FusedNorms")
    #endif

    /// Whether the kernels may run for rows of `width` in `dtype`: the gate,
    /// width 1...4096 (MLX's looped norm above 4096 is not copied), GPU, a
    /// verified family, a measured mean form, and the default GPU stream
    /// (custom streams keep the unfused ops).
    private static func eligible(width: Int, dtype: DType) -> Bool {
        isEnabled && (1 ... 4096).contains(width)
            && Device.defaultDevice().deviceType == .gpu
            && MLXProcessStreams.isOnDefaultGPUStream
            && verifiedFamilies.contains(AffineQuantizedVectors.family())
            && RMSNormMeanForm.measured(width: width, dtype: dtype) != nil
    }

    /// Whether the kernels cover rows of `width` in `dtype`: `eligible` and
    /// the kernels' own check against the unfused ops (`Readiness`).
    static func supports(width: Int, dtype: DType) -> Bool {
        guard eligible(width: width, dtype: dtype) else { return false }
        return Readiness.shared.ready(width: width, dtype: dtype)
    }

    /// Load-time calibration for rows of `width` in `dtype`: runs
    /// `Readiness`'s kernel check before the first request. Returns false
    /// without computing unless `eligible`, otherwise its result.
    static func warmUp(width: Int, dtype: DType) -> Bool {
        guard eligible(width: width, dtype: dtype) else { return false }
        return Readiness.shared.ready(width: width, dtype: dtype)
    }

    static func meanForm(_ width: Int, _ dtype: DType) -> Int {
        if let meanFormOverride { return meanFormOverride.rawValue }
        guard let form = RMSNormMeanForm.measured(width: width, dtype: dtype) else {
            preconditionFailure("Gemma4FusedNorms: called where `supports` is false")
        }
        return form.rawValue
    }

    /// Each (width, dtype)'s kernels run once on the mean-form calibration rows
    /// and must write the unfused ops' bytes. A Metal error or any difference
    /// keeps the unfused ops for that key, logged once.
    final class Readiness: @unchecked Sendable {
        static let shared = Readiness()

        private struct Key: Hashable {
            let width: Int
            let dtype: DType
        }

        private let lock = NSLock()
        private var results: [Key: Bool] = [:]

        func ready(width: Int, dtype: DType) -> Bool {
            lock.withLock {
                let key = Key(width: width, dtype: dtype)
                if let known = results[key] { return known }
                let failure = Self.check(width: width, dtype: dtype)
                if let failure {
                    Gemma4FusedNorms.logger.error(
                        "gemma4_fused_norms_unavailable width=\(width) dtype=\(String(describing: dtype), privacy: .public) fallback=unfused reason=\(failure, privacy: .public)"
                    )
                }
                results[key] = failure == nil
                return failure == nil
            }
        }

        /// Whether `ready` has stored a result for `(width, dtype)`; does not
        /// compute.
        func hasResult(width: Int, dtype: DType) -> Bool {
            lock.withLock { results[Key(width: width, dtype: dtype)] != nil }
        }

        /// Nil when all six kernels write the unfused ops' bytes on the rows
        /// that separate the two mean forms (and on plain rows), else why not.
        static func check(width: Int, dtype: DType) -> String? {
            do {
                return try withError { error -> String? in
                    let (separating, plain) = RMSNormMeanForm.Calibration.rows(
                        width: width, dtype: dtype, separate: width & (width - 1) != 0)
                    let rows = separating + plain
                    let x = MLXArray(rows.flatMap { $0 }, [rows.count, 1, width]).asType(dtype)
                    let y = MLXArray(rows.reversed().flatMap { $0 }, [rows.count, 1, width])
                        .asType(dtype)
                    return try mismatch(x, y, width: width, dtype: dtype, error: error)
                }
            } catch {
                return "\(error)"
            }
        }

        /// The first kernel output that differs from the unfused ops. With a
        /// zero residual each norm's rounding shows in the sum; with a nonzero
        /// one, and weights and a layer scalar that are exact multiples of 1/16
        /// away from 0 and 1, a contracted multiply-add would show too.
        static func mismatch(
            _ x: MLXArray, _ y: MLXArray, width: Int, dtype: DType, error: ErrorBox? = nil
        ) throws -> String? {
            let eps = RMSNormMeanForm.Calibration.epsilon
            func weight(_ k: Int) -> MLXArray {
                MLXArray((0 ..< width).map { Float(8 + ($0 * k + k) % 25) / 16 }).asType(dtype)
            }
            let (wa, w1, w2, w3, wd, we, wp, wn) = (
                weight(3), weight(5), weight(7), weight(11), weight(13), weight(17), weight(19),
                weight(23)
            )
            let scalar = MLXArray([Float(0.75)]).asType(dtype)
            func same(_ a: MLXArray, _ b: MLXArray) throws -> Bool {
                eval(a, b)
                // An array that failed to evaluate has no data to read.
                try error?.check()
                return a.dtype == b.dtype && a.shape == b.shape
                    && a.asData(access: .copy).data == b.asData(access: .copy).data
            }
            for residual in [MLXArray.zeros(x.shape, dtype: dtype), y] {
                if let found = try mismatch(
                    x, y, residual: residual, weights: (wa, w1, w2, w3, wd, we, wp, wn),
                    scalar: scalar, eps: eps, same: same)
                {
                    return found
                }
            }
            return nil
        }

        private static func mismatch(
            _ x: MLXArray, _ y: MLXArray, residual: MLXArray,
            weights: (
                MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray
            ),
            scalar: MLXArray, eps: Float, same: (MLXArray, MLXArray) throws -> Bool
        ) throws -> String? {
            let (wa, w1, w2, w3, wd, we, wp, wn) = weights
            for norms in [[w1], [w1, w2, w3]] {
                let tail = attentionTail(
                    x, residual: residual, postAttention: wa, sumNorms: norms, eps: eps)
                let sum = residual + MLXFast.rmsNorm(x, weight: wa, eps: eps)
                guard try same(tail.sum, sum) else { return "attentionTail(\(norms.count)) sum" }
                for (norm, w) in zip(tail.norms, norms) {
                    guard try same(norm, MLXFast.rmsNorm(sum, weight: w, eps: eps)) else {
                        return "attentionTail(\(norms.count)) norm"
                    }
                }
            }
            for experts in [true, false] {
                let s =
                    experts
                    ? MLXFast.rmsNorm(x, weight: wd, eps: eps)
                        + MLXFast.rmsNorm(y, weight: we, eps: eps)
                    : x
                let out = (residual + MLXFast.rmsNorm(s, weight: wp, eps: eps)) * scalar
                for next in [true, false] {
                    let tail = feedforwardTail(
                        dense: x, experts: experts ? (y, wd, we) : nil, residual: residual,
                        post: wp, layerScalar: scalar, next: next ? wn : nil, eps: eps)
                    guard try same(tail.out, out) else {
                        return "feedforwardTail(experts: \(experts)) out"
                    }
                    if next, let n = tail.next {
                        guard try same(n, MLXFast.rmsNorm(out, weight: wn, eps: eps)) else {
                            return "feedforwardTail(experts: \(experts)) next"
                        }
                    }
                }
            }
            return nil
        }
    }

    static func threads(_ width: Int) -> Int { 32 * (((width + 3) / 4 + 31) / 32) }

    /// `sum = residual + rmsNorm(attention, postAttention)` and
    /// `rmsNorm(sum, w)` for each `w` in `sumNorms` (one, or three for a
    /// mixture-of-experts layer: dense pre-norm, experts pre-norm, router).
    static func attentionTail(
        _ attention: MLXArray, residual: MLXArray, postAttention: MLXArray,
        sumNorms: [MLXArray], eps: Float
    ) -> (sum: MLXArray, norms: [MLXArray]) {
        precondition(sumNorms.count == 1 || sumNorms.count == 3)
        let width = attention.dim(-1)
        let rows = attention.size / width
        let kernel = sumNorms.count == 3 ? attentionTailThree : attentionTailOne
        let flat = [rows, width]
        let outputs = kernel(
            [
                attention.reshaped(flat), residual.reshaped(flat), postAttention,
            ] + sumNorms + [ResidualRMSNorm.Constants.shared.epsilon(eps)],
            template: [
                ("T", attention.dtype), ("D", width),
                ("MEAN_FORM", meanForm(width, attention.dtype)),
            ],
            grid: (rows * threads(width), 1, 1), threadGroup: (threads(width), 1, 1),
            outputShapes: Array(repeating: flat, count: 1 + sumNorms.count),
            outputDTypes: Array(repeating: attention.dtype, count: 1 + sumNorms.count))
        let shape = attention.shape
        return (outputs[0].reshaped(shape), outputs.dropFirst().map { $0.reshaped(shape) })
    }

    /// The feed-forward's end. With `experts`:
    /// `s = rmsNorm(dense, postDense) + rmsNorm(experts, postExperts)`;
    /// without: `s = dense` (the dense layer's MLP output). Then
    /// `out = (residual + rmsNorm(s, post)) * layerScalar`, and, with `next`,
    /// `rmsNorm(out, next)` (the next layer's input norm or the final norm).
    ///
    /// With `expertWeights` (`[N, K]`, K at most 8), `experts.output` is the
    /// experts' rows before their weighted sum (`[N, K, D]`), and the kernel
    /// forms that sum as `weightedExpertSum` writes it: each product in the
    /// activation dtype, then MLX's small column reduction (`col_reduce_small`:
    /// each row plus zero, then added to the running sum in expert order; with
    /// more than 8 rows its lanes hold several rows, which this does not copy).
    static func feedforwardTail(
        dense: MLXArray, experts: (output: MLXArray, postDense: MLXArray, postExperts: MLXArray)?,
        expertWeights: MLXArray? = nil,
        residual: MLXArray, post: MLXArray, layerScalar: MLXArray, next: MLXArray?, eps: Float
    ) -> (out: MLXArray, next: MLXArray?) {
        let width = dense.dim(-1)
        let rows = dense.size / width
        let flat = [rows, width]
        var inputs = [dense.reshaped(flat)]
        var expertCount = 0
        if let experts {
            if let expertWeights {
                expertCount = expertWeights.dim(-1)
                precondition(expertCount <= 8, "Gemma4FusedNorms: more than 8 expert rows")
                inputs += [
                    experts.output.reshaped(rows, expertCount, width),
                    expertWeights.reshaped(rows, expertCount),
                ]
            } else {
                inputs.append(experts.output.reshaped(flat))
            }
            inputs += [experts.postDense, experts.postExperts]
        }
        inputs += [residual.reshaped(flat), post, layerScalar.reshaped([1])]
        if let next { inputs.append(next) }
        inputs.append(ResidualRMSNorm.Constants.shared.epsilon(eps))
        let kernel: MLXFast.MLXFastKernel
        switch (experts != nil, expertCount > 0, next != nil) {
        case (true, true, true): kernel = feedforwardTailExpertRowsNext
        case (true, true, false): kernel = feedforwardTailExpertRows
        case (true, false, true): kernel = feedforwardTailExpertsNext
        case (true, false, false): kernel = feedforwardTailExperts
        case (false, _, true): kernel = feedforwardTailDenseNext
        case (false, _, false): kernel = feedforwardTailDense
        }
        let count = next == nil ? 1 : 2
        let outputs = kernel(
            inputs,
            template: [
                ("T", dense.dtype), ("D", width), ("MEAN_FORM", meanForm(width, dense.dtype)),
                ("KE", max(1, expertCount)),
            ],
            grid: (rows * threads(width), 1, 1), threadGroup: (threads(width), 1, 1),
            outputShapes: Array(repeating: flat, count: count),
            outputDTypes: Array(repeating: dense.dtype, count: count))
        let shape = dense.shape
        return (outputs[0].reshaped(shape), next == nil ? nil : outputs[1].reshaped(shape))
    }

    // MARK: - Experts' weighted sum

    /// Diagnostic only: `DARKBLOOM_GEMMA4_FUSED_EXPERT_SUM=0` keeps
    /// `weightedExpertSum` before the feed-forward tail.
    static let expertSumEnabledByEnvironment: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_FUSED_EXPERT_SUM"] != "0"
    /// A test or bench's own choice (nil: the environment's).
    @TaskLocal static var expertSumOverride: Bool?
    static var isExpertSumEnabled: Bool {
        isEnabled && (expertSumOverride ?? expertSumEnabledByEnvironment)
    }

    // MARK: - Attention prologue

    /// Diagnostic only: `DARKBLOOM_GEMMA4_FUSED_ATTENTION_PROLOGUE=0` keeps the
    /// unfused q/k/v norms and RoPE.
    static let prologueEnabledByEnvironment: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_FUSED_ATTENTION_PROLOGUE"] != "0"
    /// A test or bench's own choice (nil: the environment's).
    @TaskLocal static var prologueOverride: Bool?
    static var isPrologueEnabled: Bool {
        isEnabled && (prologueOverride ?? prologueEnabledByEnvironment)
    }

    /// A layer's rotation: MLX `rope` over the whole head, non-traditional,
    /// scale 1, from `base` or from `frequencies`, with its measured form.
    struct Rotation {
        let form: RoPEForm
        let usesFrequencies: Bool
        /// `[log2(base)]`, or a placeholder.
        let baseArray: MLXArray
        /// The frequencies, or a placeholder.
        let frequencyArray: MLXArray
    }

    /// A layer's measured rotation per activation dtype.
    final class RotationCache: @unchecked Sendable {
        private let lock = NSLock()
        private var rotations: [DType: Rotation?] = [:]

        /// The rotation for heads of `headDim` in `dtype` where the norm's
        /// mean form and the RoPE form are both measured; nil otherwise.
        /// Callers check `isPrologueEnabled` first.
        func rotation(headDim: Int, base: Float?, frequencies: MLXArray?, dtype: DType)
            -> Rotation?
        {
            // The kernels run only on the GPU (a test may make the CPU the default)
            // and on the process default GPU stream; custom streams keep the unfused ops.
            guard Device.defaultDevice().deviceType == .gpu,
                MLXProcessStreams.isOnDefaultGPUStream,
                verifiedFamilies.contains(AffineQuantizedVectors.family())
            else { return nil }
            if let known = lock.withLock({ rotations[dtype] }) { return known }
            var made: Rotation?
            if (1 ... 4096).contains(headDim),
                RMSNormMeanForm.measured(width: headDim, dtype: dtype) != nil,
                let form = RoPEForm.measured(
                    dimensions: headDim, base: base, frequencies: frequencies, dtype: dtype)
            {
                let baseArray = MLXArray([base.map { log2($0) } ?? 0])
                let frequencyArray = frequencies ?? MLXArray([Float(1)])
                eval(baseArray, frequencyArray)
                made = Rotation(
                    form: form, usesFrequencies: frequencies != nil, baseArray: baseArray,
                    frequencyArray: frequencyArray)
            }
            lock.withLock { rotations[dtype] = made }
            return made
        }
    }

    /// Opt in with `DARKBLOOM_GEMMA4_JOINED_READS=1`: the attention prologue and
    /// the dense MLP's GeGLU read the rows of their joined projection in place.
    /// Its slices aren't contiguous with several rows, so MLX copies them first.
    static let joinedReadsEnabledByEnvironment: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_JOINED_READS"] == "1"
    /// A test or bench's own choice (nil: the environment's).
    @TaskLocal static var joinedReadsOverride: Bool?
    static var readsJoined: Bool {
        isEnabled && (joinedReadsOverride ?? joinedReadsEnabledByEnvironment)
    }

    /// `DARKBLOOM_GEMMA4_FEWER_LAUNCHES_FROM_ROWS`, 1 to 8: the fewest requests in
    /// a step that takes the joined reads, the experts' front and their short down
    /// projection where those are on. Unset or anything else is 1, every step. `2`
    /// leaves a request that writes alone on the launches it had without them: how
    /// often it drafts follows the measured price of a round against a plain step.
    /// A window checked as plain steps (`CBv2MTPPlainStepWindow`) takes them at any
    /// number: where it drafts changes no word.
    static func fewerLaunchesRows(environment: [String: String]) -> Int {
        environment["DARKBLOOM_GEMMA4_FEWER_LAUNCHES_FROM_ROWS"].flatMap(Int.init)
            .flatMap { (1 ... 8).contains($0) ? $0 : nil } ?? 1
    }
    private static let fewerLaunchesRowsByEnvironment = fewerLaunchesRows(
        environment: ProcessInfo.processInfo.environment)
    /// A test or bench's own choice (nil: the environment's).
    @TaskLocal static var fewerLaunchesRowsOverride: Int?
    static func takesFewerLaunches(rows: Int) -> Bool {
        rows >= (fewerLaunchesRowsOverride ?? fewerLaunchesRowsByEnvironment)
            || CBv2MTPPlainStepWindow.active
    }

    /// Gemma 4 attention's prologue in one kernel. For each of the `B * L`
    /// rows (row `b * L + t` sits at position `offsets[b] + t`) and head:
    /// `rope(rmsNorm(q, queryWeight))`, `rope(rmsNorm(k, keyWeight))` and
    /// `rmsNorm(v)` (no weight). Inputs are the projections, `[B, L, heads * D]`;
    /// outputs are `[B, heads, L, D]`, the layout and bits of today's
    /// `RMSNorm`, transpose and `MLXFast.RoPE` (one thread group per head
    /// row, as MLX's norm, so a row's bits do not depend on the batch).
    static func attentionPrologue(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        queryHeads: Int, keyValueHeads: Int, headDim: Int,
        queryWeight: MLXArray, keyWeight: MLXArray, offsets: MLXArray,
        rotation: Rotation, eps: Float
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        attentionPrologue(
            [queries, keys, values], valueHeads: keyValueHeads, queryHeads: queryHeads,
            keyValueHeads: keyValueHeads, headDim: headDim, queryWeight: queryWeight,
            keyWeight: keyWeight, offsets: offsets, rotation: rotation, eps: eps)
    }

    /// `attentionPrologue` of the joined projection `[B, L, (queries | keys |
    /// values)]`; without `hasValues` the keys are the values too.
    static func attentionPrologue(
        joined: MLXArray, hasValues: Bool,
        queryHeads: Int, keyValueHeads: Int, headDim: Int,
        queryWeight: MLXArray, keyWeight: MLXArray, offsets: MLXArray,
        rotation: Rotation, eps: Float
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        let valueHeads = hasValues ? keyValueHeads : 0
        precondition(joined.dim(-1) == (queryHeads + keyValueHeads + valueHeads) * headDim)
        return attentionPrologue(
            [joined], valueHeads: valueHeads, queryHeads: queryHeads,
            keyValueHeads: keyValueHeads, headDim: headDim, queryWeight: queryWeight,
            keyWeight: keyWeight, offsets: offsets, rotation: rotation, eps: eps)
    }

    /// `projections` is the joined array, or queries, keys and values.
    private static func attentionPrologue(
        _ projections: [MLXArray], valueHeads: Int,
        queryHeads: Int, keyValueHeads: Int, headDim: Int,
        queryWeight: MLXArray, keyWeight: MLXArray, offsets: MLXArray,
        rotation: Rotation, eps: Float
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        let (batch, tokens) = (projections[0].dim(0), projections[0].dim(1))
        let dtype = projections[0].dtype
        let threads = threads(headDim)
        let isJoined = projections.count == 1
        let kernel = isJoined ? joinedAttentionPrologueKernel : attentionPrologueKernel
        let outputs = kernel(
            projections + [
                queryWeight, keyWeight, offsets.asType(.int32),
                rotation.baseArray, rotation.frequencyArray,
                ResidualRMSNorm.Constants.shared.epsilon(eps),
            ],
            template: [
                ("T", dtype), ("D", headDim), ("HALF", headDim / 2), ("TPG", threads),
                ("NQ", queryHeads), ("NK", keyValueHeads), ("TOKENS", tokens),
                ("MEAN_FORM", meanForm(headDim, dtype)),
                ("ROPE_FREQS", rotation.usesFrequencies ? 1 : 0),
            ] + (isJoined ? [("NV", valueHeads)] : []) + rotation.form.templates,
            grid: ((queryHeads + 2 * keyValueHeads) * threads, batch * tokens, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [
                [batch, queryHeads, tokens, headDim], [batch, keyValueHeads, tokens, headDim],
                [batch, keyValueHeads, tokens, headDim],
            ],
            outputDTypes: [dtype, dtype, dtype])
        return (outputs[0], outputs[1], outputs[2])
    }

    /// Where a head's row starts: queries, keys and values in arrays of their own.
    private static let separateRows = """
            const device T* src = is_q ? q : (is_k ? k : v);
            const size_t row = (size_t(r) * heads + head) * axis_size;
        """
    /// Side by side in one array; `NV` is 0 where the keys are the values.
    private static let joinedRows = """
            const device T* src = qkv;
            const uint first = is_q ? 0 : (is_k || NV == 0 ? NQ : NQ + NK);
            const size_t row = (size_t(r) * (NQ + NK + NV) + first + head) * axis_size;
        """

    static let attentionPrologueSource = prologueSource(rows: separateRows)
    static let joinedAttentionPrologueSource = prologueSource(rows: joinedRows)

    private static func prologueSource(rows: String) -> String {
        """
        constexpr int N_READS = 4;
        constexpr int SIMD_SIZE = 32;
        const uint slot = threadgroup_position_in_grid.x;
        const uint r = threadgroup_position_in_grid.y;
        const uint lid = thread_position_in_threadgroup.x;
        const uint simd_lane_id = thread_index_in_simdgroup;
        const uint simd_group_id = simdgroup_index_in_threadgroup;
        const uint axis_size = D;
        alignas(16) threadgroup float local_inv_mean[1];
        alignas(16) threadgroup float local_sums[SIMD_SIZE];
        alignas(16) threadgroup T normed[D];
        const uint b = r / TOKENS;
        const uint t = r % TOKENS;
        const bool is_q = slot < NQ;
        const bool is_k = !is_q && slot < NQ + NK;
        const uint head = is_q ? slot : (is_k ? slot - NQ : slot - NQ - NK);
        const uint heads = is_q ? NQ : NK;
        """ + rows + """

            const size_t out_row = ((size_t(b) * heads + head) * TOKENS + t) * axis_size;
            const uint base = lid * N_READS;
            const bool full = base + N_READS <= axis_size;
            float acc = 0;
            float xv[N_READS];
            for (int i = 0; i < N_READS; i++) {
              xv[i] = (full || base + i < axis_size) ? static_cast<float>(src[row + base + i]) : 0;
            }

            """ + squares("xv") + reduce("inv") + """
                  if (is_q || is_k) {
                    const device T* w = is_q ? wq : wk;
                    for (int i = 0; i < N_READS; i++) {
                      if (full || base + i < axis_size) {
                        normed[base + i] = w[base + i] * static_cast<T>(xv[i] * inv);
                      }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    device T* dst = is_q ? qo : ko;
                    const float position = static_cast<float>(t + uint(offsets[b]));
                    for (uint i = lid; i < HALF; i += TPG) {
                      const float x1 = static_cast<float>(normed[i]);
                      const float x2 = static_cast<float>(normed[i + HALF]);
                      \(RoPEForm.rotationSource)
                      dst[out_row + i] = static_cast<T>(rx1);
                      dst[out_row + i + HALF] = static_cast<T>(rx2);
                    }
                  } else {
                    for (int i = 0; i < N_READS; i++) {
                      if (full || base + i < axis_size) {
                        vo[out_row + base + i] = static_cast<T>(xv[i] * inv);
                      }
                    }
                  }
                  threadgroup_clear(lid, TPG, local_inv_mean, local_sums, normed);
                """
    }

    private static let attentionPrologueKernel = MLXFast.metalKernel(
        name: "gemma4_attention_prologue",
        inputNames: [
            "q", "k", "v", "wq", "wk", "offsets", "rope_base", "rope_freqs", "eps",
        ],
        outputNames: ["qo", "ko", "vo"],
        source: attentionPrologueSource, header: ThreadgroupScratch.metalSource)
    private static let joinedAttentionPrologueKernel = MLXFast.metalKernel(
        name: "gemma4_attention_prologue_joined",
        inputNames: ["qkv", "wq", "wk", "offsets", "rope_base", "rope_freqs", "eps"],
        outputNames: ["qo", "ko", "vo"],
        source: joinedAttentionPrologueSource, header: ThreadgroupScratch.metalSource)

    // MARK: - Expert routing

    /// Diagnostic only: `DARKBLOOM_GEMMA4_FUSED_ROUTING=0` keeps the unfused
    /// routing ops.
    static let routingEnabledByEnvironment: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_FUSED_ROUTING"] != "0"
    /// A test or bench's own choice (nil: the environment's).
    @TaskLocal static var routingOverride: Bool?
    static var isRoutingEnabled: Bool {
        isEnabled && (routingOverride ?? routingEnabledByEnvironment)
    }

    /// A router's measured routing: scores in `dtype`, softmax in `form`.
    struct Routing: Equatable {
        let form: SoftmaxForm
        let dtype: DType
    }

    /// The routing for `topK` of `experts` scores in `dtype`, where the
    /// softmax form is measured; nil keeps the unfused ops. Measures on first
    /// use, so callers run it outside any compiled trace.
    static func routing(experts: Int, topK: Int, dtype: DType) -> Routing? {
        guard isRoutingEnabled, (1 ... 1024).contains(experts),
            (1 ... min(128, experts)).contains(topK),
            MLXProcessStreams.isOnDefaultGPUStream,
            let form = SoftmaxForm.measured(axis: topK, dtype: dtype)
        else { return nil }
        return Routing(form: form, dtype: dtype)
    }

    /// Gemma 4's routing after the projection, in one kernel per row: the
    /// `topK` highest scores in the order MLX's `argPartition` leaves them
    /// (its GPU path is a stable merge sort, so the last `topK` of a stable
    /// ascending order, NaN last), `softmax(precise: true)` of those scores,
    /// times `perExpertScale` at those experts. The same indices and bits as
    /// `argPartition`, `takeAlong`, `softmax` and the scale's gather and
    /// product.
    static func route(
        scores: MLXArray, perExpertScale: MLXArray, topK: Int, routing: Routing
    ) -> (indices: MLXArray, weights: MLXArray) {
        let experts = scores.dim(-1)
        let rows = scores.size / experts
        let threads = 32 * ((experts + 31) / 32)
        let shape = Array(scores.shape.dropLast()) + [topK]
        let outputs = routeKernel(
            [scores.reshaped(rows, experts), perExpertScale],
            template: [
                ("T", scores.dtype), ("E", experts), ("AXIS", topK), ("TPG", threads),
                ("SOFTMAX_FORM", routing.form.rawValue),
            ],
            grid: (rows * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, topK], [rows, topK]], outputDTypes: [.uint32, scores.dtype])
        return (outputs[0].reshaped(shape), outputs[1].reshaped(shape))
    }

    static let routeSource = """
        const uint r = threadgroup_position_in_grid.x;
        const uint j = thread_position_in_threadgroup.x;
        const uint simd_lane_id = thread_index_in_simdgroup;
        const uint simd_group_id = simdgroup_index_in_threadgroup;
        alignas(16) threadgroup float vals[E];
        alignas(16) threadgroup uint top_index[AXIS];
        alignas(16) threadgroup float top_value[AXIS];
        alignas(16) threadgroup float local_max[32];
        alignas(16) threadgroup float local_normalizer[32];
        const size_t row = size_t(r) * E;
        for (uint e = j; e < E; e += TPG) { vals[e] = static_cast<float>(scores[row + e]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A stable ascending sort's position: the values before this one
        // (MLX's LessThan: NaN last), then equal values with lower indices.
        for (uint e = j; e < E; e += TPG) {
          const float v = vals[e];
          const bool vn = metal::isnan(v);
          uint rank = 0;
          for (uint i = 0; i < E; i++) {
            const float u = vals[i];
            const bool un = metal::isnan(u);
            const bool before = (un | vn) ? (!un & vn) : (u < v);
            const bool after = (un | vn) ? (!vn & un) : (v < u);
            rank += (before || (!after && i < e)) ? 1u : 0u;
          }
          if (rank >= E - AXIS) {
            top_index[rank - (E - AXIS)] = e;
            top_value[rank - (E - AXIS)] = v;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #define softmax_load(p) top_value[(p)]
        #define softmax_store(p, value) \
          weights[size_t(r) * AXIS + (p)] = static_cast<T>(value) * scale[top_index[(p)]]
        \(SoftmaxForm.rowSource)
        #undef softmax_load
        #undef softmax_store
        for (uint p = j; p < AXIS; p += TPG) { indices[size_t(r) * AXIS + p] = top_index[p]; }
        threadgroup_clear(j, TPG, vals, top_index, top_value, local_max, local_normalizer);
        """

    private static let routeKernel = MLXFast.metalKernel(
        name: "gemma4_route",
        inputNames: ["scores", "scale"],
        outputNames: ["indices", "weights"],
        source: routeSource, header: ThreadgroupScratch.metalSource)

    // MARK: - Kernels

    // rms_single_row's prologue.
    static let prologue = """
        constexpr int N_READS = 4;
        constexpr int SIMD_SIZE = 32;
        const uint gid = threadgroup_position_in_grid.x;
        const uint lid = thread_position_in_threadgroup.x;
        const uint simd_lane_id = thread_index_in_simdgroup;
        const uint simd_group_id = simdgroup_index_in_threadgroup;
        const uint axis_size = D;
        alignas(16) threadgroup float local_inv_mean[1];
        alignas(16) threadgroup float local_sums[SIMD_SIZE];
        const size_t row = gid * size_t(axis_size);
        const uint base = lid * N_READS;
        const bool full = base + N_READS <= axis_size;
        float acc = 0;

        """

    // Zeroes the prologue's threadgroup arrays after their last use.
    static let epilogue = """
          threadgroup_clear(lid, threads_per_threadgroup.x, local_inv_mean, local_sums);

        """

    static func reduce(_ into: String) -> String {
        """
          acc = simd_sum(acc);
          if (simd_group_id == 0) { local_sums[simd_lane_id] = 0; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd_lane_id == 0) { local_sums[simd_group_id] = acc; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd_group_id == 0) {
            acc = simd_sum(local_sums[simd_lane_id]);
            if (simd_lane_id == 0) {
              local_inv_mean[0] = \(RMSNormMeanForm.inverseMeanExpression);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float \(into) = local_inv_mean[0];
          // Every thread has read the mean before the next reduction reuses it.
          threadgroup_barrier(mem_flags::mem_threadgroup);

        """
    }

    // Sum of squares of `values` (zero past the row's end).
    static func squares(_ values: String) -> String {
        """
          acc = 0;
          for (int i = 0; i < N_READS; i++) { acc += \(values)[i] * \(values)[i]; }

        """
    }

    // `name`'s row as floats, zero past its end.
    private static func load(_ name: String, into: String) -> String {
        """
          float \(into)[N_READS];
          for (int i = 0; i < N_READS; i++) {
            \(into)[i] = (full || base + i < axis_size) ? static_cast<float>(\(name)[row + base + i]) : 0;
          }

        """
    }

    static func attentionTailSource(norms: Int) -> String {
        let names = norms == 3 ? ["n1", "n2", "n3"] : ["n1"]
        let weights = norms == 3 ? ["w1", "w2", "w3"] : ["w1"]
        let writes = zip(names, weights).map { n, w in
            "      \(n)[row + base + i] = \(w)[base + i] * static_cast<T>(hv[i] * inv_h);"
        }.joined(separator: "\n")
        return prologue + load("attn", into: "av") + squares("av") + reduce("inv_a") + """
              float hv[N_READS];
              for (int i = 0; i < N_READS; i++) {
                if (full || base + i < axis_size) {
                  const T post = wpa[base + i] * static_cast<T>(av[i] * inv_a);
                  const T sum = res[row + base + i] + post;
                  h[row + base + i] = sum;
                  hv[i] = sum;
                } else {
                  hv[i] = 0;
                }
              }

            """ + squares("hv") + reduce("inv_h") + """
                  for (int i = 0; i < N_READS; i++) {
                    if (full || base + i < axis_size) {
                \(writes)
                    }
                  }

                """ + epilogue
    }

    // The experts' weighted sum as `weightedExpertSum` writes it.
    private static let expertRowsSum = """
          float ev[N_READS];
          for (int i = 0; i < N_READS; i++) {
            if (full || base + i < axis_size) {
              T acc = T(0);
              for (int j = 0; j < KE; j++) {
                const T product = rows[(size_t(gid) * KE + j) * axis_size + base + i] * rw[size_t(gid) * KE + j];
                const T lane = product + T(0);
                acc = j == 0 ? lane : static_cast<T>(lane + acc);
              }
              ev[i] = acc;
            } else {
              ev[i] = 0;
            }
          }

        """

    static func feedforwardTailSource(experts: Bool, next: Bool, rows: Bool = false)
        -> String
    {
        var s = prologue + load("dense", into: "dv")
        if experts {
            s +=
                squares("dv") + reduce("inv_d") + """
                      T dn[N_READS];
                      for (int i = 0; i < N_READS; i++) {
                        dn[i] = (full || base + i < axis_size) ? wd[base + i] * static_cast<T>(dv[i] * inv_d) : T(0);
                      }

                    """ + (rows ? expertRowsSum : load("experts", into: "ev")) + squares("ev")
                + reduce("inv_e") + """
                      float sv[N_READS];
                      for (int i = 0; i < N_READS; i++) {
                        if (full || base + i < axis_size) {
                          const T en = we[base + i] * static_cast<T>(ev[i] * inv_e);
                          const T sum = dn[i] + en;
                          sv[i] = sum;
                        } else {
                          sv[i] = 0;
                        }
                      }

                    """
        } else {
            s += """
                  float sv[N_READS];
                  for (int i = 0; i < N_READS; i++) { sv[i] = dv[i]; }

                """
        }
        s +=
            squares("sv") + reduce("inv_s") + """
                  float ov[N_READS];
                  for (int i = 0; i < N_READS; i++) {
                    if (full || base + i < axis_size) {
                      const T post = wp[base + i] * static_cast<T>(sv[i] * inv_s);
                      const T sum = res[row + base + i] + post;
                      const T scaled = sum * ls[0];
                      out[row + base + i] = scaled;
                      ov[i] = scaled;
                    } else {
                      ov[i] = 0;
                    }
                  }

                """
        if next {
            s +=
                squares("ov") + reduce("inv_o") + """
                      for (int i = 0; i < N_READS; i++) {
                        if (full || base + i < axis_size) {
                          nn[row + base + i] = wn[base + i] * static_cast<T>(ov[i] * inv_o);
                        }
                      }

                    """
        }
        return s + epilogue
    }

    private static let attentionTailThree = MLXFast.metalKernel(
        name: "gemma4_attention_tail_moe",
        inputNames: ["attn", "res", "wpa", "w1", "w2", "w3", "eps"],
        outputNames: ["h", "n1", "n2", "n3"], source: attentionTailSource(norms: 3),
        header: ThreadgroupScratch.metalSource)
    private static let attentionTailOne = MLXFast.metalKernel(
        name: "gemma4_attention_tail_dense",
        inputNames: ["attn", "res", "wpa", "w1", "eps"],
        outputNames: ["h", "n1"], source: attentionTailSource(norms: 1),
        header: ThreadgroupScratch.metalSource)

    private static func feedforwardTailKernel(experts: Bool, next: Bool, rows: Bool = false)
        -> MLXFast.MLXFastKernel
    {
        var inputs = ["dense"]
        if experts { inputs += (rows ? ["rows", "rw"] : ["experts"]) + ["wd", "we"] }
        inputs += ["res", "wp", "ls"]
        if next { inputs.append("wn") }
        inputs.append("eps")
        return MLXFast.metalKernel(
            name:
                "gemma4_feedforward_tail_\(experts ? (rows ? "moe_rows" : "moe") : "dense")\(next ? "_next" : "")",
            inputNames: inputs, outputNames: next ? ["out", "nn"] : ["out"],
            source: feedforwardTailSource(experts: experts, next: next, rows: rows),
            header: ThreadgroupScratch.metalSource)
    }
    private static let feedforwardTailExpertRowsNext = feedforwardTailKernel(
        experts: true, next: true, rows: true)
    private static let feedforwardTailExpertRows = feedforwardTailKernel(
        experts: true, next: false, rows: true)
    private static let feedforwardTailExpertsNext = feedforwardTailKernel(experts: true, next: true)
    private static let feedforwardTailExperts = feedforwardTailKernel(experts: true, next: false)
    private static let feedforwardTailDenseNext = feedforwardTailKernel(experts: false, next: true)
    private static let feedforwardTailDense = feedforwardTailKernel(experts: false, next: false)
}
