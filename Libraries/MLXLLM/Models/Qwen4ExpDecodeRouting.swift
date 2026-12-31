// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Qwen4 MoE blocks at the Qwen 3.6 A3B router geometry (E256/K8, normalized,
/// hidden 2048: the Qwen4 35B-A3B) finalize BF16 probability rows with the
/// A3B row-owned top-8 kernel (`qwen35A3BRowOwnedRoute`) for 1...16 rows:
/// decode, batched decode and MTP verify columns. One launch replaces
/// `argPartition`, the slice, `takeAlong`, the sum and the divide, with the
/// stock route's ids, order and BF16 scores (`Qwen35A3BConstructionTests`,
/// `Qwen4DecodeMoEGDNTests`). Qwen4 has no A3B artifact contract, so the
/// closure checks the dtype itself; other dtypes, wider prefill windows and
/// other geometries (Flash-Next E512/K10) keep the stock ops.
/// Diagnostic only: `DARKBLOOM_QWEN4_ROW_OWNED_ROUTER=0` keeps the stock ops.
enum Qwen4ExpRowOwnedRouter {
    static let flag = "DARKBLOOM_QWEN4_ROW_OWNED_ROUTER"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }
}

func qwen4ExpRouterFinalizer(
    hidden: Int, experts: Int, topK: Int, normalize: Bool, rowOwned: Bool? = nil
) -> Qwen35A3BRouterFinalizer {
    let stock: Qwen35A3BRouterFinalizer = { probabilities in
        qwen35A3BStockRoute(probabilities, topK: topK, normalize: normalize)
    }
    guard rowOwned ?? Qwen4ExpRowOwnedRouter.enabled(),
        hidden == 2_048, experts == 256, topK == 8, normalize
    else { return stock }
    return { probabilities in
        let rows = probabilities.size / 256
        if rows >= 1, rows <= 16, probabilities.dtype == .bfloat16,
            probabilities.dim(-1) == 256
        {
            return qwen35A3BRowOwnedRoute(probabilities, rows: rows)
        }
        return stock(probabilities)
    }
}

/// Qwen4 sparse MoE blocks replay one `compile` trace per decode / short
/// verify width (`Qwen35SparseMoeBlock.qwen4CompiledDecodeEligible`).
/// Diagnostic only: `DARKBLOOM_QWEN4_COMPILED_MOE=0` builds the graph
/// node by node each call (the same values).
enum Qwen4ExpCompiledMoE {
    static let flag = "DARKBLOOM_QWEN4_COMPILED_MOE"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        guard MLXHardwareInfo.isCompiledDecodeSupported else { return false }
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    static let enabledByEnvironment = enabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }
}

/// The E256/K8 router's precise softmax and the row-owned top-8 finalizer in
/// one launch for 1...16 BF16 logit rows, and for wider prompt-window rows
/// under `DARKBLOOM_QWEN4_ROUTER_PREFILL=1`. The softmax is MLX's
/// `block_softmax_precise` for a 256-wide row (64 threads, four values a
/// lane in float, `fast::exp`, two SIMD reductions, `T(e * (1 / sum))`),
/// written to threadgroup memory at the activation dtype; the selection
/// then takes the 8 largest probabilities (ties to the larger expert id,
/// MLX argPartition's stable order) and the BF16 denominator and scores of
/// `qwen35A3BRowOwnedRoute`. Two launches become one, the same ids, order
/// and scores. Diagnostic only: `DARKBLOOM_QWEN4_FUSED_ROUTER=0`.
enum Qwen4ExpFusedRouter {
    static let flag = "DARKBLOOM_QWEN4_FUSED_ROUTER"
    static let prefillFlag = "DARKBLOOM_QWEN4_ROUTER_PREFILL"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    /// Exact-`1` opt-in for prompt-window rows wider than the 16-row lane.
    static func prefillEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[prefillFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return raw == "1"
    }

    static let enabledByEnvironment = enabled()
    static let prefillEnabledByEnvironment = prefillEnabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    @TaskLocal static var prefillOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }
    static var isPrefillEnabled: Bool { prefillOverride ?? prefillEnabledByEnvironment }

    private static let prefillLock = NSLock()
    nonisolated(unsafe) private static var prefillCalls = 0

    /// Prompt-window launches taken by `apply` (test witness).
    static func prefillCallCount() -> Int { prefillLock.withLock { prefillCalls } }
    static func resetPrefillCallCount() { prefillLock.withLock { prefillCalls = 0 } }

    /// `(ids, scores)` `[..., 8]` from router logits `[..., 256]`; nil where
    /// not covered.
    static func apply(_ logits: MLXArray) -> (expertIDs: MLXArray, routeScores: MLXArray)? {
        guard isEnabled, logits.dtype == .bfloat16, logits.ndim >= 1, logits.dim(-1) == 256
        else { return nil }
        let rows = logits.size / 256
        // Wide rows are single-request prompt windows only; batched/cohort
        // shapes stay on the parent path.
        let prefill = rows > 16 && isPrefillEnabled && logits.ndim == 3 && logits.dim(0) == 1
        guard rows >= 1, rows <= 16 || prefill else { return nil }
        if prefill { prefillLock.withLock { prefillCalls += 1 } }
        let outputs = kernel(
            [logits],
            grid: (rows * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[rows, 8], [rows, 8]],
            outputDTypes: [.uint32, .bfloat16])
        guard outputs.count == 2 else { return nil }
        let shape = Array(logits.shape.dropLast()) + [8]
        return (outputs[0].reshaped(shape), outputs[1].reshaped(shape))
    }

    /// Prompt-window rows (`rows > 16`) only; nil outside the opt-in or the
    /// A3B router lane.
    static func applyPrefill(_ logits: MLXArray) -> (expertIDs: MLXArray, routeScores: MLXArray)? {
        guard isEnabled, isPrefillEnabled, logits.dtype == .bfloat16, logits.ndim == 3,
            logits.dim(0) == 1, logits.dim(-1) == 256, logits.size / 256 > 16
        else { return nil }
        return apply(logits)
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_a3b_softmax_top8_bf16_exact",
        inputNames: ["logits"],
        outputNames: ["expert_ids", "route_scores"],
        source: source, header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true)

    static let source = """
        constexpr int N = 256;
        constexpr int N_READS = 4;
        constexpr int TOPK = 8;
        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        alignas(16) threadgroup float local_max[32];
        alignas(16) threadgroup float local_normalizer[32];
        alignas(16) threadgroup float probs[N];

        // block_softmax_precise (AccT = float), axis 256, 64 threads.
        float ld[N_READS];
        const device bfloat* in = logits + size_t(row) * N + lid * N_READS;
        for (int i = 0; i < N_READS; i++) {
          ld[i] = float(in[i]);
        }
        if (simd_gid == 0) {
          local_max[lane] = -metal::numeric_limits<float>::infinity();
          local_normalizer[lane] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float maxval = -metal::numeric_limits<float>::max();
        for (int i = 0; i < N_READS; i++) {
          maxval = (maxval < ld[i]) ? ld[i] : maxval;
        }
        maxval = simd_max(maxval);
        if (lane == 0) {
          local_max[simd_gid] = maxval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0) {
          maxval = simd_max(local_max[lane]);
          if (lane == 0) {
            local_max[0] = maxval;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxval = local_max[0];
        float normalizer = 0;
        for (int i = 0; i < N_READS; i++) {
          float exp_x = metal::fast::exp(ld[i] - maxval);
          ld[i] = exp_x;
          normalizer += exp_x;
        }
        normalizer = simd_sum(normalizer);
        if (lane == 0) {
          local_normalizer[simd_gid] = normalizer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0) {
          normalizer = simd_sum(local_normalizer[lane]);
          if (lane == 0) {
            local_normalizer[0] = normalizer;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        normalizer = 1 / local_normalizer[0];
        for (int i = 0; i < N_READS; i++) {
          probs[lid * N_READS + i] = float(bfloat(ld[i] * normalizer));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Top-8 by (probability desc, expert id desc), one SIMD group.
        if (simd_gid == 0) {
          float cand[8];
          _Pragma("unroll")
          for (int j = 0; j < 8; ++j) {
            cand[j] = probs[j * 32 + int(lane)];
          }
          float merged_probabilities[TOPK];
          int merged_indices[TOPK];
          _Pragma("unroll")
          for (int rank = 0; rank < TOPK; ++rank) {
            float best = -INFINITY;
            int best_index = -1;
            _Pragma("unroll")
            for (int j = 0; j < 8; ++j) {
              int index = j * 32 + int(lane);
              if (cand[j] > best || (cand[j] == best && index > best_index)) {
                best = cand[j];
                best_index = index;
              }
            }
            float winner_probability = simd_max(best);
            float winner_index_value = simd_max(
                best == winner_probability ? float(best_index) : -1.0f);
            int winner_index = int(winner_index_value);
            merged_probabilities[rank] = winner_probability;
            merged_indices[rank] = winner_index;
            if (best_index == winner_index) {
              _Pragma("unroll")
              for (int j = 0; j < 8; ++j) {
                if (j * 32 + int(lane) == winner_index) { cand[j] = -INFINITY; }
              }
            }
          }
          if (lane == 0) {
            bfloat rounded_denominator = bfloat(0.0f);
            _Pragma("unroll")
            for (int output = 0; output < TOPK; ++output) {
              rounded_denominator = bfloat(
                  float(rounded_denominator) + merged_probabilities[TOPK - 1 - output]);
            }
            _Pragma("unroll")
            for (int output = 0; output < TOPK; ++output) {
              int source = TOPK - 1 - output;
              int destination = int(row) * TOPK + output;
              expert_ids[destination] = uint(merged_indices[source]);
              route_scores[destination] = bfloat(
                  merged_probabilities[source] / float(rounded_denominator));
            }
          }
        }
        threadgroup_clear(lid, uint(N / N_READS), local_max, local_normalizer, probs);
        """
}

/// Prompt-window router at the A3B E256/K8 geometry: the fused exact launch
/// when the opt-in covers the rows, else the parent precise softmax and stock
/// top-8 route.
enum Qwen4ExpPrefillRouter {
    static func route(_ logits: MLXArray) -> (expertIDs: MLXArray, routeScores: MLXArray) {
        if let fused = Qwen4ExpFusedRouter.applyPrefill(logits) {
            return (fused.expertIDs, fused.routeScores)
        }
        let probabilities = MLX.softmax(logits, axis: -1, precise: true)
        return qwen35A3BStockRoute(probabilities, topK: 8, normalize: true)
    }
}

/// The unquantized BF16 router projection `x @ W^T` of one request's 1...16
/// token rows with one SIMD group per (expert, row) instead of MLX's four
/// experts per SIMD group. Each SIMD group runs MLX's one-row `gemv` arithmetic
/// for its row (`gemv_bfloat16_bm4_bn1_sm1_sn32_tm4_tn4`: lane l takes four
/// consecutive inputs of every 128-wide block, `result += T(w) * float(x)`
/// in block order, then the `simd_shuffle_down` tree), so every logit keeps
/// its bits while the weight read spreads over 4x the SIMD groups. A window's
/// rows of one expert are adjacent, so the expert's weight row is fetched
/// once. Diagnostic only: `DARKBLOOM_QWEN4_ROUTER_GEMV=0`.
enum Qwen4ExpRouterGEMV {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ROUTER_GEMV"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Exact multirow router rows (several requests' decode rows `[B, 1, K]`
    /// or cohort verify windows `[B, S, K]`, at most 16 vectors) take this
    /// launch as one request's rows: every vector keeps its one-row GEMV bits
    /// (the bits one request's decode gets here), with each expert's weight
    /// row read once for all vectors instead of one gathered GEMV slice per
    /// vector. `DARKBLOOM_QWEN4_MULTIROW_ROUTER_GEMV=0` keeps the gathered GEMV.
    static let multirowByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_ROUTER_GEMV"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var multirowOverride: Bool?

    /// `linear(x)` for exact multirow `x [B, S, K]` as `[B, S, N]`, or nil.
    static func applyRows(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard multirowOverride ?? multirowByEnvironment, x.ndim == 3 else { return nil }
        let vectors = x.dim(0) * x.dim(1)
        guard vectors <= 16 else { return nil }
        return apply(linear, x.reshaped(1, vectors, x.dim(2)))?
            .reshaped(x.dim(0), x.dim(1), -1)
    }

    static let multiTokenFlag = "MLXFAST_QWEN4_ROUTER_MT"

    /// `DARKBLOOM_QWEN4_ROUTER_PREFETCH`: on (`1`, `true`, `yes`, `on`, trimmed,
    /// case-insensitive) the exact multi-token router launch
    /// (`qwen4_router_gemv_mt`, rows 1...8 of a `qwen4_moe` F32/BF16/F16
    /// 2048 -> 256 router bank) prefetches the next block's weight `vec4` while
    /// the current block's four sequential adds run. Loads and addresses only:
    /// the four `result[r] += wv[j] * float(xv[j])` statements, their order and
    /// the shuffle-down tree are unchanged, so every logit keeps its bits.
    /// K is never split (partial sums from zero change rounding). Unset or any
    /// other value keeps the parent kernel. A load-time probe compares the
    /// prefetch kernel with the parent multi-token kernel and one-row kernel
    /// bit for bit for rows 1...8 and falls back to the parent on any mismatch.
    public static let prefetchKey = "DARKBLOOM_QWEN4_ROUTER_PREFETCH"

    static func prefetchEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot)
        -> Bool
    {
        let raw = environment[prefetchKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    static let prefetchEnabledByEnvironment: Bool = prefetchEnabled()

    /// Tests only: true forces the prefetch launch where its shape guard
    /// holds, false keeps the parent (nil: environment and load-time verdicts).
    @TaskLocal static var prefetchOverride: Bool?
    /// Tests only: every load-time prefetch self-check reports a mismatch.
    @TaskLocal static var failPrefetchSelfCheckForTesting = false
    static let multiTokenEnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[multiTokenFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal static var multiTokenOverride: Bool?
    /// Rows the load-time check covers; wider calls keep `kernel`.
    static let multiTokenMaxRows = max(8, Qwen4ExpMultirow.largerWindows.max() ?? 0)
    private static let multiTokenLock = NSLock()
    private struct MultiTokenKey: Hashable {
        let dtype: DType
        let inputs: Int
        let outputs: Int
    }
    private struct LaunchKey: Hashable {
        let multiToken: Bool
        let dtype: DType
        let inputs: Int
        let outputs: Int
        let rows: Int
    }
    /// Set by `preCheck` per `(dtype, K, N)` when every checked row count matched bit for bit.
    nonisolated(unsafe) private static var multiTokenVerifiedShapes: [MultiTokenKey: Bool] = [:]
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] =
        [:]
    /// Prefetch kernel verdicts keyed like `multiTokenVerifiedShapes`, and the
    /// `qwen4_moe` router banks its load-time check registered.
    nonisolated(unsafe) private static var prefetchVerifiedShapes: [MultiTokenKey: Bool] = [:]
    nonisolated(unsafe) private static var prefetchAllowedBanks: Set<ObjectIdentifier> = []
    private struct PrefetchLaunchKey: Hashable {
        let dtype: DType
        let inputs: Int
        let outputs: Int
        let rows: Int
    }
    nonisolated(unsafe) private static var prefetchLaunchCache:
        [PrefetchLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    /// Tests only: forget the prefetch verdicts, allowed banks and launches.
    static func resetRouterPrefetchForTesting() {
        multiTokenLock.withLock {
            prefetchVerifiedShapes.removeAll()
            prefetchAllowedBanks.removeAll()
            prefetchLaunchCache.removeAll()
        }
    }

    /// Whether the prefetch launch serves this call: the switch on, a
    /// `qwen4_moe` 2048 -> 256 router bank registered by the load-time check
    /// with a passing verdict for its dtype shape, rows 1...8.
    static func prefetchWanted(
        weight: MLXArray, rows: Int, dtype: DType, inputs: Int, outputs: Int
    ) -> Bool {
        guard rows >= 1, rows <= multiTokenMaxRows, inputs == 2048, outputs == 256,
            weight.ndim == 2, weight.dim(0) == outputs, weight.dim(1) == inputs,
            [.bfloat16, .float16, .float32].contains(weight.dtype), dtype == weight.dtype
        else { return false }
        if let prefetchOverride { return prefetchOverride }
        guard prefetchEnabledByEnvironment else { return false }
        let key = MultiTokenKey(dtype: dtype, inputs: inputs, outputs: outputs)
        return multiTokenLock.withLock {
            prefetchAllowedBanks.contains(ObjectIdentifier(weight))
                && prefetchVerifiedShapes[key] == true
        }
    }

    static func prefetchVerified(dtype: DType, inputs: Int, outputs: Int) -> Bool? {
        let key = MultiTokenKey(dtype: dtype, inputs: inputs, outputs: outputs)
        return multiTokenLock.withLock { prefetchVerifiedShapes[key] }
    }

    private static func isMultiTokenEnabled(dtype: DType, inputs: Int, outputs: Int) -> Bool {
        if let multiTokenOverride { return multiTokenOverride }
        guard multiTokenEnabledByEnvironment else { return false }
        let key = MultiTokenKey(dtype: dtype, inputs: inputs, outputs: outputs)
        return multiTokenLock.withLock { multiTokenVerifiedShapes[key] == true }
    }

    /// `linear(x)` for `x [1, S, K]` (each row as its own one-row call), or
    /// nil where MLX's one-row kernel is not the `bm4/tm4/tn4` gemv.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard isEnabled, ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
            linear.bias == nil, Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let weight = linear.weight
        guard weight.ndim == 2, [.bfloat16, .float16, .float32].contains(weight.dtype),
            x.dtype == weight.dtype, x.ndim == 3, x.dim(0) == 1, (1 ... 16).contains(x.dim(1)),
            x.dim(2) == weight.dim(1)
        else { return nil }
        let outputs = weight.dim(0)
        let inputs = weight.dim(1)
        // MLX's choice for M = 1: bm 4 (out < 4096), K > 64, K < 16 x out;
        // whole 128-wide blocks and whole 16-row tiles (no tail adjustment).
        guard outputs % 16 == 0, outputs < 4096, inputs % 128 == 0, inputs > 64,
            inputs < 16 * outputs
        else { return nil }
        let rows = x.dim(1)
        if bf12Enabled, rows <= 4, outputs == 256, inputs == 2048, x.dtype == .bfloat16,
            let y = applyBF12(weight, x, x, rows: rows)
        {
            return y
        }
        if prefetchWanted(
            weight: weight, rows: rows, dtype: x.dtype, inputs: inputs, outputs: outputs)
        {
            let pkey = PrefetchLaunchKey(
                dtype: x.dtype, inputs: inputs, outputs: outputs, rows: rows)
            let launch = multiTokenLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
                if let cached = prefetchLaunchCache[pkey] { return cached }
                let built = prefetchKernel.prepare(
                    template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                    grid: (32, outputs, 1), threadGroup: (32, 2, 1),
                    outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype])
                if prefetchLaunchCache.count < 64 { prefetchLaunchCache[pkey] = built }
                return built
            }
            Qwen4ExpRouterPrefetchInvocation.record()
            return launch([x, weight]).first
        }
        let useMT =
            rows <= multiTokenMaxRows
            && isMultiTokenEnabled(dtype: x.dtype, inputs: inputs, outputs: outputs)
        let lkey = LaunchKey(
            multiToken: useMT, dtype: x.dtype, inputs: inputs, outputs: outputs, rows: rows)
        let launch = multiTokenLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = launchCache[lkey] { return cached }
            let built: MLXFast.MLXFastKernel.Launch
            if useMT {
                built = multiTokenKernel.prepare(
                    template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                    grid: (32, outputs, 1), threadGroup: (32, 2, 1),
                    outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype])
            } else {
                built = kernel.prepare(
                    template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                    grid: (32, outputs * rows, 1), threadGroup: (32, 4, 1),
                    outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype])
            }
            if launchCache.count < 64 { launchCache[lkey] = built }
            return built
        }
        return launch([x, weight]).first
    }

    /// Load-time bit-exact check of `multiTokenKernel` against `kernel` for
    /// every row count up to `multiTokenMaxRows` on `linear`. Unchecked, or
    /// any mismatch, keeps `kernel`.
    static func preCheck(_ linear: Linear) -> (checked: Int, failed: Int) {
        guard isEnabled, multiTokenEnabledByEnvironment,
            ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
            linear.bias == nil, Device.defaultDevice().deviceType == .gpu
        else { return (0, 0) }
        let weight = linear.weight
        guard weight.ndim == 2, [.bfloat16, .float16, .float32].contains(weight.dtype) else {
            return (0, 0)
        }
        let outputs = weight.dim(0)
        let inputs = weight.dim(1)
        guard outputs % 16 == 0, outputs < 4096, inputs % 128 == 0, inputs > 64,
            inputs < 16 * outputs
        else { return (0, 0) }
        let key = MultiTokenKey(dtype: weight.dtype, inputs: inputs, outputs: outputs)
        if multiTokenLock.withLock({ multiTokenVerifiedShapes[key] != nil }) {
            return (0, 0)
        }
        var checked = 0
        var failed = 0
        for rows in 1 ... multiTokenMaxRows {
            let x =
                (MLXRandom.normal([1, rows, inputs], key: MLXRandom.key(UInt64(9_100 + rows)))
                * Float(0.5)).asType(weight.dtype)
            checked += 1
            let ok =
                (try? withError { fault -> Bool in
                    let got = multiTokenKernel(
                        [x, weight],
                        template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                        grid: (32, outputs, 1), threadGroup: (32, 2, 1),
                        outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype]
                    ).first
                    let want = kernel(
                        [x, weight],
                        template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                        grid: (32, outputs * rows, 1), threadGroup: (32, 4, 1),
                        outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype]
                    ).first
                    try fault.check()
                    guard let got, let want else { return false }
                    try checkedEval(got, want)
                    let bits: DType = weight.dtype.size == 2 ? .uint16 : .uint32
                    let a = got.view(dtype: bits)
                    let b = want.view(dtype: bits)
                    try fault.check()
                    return Qwen4ExpPrefillMoE.sameBits(a, b)
                }) ?? false
            if !ok { failed += 1 }
        }
        multiTokenLock.withLock { multiTokenVerifiedShapes[key] = (failed == 0) }
        return (checked, failed)
    }

    /// Load-time bit-exact check of the router prefetch kernel against the
    /// parent multi-token kernel and the one-row kernel for rows 1...8 on the
    /// given router banks; registers each verified-shape `qwen4_moe` bank for
    /// dispatch. Unchecked, disabled or any mismatch keeps the parent route.
    static func preCheckRouterPrefetch(gates: [Linear]) -> (checked: Int, failed: Int) {
        guard prefetchEnabledByEnvironment || prefetchOverride == true,
            isEnabled, Device.defaultDevice().deviceType == .gpu
        else { return (0, 0) }
        var probes: [(gate: Linear, weight: MLXArray, outputs: Int, inputs: Int)] = []
        var allBanks: [(weight: MLXArray, key: MultiTokenKey)] = []
        var seen = Set<MultiTokenKey>()
        for (index, gate) in gates.enumerated() {
            guard ObjectIdentifier(type(of: gate)) == ObjectIdentifier(Linear.self),
                gate.bias == nil
            else { continue }
            let weight = gate.weight
            guard weight.ndim == 2, [.bfloat16, .float16, .float32].contains(weight.dtype) else {
                continue
            }
            let outputs = weight.dim(0)
            let inputs = weight.dim(1)
            guard outputs == 256, inputs == 2048 else { continue }
            let key = MultiTokenKey(dtype: weight.dtype, inputs: inputs, outputs: outputs)
            allBanks.append((weight, key))
            if index == 0 || index == gates.count / 2 || index == gates.count - 1,
                seen.insert(key).inserted
            {
                probes.append((gate, weight, outputs, inputs))
            }
        }
        var checked = 0
        var failed = 0
        var verdicts: [MultiTokenKey: Bool] = [:]
        for probe in probes {
            let key = MultiTokenKey(
                dtype: probe.weight.dtype, inputs: probe.inputs, outputs: probe.outputs)
            var shapeOK = true
            for rows in 1 ... multiTokenMaxRows {
                let x =
                    (MLXRandom.normal(
                        [1, rows, probe.inputs], key: MLXRandom.key(UInt64(9_300 + rows)))
                    * Float(0.5)).asType(probe.weight.dtype)
                checked += 1
                let ok =
                    !failPrefetchSelfCheckForTesting
                    && ((try? withError { fault -> Bool in
                        let template: [(String, any KernelTemplateArg)] = [
                            ("T", x.dtype), ("K", probe.inputs), ("N", probe.outputs), ("R", rows),
                        ]
                        let got = prefetchKernel(
                            [x, probe.weight], template: template, grid: (32, probe.outputs, 1),
                            threadGroup: (32, 2, 1), outputShapes: [[1, rows, probe.outputs]],
                            outputDTypes: [x.dtype]
                        ).first
                        let wantMT = multiTokenKernel(
                            [x, probe.weight], template: template, grid: (32, probe.outputs, 1),
                            threadGroup: (32, 2, 1), outputShapes: [[1, rows, probe.outputs]],
                            outputDTypes: [x.dtype]
                        ).first
                        let wantSG = kernel(
                            [x, probe.weight], template: template,
                            grid: (32, probe.outputs * rows, 1), threadGroup: (32, 4, 1),
                            outputShapes: [[1, rows, probe.outputs]], outputDTypes: [x.dtype]
                        ).first
                        try fault.check()
                        guard let got, let wantMT, let wantSG else { return false }
                        try checkedEval(got, wantMT, wantSG)
                        let bits: DType = x.dtype.size == 2 ? .uint16 : .uint32
                        let sameMT = Qwen4ExpPrefillMoE.sameBits(
                            got.view(dtype: bits), wantMT.view(dtype: bits))
                        let sameSG = Qwen4ExpPrefillMoE.sameBits(
                            got.view(dtype: bits), wantSG.view(dtype: bits))
                        try fault.check()
                        return sameMT && sameSG
                    }) ?? false)
                if !ok {
                    shapeOK = false
                    failed += 1
                }
            }
            verdicts[key] = shapeOK
        }
        multiTokenLock.withLock {
            for (key, ok) in verdicts { prefetchVerifiedShapes[key] = ok }
            for bank in allBanks where verdicts[bank.key] == true {
                prefetchAllowedBanks.insert(ObjectIdentifier(bank.weight))
            }
        }
        let summary =
            verdicts
            .map {
                "\($0.key.dtype)x\($0.key.inputs)x\($0.key.outputs)=\($0.value ? "ok" : "mismatch")"
            }
            .sorted().joined(separator: " ")
        FileHandle.standardError.write(
            Data(
                ("[qwen4-router-prefetch] load-time self-check: \(checked) probes, "
                    + "\(checked - failed) ok, \(failed) mismatched (keep the parent route) "
                    + "\(summary)\n").utf8))
        return (checked, failed)
    }

    /// The row loop unrolled by four: the same reads and sums in the same
    /// order. Bench (cold, us a launch at 2 / 3 / 4 rows): 4.81 / 4.31 / 4.39
    /// to 4.90 / 3.64 / 3.70. Kill: `DARKBLOOM_QWEN4_ROUTER_MT_UNROLL=0`.
    private static let multiTokenUnroll: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ROUTER_MT_UNROLL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let multiTokenSource = """
        constexpr int TN = 4;
        constexpr int BLOCK_N = 32 * TN;
        const uint lane = thread_index_in_simdgroup;
        const uint n = threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup;
        if (n >= uint(N)) {
          return;
        }
        const device T* mat = w + size_t(n) * K;
        float result[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
          result[r] = 0.0f;
        }
        int bn = int(lane) * TN;
        \(multiTokenUnroll ? "_Pragma(\"clang loop unroll_count(4)\")" : "")
        for (int i = 0; i < K / BLOCK_N; ++i) {
          const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(mat + bn);
          #pragma unroll
          for (int r = 0; r < R; ++r) {
            const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(x + size_t(r) * K + bn);
            result[r] += wv[0] * float(xv[0]);
            result[r] += wv[1] * float(xv[1]);
            result[r] += wv[2] * float(xv[2]);
            result[r] += wv[3] * float(xv[3]);
          }
          bn += BLOCK_N;
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
          float acc = result[r];
          for (ushort sn = 16; sn >= 1; sn >>= 1) {
            acc += simd_shuffle_down(acc, sn);
          }
          if (lane == 0) {
            y[size_t(r) * N + n] = static_cast<T>(acc);
          }
        }
        """

    private static let multiTokenKernel = MLXFast.metalKernel(
        name: "qwen4_router_gemv_mt",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: multiTokenSource,
        ensureRowContiguous: true)

    /// `multiTokenKernel` with the next block's weight `vec4` prefetched while
    /// this block's four sequential adds run. Loads only: same adds, order and
    /// shuffle-down tree.
    private static let prefetchSource = """
        constexpr int TN = 4;
        constexpr int BLOCK_N = 32 * TN;
        const uint lane = thread_index_in_simdgroup;
        const uint n = threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup;
        if (n >= uint(N)) {
          return;
        }
        const device T* mat = w + size_t(n) * K;
        float result[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
          result[r] = 0.0f;
        }
        const int blocks = K / BLOCK_N;
        const int bn = int(lane) * TN;
        const device T* wp = mat + bn;
        const device T* xp = x + bn;
        metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(wp);
        \(multiTokenUnroll ? "_Pragma(\"clang loop unroll_count(4)\")" : "")
        for (int i = 0; i < blocks; ++i) {
          metal::vec<T, 4> nextw = wv;
          if (i + 1 < blocks) {
            nextw = *(const device metal::vec<T, 4>*)(wp + BLOCK_N);
          }
          #pragma unroll
          for (int r = 0; r < R; ++r) {
            const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(xp + size_t(r) * K);
            result[r] += wv[0] * float(xv[0]);
            result[r] += wv[1] * float(xv[1]);
            result[r] += wv[2] * float(xv[2]);
            result[r] += wv[3] * float(xv[3]);
          }
          wv = nextw;
          wp += BLOCK_N;
          xp += BLOCK_N;
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
          float acc = result[r];
          for (ushort sn = 16; sn >= 1; sn >>= 1) {
            acc += simd_shuffle_down(acc, sn);
          }
          if (lane == 0) {
            y[size_t(r) * N + n] = static_cast<T>(acc);
          }
        }
        """

    private static let prefetchKernel = MLXFast.metalKernel(
        name: "qwen4_router_gemv_mt_prefetch",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: prefetchSource,
        ensureRowContiguous: true)

    /// `multiTokenKernel` reading rows `0 ..< R / 2` from `x` and the others
    /// from `x2`: the paired round's two windows in one launch, each weight
    /// row read once for both. Only the row address differs, so every row
    /// keeps its sums in their order. nil if the source no longer has that
    /// one address.
    private static let pairKernel: MLXFast.MLXFastKernel? = {
        let row = "(x + size_t(r) * K + bn)"
        guard multiTokenSource.components(separatedBy: row).count == 2 else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_router_gemv_mt_pair",
            inputNames: ["x", "x2", "w"],
            outputNames: ["y"],
            source: multiTokenSource.replacingOccurrences(
                of: row, with: "((r < R / 2 ? x : x2) + size_t(r % (R / 2)) * K + bn)"),
            ensureRowContiguous: true)
    }()
    nonisolated(unsafe) private static var pairLaunch: MLXFast.MLXFastKernel.Launch?

    /// The router scores of two four-row windows `[1, 4, 2048]` from one
    /// launch of `pairKernel`, split by window, or nil. Unchecked here:
    /// `Qwen4ExpPairExperts` compares it with two `apply` launches and times
    /// it at load before it serves.
    static func applyPair(_ linear: Linear, _ first: MLXArray, _ second: MLXArray)
        -> (MLXArray, MLXArray)?
    {
        guard isEnabled, let pairKernel,
            ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
            linear.bias == nil, Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let weight = linear.weight
        guard weight.dtype == .bfloat16, weight.shape == [256, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            first.shape == [1, 4, 2048], second.shape == first.shape
        else { return nil }
        if bf12Enabled, let y = applyBF12(weight, first, second, rows: 8), y.shape == [1, 8, 256] {
            return (y[0..., 0 ..< 4, 0...], y[0..., 4 ..< 8, 0...])
        }
        let launch = multiTokenLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let pairLaunch { return pairLaunch }
            let built = pairKernel.prepare(
                template: [("T", DType.bfloat16), ("K", 2048), ("N", 256), ("R", 8)],
                grid: (32, 256, 1), threadGroup: (32, 2, 1),
                outputShapes: [[1, 8, 256]], outputDTypes: [.bfloat16])
            pairLaunch = built
            return built
        }
        guard let y = launch([first, second, weight]).first, y.shape == [1, 8, 256] else {
            return nil
        }
        return (y[0..., 0 ..< 4, 0...], y[0..., 4 ..< 8, 0...])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_router_gemv_sg",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: """
            constexpr int TN = 4;
            constexpr int BLOCK_N = 32 * TN;
            const uint lane = thread_index_in_simdgroup;
            const uint g = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
            const uint n = g / uint(R);
            const uint row = g % uint(R);
            const device T* mat = w + size_t(n) * K;
            const device T* in_vec = x + size_t(row) * K;
            float result = 0.0f;
            thread T inter[TN];
            thread float v_coeff[TN];
            int bn = int(lane) * TN;
            for (int i = 0; i < K / BLOCK_N; ++i) {
              for (int tn = 0; tn < TN; tn++) {
                v_coeff[tn] = static_cast<float>(in_vec[bn + tn]);
              }
              for (int tn = 0; tn < TN; tn++) {
                inter[tn] = mat[bn + tn];
              }
              for (int tn = 0; tn < TN; tn++) {
                result += inter[tn] * v_coeff[tn];
              }
              bn += BLOCK_N;
            }
            for (ushort sn = 16; sn >= 1; sn >>= 1) {
              result += simd_shuffle_down(result, sn);
            }
            if (lane == 0) {
              y[size_t(row) * N + n] = static_cast<T>(result);
            }
            """,
        ensureRowContiguous: true)

    // MARK: - Lossless 12-bit BF16 Exponent-LUT Router (-25% DRAM: 41.9 -> 31.4 MB)
    private typealias OID = ObjectIdentifier
    private final class BF12Copy: @unchecked Sendable {
        weak var weight: MLXArray?
        let w12: MLXArray, lut: MLXArray
        init(_ w: MLXArray, _ w12: MLXArray, _ lut: MLXArray) {
            self.weight = w
            self.w12 = w12
            self.lut = lut
        }
    }
    private enum BF12Mode { case off, race, forceU1, forceU2 }
    private static let bf12Mode: BF12Mode = {
        let r =
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ROUTER_BF12"]?.trimmingCharacters(
                in: .whitespacesAndNewlines
            ).lowercased() ?? ""
        if r == "u2" { return .forceU2 }
        if r == "force" || r == "u1" { return .forceU1 }
        return ["1", "true", "on", "yes", "auto", "race"].contains(r) ? .race : .off
    }()
    static var bf12Enabled: Bool { bf12Mode != .off }
    nonisolated(unsafe) private static var bf12Banks = [OID: BF12Copy]()
    nonisolated(unsafe) private static var bf12Unroll = [Int: Int]()
    nonisolated(unsafe) private static var bf12Launches = [Int: MLXFast.MLXFastKernel.Launch]()

    private static let bf12Header = """
        using namespace metal;
        inline bfloat bf12_b(uchar c,uint e){return as_type<bfloat>(ushort(((uint(c)&0x80u)<<8u)|e|(uint(c)&0x7Fu)));}
        inline bfloat4 bf12_dec(uint smw,uint e4,uint lut,const device bfloat* o){
        const uchar4 s=as_type<uchar4>(smw);
        const uint e0=simd_shuffle(lut,ushort(e4&15u)),e1=simd_shuffle(lut,ushort((e4>>4u)&15u)),e2=simd_shuffle(lut,ushort((e4>>8u)&15u)),e3=simd_shuffle(lut,ushort(e4>>12u)),m=e4&(e4>>1u);
        bfloat4 w(bf12_b(s[0],e0),bf12_b(s[1],e1),bf12_b(s[2],e2),bf12_b(s[3],e3));
        if(((m&(m>>2u))&0x1111u)!=0u)w=*(const device bfloat4*)o;return w;}

        """
    private static let packBF12Kernel = MLXFast.metalKernel(
        name: "qwen4_pack_router_bf12", inputNames: ["w", "lut"], outputNames: ["w12", "bad"],
        source: """
            const uint l=thread_position_in_grid.x,n=thread_position_in_grid.y,b=thread_position_in_grid.z,ml=l<16u?lut[l]:0xFFFFu;
            const device bfloat* o=w+(size_t(n)*16u+b)*128u+l*4u;const ushort4 wv=*(const device ushort4*)o;uint sm=0u,e4=0u;
            _Pragma("clang loop unroll(full)")
            for(uint j=0u;j<4u;++j){const uint u=uint(wv[j]),eb=u&0x7F80u;uint nb=15u;
            for(ushort s=0u;s<15u;++s){const uint lv=simd_shuffle(ml,s);if(nb==15u&&lv==eb)nb=uint(s);}
            sm|=(((u>>8u)&0x80u)|(u&0x7Fu))<<(8u*j);e4|=nb<<(4u*j);}
            const uint hi=simd_shuffle_down(e4,ushort(1));device uint* d=w12+(size_t(n)*16u+b)*48u;d[l]=sm;
            if((l&1u)==0u)d[32u+(l>>1)]=e4|(hi<<16u);simdgroup_barrier(mem_flags::mem_device);
            const ushort4 g=as_type<ushort4>(bf12_dec(d[l],uint(((const device ushort*)(d+32u))[l]),ml,o));
            const uint s=simd_sum(uint(any(g!=wv)));if(l==0u)bad[n*16u+b]=s;
            """, header: bf12Header, ensureRowContiguous: true)
    private static let bf12Kernel = MLXFast.metalKernel(
        name: "qwen4_router_bf12", inputNames: ["x", "x2", "w", "w12", "lut"], outputNames: ["y"],
        source: """
            const uint l=thread_index_in_simdgroup,n=threadgroup_position_in_grid.y*2u+simdgroup_index_in_threadgroup;if(n>=256u)return;
            const uint ml=l<16u?lut[l]:0u;const device uint* blk=w12+size_t(n)*768u;const device bfloat* mat=w+size_t(n)*2048u;
            float res[R]={};int bn=int(l)*4;
            #pragma clang loop unroll(disable)
            for(int i=0;i<16/U;++i){_Pragma("clang loop unroll(full)")for(int u=0;u<U;++u){
            const bfloat4 wv=bf12_dec(blk[l],uint(((const device ushort*)(blk+32u))[l]),ml,mat+bn);
            _Pragma("clang loop unroll(full)")
            for(int r=0;r<R;++r){const bfloat4 xv=*(const device bfloat4*)((r<4?x:x2)+size_t(r&3)*2048u+bn);
            _Pragma("clang loop unroll(full)")for(int j=0;j<4;++j)res[r]+=wv[j]*float(xv[j]);}
            blk+=48u;bn+=128;}}
            _Pragma("clang loop unroll(full)")
            for(int r=0;r<R;++r){float a=res[r];for(ushort sn=16;sn>=1;sn>>=1)a+=simd_shuffle_down(a,sn);if(l==0u)y[size_t(r)*256u+n]=bfloat(a);}
            """, header: bf12Header, ensureRowContiguous: true)

    private static func bf12Launch(rows: Int, unroll: Int) -> MLXFast.MLXFastKernel.Launch {
        let k = rows * 4 + unroll
        return multiTokenLock.withLock {
            if let c = bf12Launches[k] { return c }
            let b = bf12Kernel.prepare(
                template: [("R", rows), ("U", unroll)], grid: (32, 256, 1), threadGroup: (32, 2, 1),
                outputShapes: [[1, rows, 256]], outputDTypes: [.bfloat16])
            bf12Launches[k] = b
            return b
        }
    }
    private static func applyBF12(_ w: MLXArray, _ a: MLXArray, _ b: MLXArray, rows: Int)
        -> MLXArray?
    {
        guard bf12Enabled else { return nil }
        let hit: (MLXArray, MLXArray, Int)? = multiTokenLock.withLock {
            guard let bk = bf12Banks[OID(w)], bk.weight === w, let u = bf12Unroll[rows],
                u == 1 || u == 2
            else { return nil }
            return (bk.w12, bk.lut, u)
        }
        guard let (w12, lut, u) = hit else { return nil }
        return bf12Launch(rows: rows, unroll: u)([a, b, w, w12, lut]).first
    }
    private static func packBF12Weight(_ w: MLXArray) -> (w12: MLXArray, lut: MLXArray)? {
        let sp = w.view(dtype: .uint16).reshaped(-1)[.stride(by: 17)]
        guard (try? checkedEval(sp)) != nil else { return nil }
        var cnt = [Int](repeating: 0, count: 256)
        var lh = [UInt32](repeating: 0xFFFF, count: 16)
        lh[15] = 0
        for v in sp.asArray(UInt16.self) { cnt[Int((v >> 7) & 255)] += 1 }
        for i in 0 ..< 15 {
            var be = -1
            var bc = 0
            for e in 0 ..< 256 where cnt[e] > bc {
                be = e
                bc = cnt[e]
            }
            if be < 0 { break }
            lh[i] = UInt32(be << 7)
            cnt[be] = 0
        }
        let lut = MLXArray(lh)
        let o = packBF12Kernel(
            [w, lut], grid: (32, 256, 16), threadGroup: (32, 4, 1),
            outputShapes: [[256, 16, 48], [4096]], outputDTypes: [.uint32, .uint32])
        guard o.count == 2 else { return nil }
        let bs = o[1].sum()
        guard (try? checkedEval([o[0], lut, bs])) != nil, bs.item(Int.self) == 0 else { return nil }
        return (o[0], lut)
    }
    static func prepareBF12(_ layers: [Qwen4ExpDecoderLayer]) {
        guard bf12Enabled else { return }
        multiTokenLock.withLock {
            bf12Banks.removeAll()
            bf12Unroll.removeAll()
        }
        guard isEnabled, Device.defaultDevice().deviceType == .gpu, layers.count >= 3 else {
            return
        }
        let t0 = DispatchTime.now().uptimeNanoseconds
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        var packed = [OID: BF12Copy]()
        var real: [(w: MLXArray, w12: MLXArray, lut: MLXArray)] = []
        for l in layers {
            let g = l.mlp.gate
            let w = g.weight
            guard OID(type(of: g)) == OID(Linear.self), g.bias == nil, w.dtype == .bfloat16,
                w.shape == [256, 2048], let pk = packBF12Weight(w)
            else {
                FileHandle.standardError.write(Data("[qwen4-router-bf12] pack failed\n".utf8))
                return
            }
            packed[OID(w)] = BF12Copy(w, pk.w12, pk.lut)
            real.append((w, pk.w12, pk.lut))
        }
        multiTokenLock.withLock { bf12Banks = packed }
        let probes = [real[0], real[real.count / 2], real[real.count - 1]]
        func mkIn(_ r: Int, _ key: UInt64, _ sc: Float = 1) -> (MLXArray, MLXArray) {
            let x = (MLXRandom.normal([1, r, 2048], key: MLXRandom.key(key)) * sc).asType(.bfloat16)
            return r == 8
                ? (contiguous(x[0..., 0 ..< 4, 0...]), contiguous(x[0..., 4 ..< 8, 0...])) : (x, x)
        }
        func refL(_ r: Int) -> MLXFast.MLXFastKernel.Launch? {
            let tpl: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("K", 2048), ("N", 256), ("R", r),
            ]
            if r == 8 {
                return pairKernel?.prepare(
                    template: tpl, grid: (32, 256, 1), threadGroup: (32, 2, 1),
                    outputShapes: [[1, 8, 256]], outputDTypes: [.bfloat16])
            }
            let mt = isMultiTokenEnabled(dtype: .bfloat16, inputs: 2048, outputs: 256)
            return (mt ? multiTokenKernel : kernel).prepare(
                template: tpl, grid: (32, mt ? 256 : 256 * r, 1), threadGroup: (32, mt ? 2 : 4, 1),
                outputShapes: [[1, r, 256]], outputDTypes: [.bfloat16])
        }
        var ring = bf12Mode == .race ? real : []
        if bf12Mode == .race {
            let zB = MLXArray(Float(0)).asType(.bfloat16)
            _ = try? checkedEval(zB)
            for e in real {
                let wc = e.w + zB
                guard (try? checkedEval(wc)) != nil, let pk = packBF12Weight(wc) else { break }
                ring.append((wc, pk.w12, pk.lut))
            }
        }
        var chosen = [Int: Int]()
        var summary: [String] = []
        for r in [1, 2, 3, 4, 8] {
            guard let baseL = refL(r) else { continue }
            let sd = UInt64(0xBF12_0000 + r * 64)
            var exactU: [Int] = []
            for u in [1, 2] {
                let cL = bf12Launch(rows: r, unroll: u)
                var ok = true
                for (i, pr) in probes.enumerated() where ok {
                    for (j, sc) in [Float(1), 4, 0.05].enumerated() {
                        let (a, b) = mkIn(r, sd + UInt64(i * 8 + j), sc)
                        let w = r == 8 ? baseL([a, b, pr.w]) : baseL([a, pr.w])
                        let g = cL([a, b, pr.w, pr.w12, pr.lut])
                        guard w.count == 1, g.count == 1, (try? checkedEval([w[0], g[0]])) != nil,
                            Qwen4ExpPrefillMoE.sameBits(
                                w[0].view(dtype: .uint16), g[0].view(dtype: .uint16))
                        else {
                            ok = false
                            break
                        }
                    }
                }
                if ok { exactU.append(u) }
            }
            let tag = r == 8 ? "pair" : "w\(r)"
            guard !exactU.isEmpty else {
                summary.append("\(tag)=mismatch")
                continue
            }
            if bf12Mode == .forceU1 || bf12Mode == .forceU2 {
                let u = (bf12Mode == .forceU2 && exactU.contains(2)) ? 2 : exactU[0]
                chosen[r] = u
                summary.append("\(tag)=u\(u)(forced)")
                continue
            }
            let (a0, b0) = mkIn(r, sd + 0x1000)
            guard (try? checkedEval(r == 8 ? [a0, b0] : [a0])) != nil, !ring.isEmpty else {
                continue
            }
            var best: Int? = nil
            var ratios: [String] = []
            for u in exactU {
                let cL = bf12Launch(rows: r, unroll: u)
                let curB: MLXFast.MLXFastKernel.Launch?
                if let b = best { curB = bf12Launch(rows: r, unroll: b) } else { curB = nil }
                let res = try? Qwen4ExpHCPrefillNax.coldRace(
                    "router bf12 \(tag) u\(u) vs \(best.map { "u\($0)" } ?? "bf16")",
                    pairs: 12, warmup: 2, cutoff: 0.985
                ) { alt in
                    var o: [MLXArray] = []
                    o.reserveCapacity(ring.count)
                    for e in ring {
                        if alt {
                            o.append(contentsOf: cL([a0, b0, e.w, e.w12, e.lut]))
                        } else if let curB {
                            o.append(contentsOf: curB([a0, b0, e.w, e.w12, e.lut]))
                        } else {
                            o.append(contentsOf: r == 8 ? baseL([a0, b0, e.w]) : baseL([a0, e.w]))
                        }
                    }
                    return o
                }
                if let res {
                    ratios.append("u\(u)=\(res.text)")
                    if res.won { best = u }
                }
            }
            if let b = best {
                chosen[r] = b
                summary.append("\(tag)=u\(b)(\(ratios.joined(separator: ",")))")
            } else {
                summary.append("\(tag)=off(\(ratios.joined(separator: ",")))")
            }
        }
        multiTokenLock.withLock {
            bf12Unroll = chosen
            if chosen.isEmpty { bf12Banks.removeAll() }
        }
        let ms = Int(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
        FileHandle.standardError.write(
            Data(
                "[qwen4-router-bf12] packed \(real.count)/\(layers.count) cold\(ring.count) \(summary.joined(separator: " ")) (\(ms) ms)\n"
                    .utf8))
    }
}

/// Router prefetch launches built (self-check, tests): dispatch count for
/// rollback/parity checks.
enum Qwen4ExpRouterPrefetchInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var count = 0
    static func record() { lock.withLock { count += 1 } }
    static func snapshot() -> Int { lock.withLock { count } }
    static func resetForTesting() { lock.withLock { count = 0 } }
}
