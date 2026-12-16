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
        source: """
            constexpr int N = 256;
            constexpr int N_READS = 4;
            constexpr int TOPK = 8;
            uint row = threadgroup_position_in_grid.x;
            uint lid = thread_position_in_threadgroup.x;
            uint simd_gid = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;

            threadgroup float local_max[32];
            threadgroup float local_normalizer[32];
            threadgroup float probs[N];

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
            """,
        ensureRowContiguous: true)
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
        let result = kernel(
            [x, weight],
            template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
            grid: (32, outputs * rows, 1), threadGroup: (32, 4, 1),
            outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype])
        return result[0]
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
}
