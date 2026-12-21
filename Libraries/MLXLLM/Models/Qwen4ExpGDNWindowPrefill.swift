// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4 (`qwen4L2`) Gated DeltaNet short prompt windows of 2...16 rows in one
// launch. Prompt windows of 17 rows and more run `Qwen4ExpGDNPrefill`; a
// one-token decode step and the 1...16-row capture-verify windows run
// `Qwen4ExpGDNFusedStep`; but a prompt window of 2...16 rows (the tail of a
// chunked prefill, a short prompt, a restored prefix remainder or an
// assistant prompt replay) used to compose the conv + SiLU, L2 q/k norm,
// gates, stock `gated_delta_step` recurrence and gated output norm launches.
// This module computes that same window in one threadgroup per value head
// (`darkbloom_qwen4_gdn_prompt_window`, the arithmetic of
// `Qwen4ExpGDNFusedStep`'s conv, L2 q/k, gates, recurrence and gated norm)
// and writes only the final conv and recurrent states instead of a
// per-position state stack. Bit-identical to the composed chain: the same
// output, conv state and recurrent state bits. Opt-in, default off; with the
// switch off none of this runs and the parent chain is unchanged.
// Switch: DARKBLOOM_QWEN4_GDN_PREFILL_WINDOW=1 (exact 1).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpGDNWindowPrefill {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_WINDOW"
    static let minimumTokens = 2
    static let maximumTokens = 16

    static func enabled(environment: [String: String]) -> Bool {
        environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines) == "1"
    }

    static let enabledByEnvironment = enabled(environment: Qwen4ExpEnvironment.snapshot)
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    // MARK: - Invocation counters (tests / diagnostics)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var windowCalls = 0

    static func recordWindowCall() {
        lock.withLock { windowCalls += 1 }
    }

    static func windowCallCount() -> Int {
        lock.withLock { windowCalls }
    }

    static func resetForTesting() {
        lock.withLock { windowCalls = 0 }
    }

    /// Steps and head geometry the one-launch prompt window covers (A3B's
    /// 128-wide key and value heads, value heads a multiple of key heads).
    static func matchesGeometry(
        steps: Int, keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
    ) -> Bool {
        (minimumTokens ... maximumTokens).contains(steps) && keyHeads >= 1
            && valueHeads >= keyHeads && valueHeads % keyHeads == 0
            && keyDim == 128 && valueDim == 128
    }

    /// The model and switch conditions; a false result runs the parent chain.
    static func supports(_ gdn: Qwen35GatedDeltaNet) -> Bool {
        guard isEnabled, gdn.qkNormalization == .qwen4L2, gdn.convKernelSize == 4,
            gdn.headKDim == 128, gdn.headVDim == 128, gdn.numKHeads >= 1,
            gdn.numVHeads % gdn.numKHeads == 0, gdn.conv1d.bias == nil,
            !(gdn.inProjQKV is HadamardQuantizedLinear), Qwen4ExpFusions.isEnabled,
            Qwen4ExpGDNL2QK.isEnabled, Qwen4ExpGDNGatedNorm.isEnabled,
            Qwen4ExpGDNFusedConvolution.enabled(), GatedDeltaConvolution.isEnabled
        else { return false }
        if case .sigmoid = gdn.norm.gateActivation {} else { return false }
        guard Qwen4ExpGDNL2QK.gatesOverride ?? Qwen4ExpGDNL2QK.gatesEnabled else { return false }
        return Device.defaultDevice().deviceType == .gpu
            && ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family())
    }

    /// `Qwen35GatedDeltaNet.cbv2Recurrent(inputs, states:)` for a one-request
    /// prompt window of 2...16 rows; nil where the switch or geometry does
    /// not apply.
    static func recurrent(
        _ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray, states: [CBv2RecurrentLayerState?],
        tieStates: Bool = false
    ) -> (output: MLXArray, states: [CBv2RecurrentLayerState])? {
        guard supports(gdn), states.count == 1, inputs.ndim == 3, inputs.dim(0) == 1,
            inputs.dtype == .bfloat16,
            matchesGeometry(
                steps: inputs.dim(1), keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads,
                keyDim: gdn.headKDim, valueDim: gdn.headVDim)
        else { return nil }
        let steps = inputs.dim(1)
        let (qkv, z, b, a) = gdn.projectInputs(inputs, B: 1, S: steps)
        let convState =
            states[0]?.conv
            ?? MLXArray.zeros([1, gdn.convKernelSize - 1, gdn.convDim], dtype: .bfloat16)
        let ssmState =
            states[0]?.ssm
            ?? MLXArray.zeros([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], dtype: .float32)
        guard
            let window = apply(
                qkv: qkv, z: z, a: a, b: b, convState: convState,
                convWeight: gdn.conv1d.weight, ssm: ssmState, aLog: gdn.aLog,
                dtBias: gdn.dtBias,
                qScale: Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k,
                normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: gdn.numKHeads,
                valueHeads: gdn.numVHeads)
        else { return nil }
        gdn.qwen4ClearRowBatch()
        recordWindowCall()
        let output = outputProjection(gdn, window.normed.reshaped(1, steps, -1))
        let newStates = [CBv2RecurrentLayerState(conv: window.conv, ssm: window.ssm)]
        return (
            tieStates ? Qwen4ExpGDNPrefill.tie(output, to: [window.conv, window.ssm]) : output,
            newStates
        )
    }

    /// The parent's qwen4AffineLinear for out_proj: the narrow tile when
    /// qwen4NarrowTile covers this bank, else the affine QMM with the
    /// parent's qwen4Tile ? true : nil selection.
    static func outputProjection(_ gdn: Qwen35GatedDeltaNet, _ x: MLXArray) -> MLXArray {
        if gdn.qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(gdn.outProj, x, role: .outProjection)
        {
            return narrow
        }
        return Qwen4ExpAffineQMM.apply(gdn.outProj, x, tile: gdn.qwen4Tile ? true : nil)
    }

    /// The one-launch window: `normed [1, S, HV, 128]` (gated output norm,
    /// ready for the output projection), the final conv state `[1, 3, C]`
    /// and the final recurrent state `[1, HV, 128, 128]` FP32; nil where not
    /// covered.
    static func apply(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray, convState: MLXArray,
        convWeight: MLXArray, ssm: MLXArray, aLog: MLXArray, dtBias: MLXArray,
        qScale: MLXArray, normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int
    ) -> (normed: MLXArray, conv: MLXArray, ssm: MLXArray)? {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            qkv.ndim == 3, qkv.dim(0) == 1,
            matchesGeometry(
                steps: qkv.dim(1), keyHeads: keyHeads, valueHeads: valueHeads, keyDim: 128,
                valueDim: 128),
            qkv.dtype == .bfloat16,
            convState.ndim == 3, convState.dim(0) == 1, convState.dim(1) == 3,
            convState.dim(2) == qkv.dim(2), convState.dtype == .bfloat16,
            convWeight.ndim == 3, convWeight.dim(1) == 4, convWeight.dim(2) == 1,
            convWeight.dim(0) == qkv.dim(2), convWeight.dtype == .bfloat16,
            qkv.dim(2) == (2 * keyHeads + valueHeads) * 128,
            ssm.shape == [1, valueHeads, 128, 128], ssm.dtype == .float32,
            z.ndim == 4, z.dim(0) == 1, z.dim(1) == qkv.dim(1), z.dim(2) == valueHeads,
            z.dim(3) == 128, z.dtype == .bfloat16,
            a.ndim == 3, b.shape == a.shape, a.dim(0) == 1, a.dim(1) == qkv.dim(1),
            a.dim(2) == valueHeads, a.dtype == .bfloat16, b.dtype == .bfloat16,
            aLog.shape == [valueHeads], dtBias.shape == [valueHeads],
            aLog.dtype == .bfloat16, dtBias.dtype == .bfloat16,
            normWeight.shape == [128], normWeight.dtype == .bfloat16,
            qScale.dtype == .bfloat16, qScale.size == 1
        else { return nil }
        let steps = qkv.dim(1)
        let channels = qkv.dim(2)
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let outputs = kernel(
            [
                qkv, z, a, b, convState, convWeight, ssm, aLog, dtBias, qScale.reshaped([1]),
                normWeight, epsilon,
            ],
            template: [
                ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                ("C", channels), ("S", steps), ("RPS", 4),
            ],
            grid: (32, 32, valueHeads),
            threadGroup: (32, 32, 1),
            outputShapes: [
                [1, steps, valueHeads, 128], [1, 3, channels], [1, valueHeads, 128, 128],
            ],
            outputDTypes: [.bfloat16, .bfloat16, .float32])
        return (normed: outputs[0], conv: outputs[1], ssm: outputs[2])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prompt_window",
        inputNames: [
            "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
            "nw", "eps",
        ],
        outputNames: ["y", "conv_state", "ssm_state"],
        source: source, header: header, ensureRowContiguous: false)

    private static let header = """
        // MLX's `Sigmoid` functor (`metal::precise::exp`): the conv's SiLU
        // and the gated norm equal the unfused compiled `silu` / `sigmoid`.
        struct Qwen4WindowConvSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        struct Qwen4WindowSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        struct Qwen4WindowLogAddExp {
          template <typename U>
          U operator()(U x, U y) thread {
            if (metal::isnan(x) || metal::isnan(y)) {
              return metal::numeric_limits<U>::quiet_NaN();
            }
            constexpr U inf = metal::numeric_limits<U>::infinity();
            U maxval = metal::max(x, y);
            U minval = metal::min(x, y);
            return (minval == -inf || maxval == inf)
                ? maxval
                : (maxval + log1p(metal::exp(minval - maxval)));
          }
        };
        """

    private static let source = """
        constexpr int D = 128;
        constexpr int N_READS = 4;
        constexpr int KEPT = 3;
        constexpr int n_per_t = D / 32;
        constexpr uint NSG = uint(D / RPS);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint n = threadgroup_position_in_grid.z;
        const uint bb = n / uint(HV);
        const uint hv = n % uint(HV);
        const uint hk = hv / uint(HV / HK);
        alignas(16) threadgroup T tq[S * D];
        alignas(16) threadgroup T tk[S * D];
        alignas(16) threadgroup T tv[S * D];
        alignas(16) threadgroup T ty[S * D];
        alignas(16) threadgroup float tg_g[S];
        alignas(16) threadgroup float tg_beta[S];

        // SIMD group s < S's gated-norm inputs (z gate and norm weight),
        // loaded up front.
        T z_pre[N_READS];
        T w_pre[N_READS];
        if (sg < uint(S)) {
          for (int i = 0; i < N_READS; i++) {
            const uint e = lane * N_READS + uint(i);
            z_pre[i] = zg[bb * zg_strides[0] + sg * zg_strides[1] + hv * zg_strides[2]
                + e * zg_strides[3]];
            w_pre[i] = nw[e * nw_strides[0]];
          }
        }
        // This SIMD group's four value rows of the FP32 state, loaded before
        // the conv prework so their latency overlaps it.
        float state_rows[RPS][n_per_t];
        for (int r = 0; r < RPS; ++r) {
          const uint dv_row = sg + NSG * uint(r);
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * lane + i;
            state_rows[r][i] = static_cast<float>(state_in[
                bb * state_in_strides[0] + hv * state_in_strides[1]
                + dv_row * state_in_strides[2] + s_idx * state_in_strides[3]]);
          }
        }

        // The prework of every (position, q/k/v) pair is its own task, one
        // SIMD group each (a position's q, k and v in SIMD groups 3s,
        // 3s + 1, 3s + 2); the last SIMD group computes the gates.
        for (uint task = sg; task < 3 * uint(S); task += NSG) {
          const int s = int(task / 3);
          const uint which = task % 3;
          const bool is_q = which == 0;
          const bool is_k = which == 1;
          const uint channel_base = is_q ? hk * uint(D)
              : (is_k ? uint(HK) * uint(D) + hk * uint(D)
                      : 2 * uint(HK) * uint(D) + hv * uint(D));
          const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;
          {
            T x[N_READS];
            for (int i = 0; i < N_READS; i++) {
              const uint c = channel_base + lane * N_READS + uint(i);
              // GatedDeltaConvolution: [state; x] rows read through their
              // strides, float accumulation over the taps, SiLU at T.
              float acc = 0.0;
              for (int tap = 0; tap < KEPT + 1; ++tap) {
                const int r = s + tap;
                const T row_v = r < KEPT
                    ? st[bb * st_strides[0] + r * st_strides[1] + c * st_strides[2]]
                    : qkv[bb * qkv_strides[0] + (r - KEPT) * qkv_strides[1]
                          + c * qkv_strides[2]];
                acc += static_cast<float>(row_v) * cw[c * cw_strides[0] + tap * cw_strides[1]];
              }
              const T conv = static_cast<T>(acc);
              const T sig = Qwen4WindowConvSigmoid()(conv);
              x[i] = conv * sig;
              if (write_conv && s == int(S) - 1) {
                // The final conv state: rows S ..< S + KEPT of [state; qkv].
                for (int r = 0; r < KEPT; ++r) {
                  const int j = int(S) + r;
                  conv_state[(size_t(bb) * KEPT + r) * C + c] = j < KEPT
                      ? st[bb * st_strides[0] + j * st_strides[1] + c * st_strides[2]]
                      : qkv[bb * qkv_strides[0] + (j - KEPT) * qkv_strides[1]
                            + c * qkv_strides[2]];
                }
              }
            }
            if (is_q || is_k) {
              // Qwen4ExpGDNL2QK.
              T total = static_cast<T>(0);
              for (int i = 0; i < N_READS; i++) {
                const T squared = x[i] * x[i];
                total = squared + total;
              }
              total = static_cast<T>(simd_sum(static_cast<float>(total)));
              total = static_cast<T>(0) + total;
              const T shifted = total + static_cast<T>(1e-6f);
              const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
              const T scale = qs[0];
              for (int i = 0; i < N_READS; i++) {
                T yv = x[i] * inv;
                if (is_q) {
                  yv = yv * scale;
                  tq[s * D + lane * N_READS + i] = yv;
                } else {
                  tk[s * D + lane * N_READS + i] = yv;
                }
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                tv[s * D + lane * N_READS + i] = x[i];
              }
            }
          }
        }
        if (sg == NSG - 1 && lane < uint(S)) {
          // Qwen4ExpGDNL2QK.applyWithGates' gate threadgroups, position lane.
          const uint s = lane;
          const T av = ga[bb * ga_strides[0] + s * ga_strides[1] + hv * ga_strides[2]];
          const T bv = gb[bb * gb_strides[0] + s * gb_strides[1] + hv * gb_strides[2]];
          const T sum = av + dtb[hv * dtb_strides[0]];
          const T sp = Qwen4WindowLogAddExp()(sum, static_cast<T>(0));
          const float decay = -metal::precise::exp(static_cast<float>(alog[hv * alog_strides[0]]));
          const float scaled = decay * static_cast<float>(sp);
          tg_g[s] = metal::precise::exp(scaled);
          tg_beta[s] = static_cast<float>(Qwen4WindowSigmoid()(bv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // gated_delta_step over the positions, four value rows per SIMD
        // group, the rows interleaved (each row's operations unchanged, so
        // their simd_sums overlap). Only the final state is written out.
        {
          const uint dk_idx = lane;
          float state[RPS][n_per_t];
          for (int r = 0; r < RPS; ++r) {
            for (int i = 0; i < n_per_t; ++i) {
              state[r][i] = state_rows[r][i];
            }
          }
          for (int s = 0; s < S; ++s) {
            const float g_v = tg_g[s];
            const float beta_v = tg_beta[s];
            const threadgroup T* k_ = tk + s * D;
            const threadgroup T* q_ = tq + s * D;
            float kv_mem[RPS];
            for (int r = 0; r < RPS; ++r) {
              kv_mem[r] = 0.0f;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float kv_compensation = 0.0f;
                for (int i = 0; i < n_per_t; ++i) {
                  auto s_idx = n_per_t * dk_idx + i;
                  state[r][i] = state[r][i] * g_v;
                  auto product = state[r][i] * k_[s_idx];
                  auto corrected = product - kv_compensation;
                  auto next_sum = kv_mem[r] + corrected;
                  kv_compensation = (next_sum - kv_mem[r]) - corrected;
                  kv_mem[r] = next_sum;
                }
              }
            }
            for (int r = 0; r < RPS; ++r) {
              kv_mem[r] = simd_sum(kv_mem[r]);
            }
            float out[RPS];
            for (int r = 0; r < RPS; ++r) {
              const uint dv_idx = sg + NSG * uint(r);
              auto delta = (tv[s * D + dv_idx] - kv_mem[r]) * beta_v;
              out[r] = 0.0f;
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * dk_idx + i;
                state[r][i] = state[r][i] + k_[s_idx] * delta;
                out[r] += state[r][i] * q_[s_idx];
              }
            }
            for (int r = 0; r < RPS; ++r) {
              out[r] = simd_sum(out[r]);
            }
            for (int r = 0; r < RPS; ++r) {
              const uint dv_idx = sg + NSG * uint(r);
              if (lane == 0) {
                ty[s * D + dv_idx] = static_cast<T>(out[r]);
              }
            }
          }
          for (int r = 0; r < RPS; ++r) {
            const uint dv_idx = sg + NSG * uint(r);
            device float* o_state =
                ssm_state + ((size_t(bb) * HV + hv) * D + dv_idx) * D;
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              o_state[s_idx] = state[r][i];
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < uint(S)) {
          // Qwen4ExpGDNGatedNorm, position sg.
          const uint s = sg;
          const uint base = lane * N_READS;
          float thread_x[N_READS];
          float acc = 0;
          for (int i = 0; i < N_READS; i++) {
            thread_x[i] = ty[s * D + base + i];
            acc += thread_x[i] * thread_x[i];
          }
          acc = simd_sum(acc);
          acc = simd_sum(lane == 0 ? acc : 0.0f);
          const float inv_mean = metal::precise::rsqrt(acc / D + eps[0]);
          for (int i = 0; i < N_READS; i++) {
            const T normed = w_pre[i] * static_cast<T>(thread_x[i] * inv_mean);
            const T zv = z_pre[i];
            const float g = Qwen4WindowSigmoid()(static_cast<float>(zv));
            y[((size_t(bb) * S + s) * HV + hv) * D + base + i] =
                static_cast<T>(g * static_cast<float>(normed));
          }
        }
        \(KernelScratch.clear("tq tk tv ty tg_g tg_beta"))
        """
}
