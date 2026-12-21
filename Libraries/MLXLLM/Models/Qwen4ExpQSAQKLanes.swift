// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// `qwen4_qsa_qk_norm_rope` (`Qwen4ExpQSAQKKernel`) with its latency chain
/// shortened. The stock launch is one SIMD group a head row: it loads the row,
/// normalizes it, and only then loads the rope offset and lets lanes 0-7 take
/// four rope pairs each in turn (an `exp2`, a `cos` and a `sin` a pair) while
/// the other 24 lanes wait.
///
/// Here every lane takes one pair (ROT 64: 32 pairs, 32 lanes), the angles are
/// computed from the offset while the row is still loading, the norm weights
/// load with the row, contiguous rows load four values at a time, and values
/// past ROT are written from registers before the barrier. Each value's
/// arithmetic and each sum's order are the stock kernel's: the same bits.
///
/// Compared with the stock launch at load on this checkpoint's q/k norm
/// weights and random rows (one to four positions, one and four rows of a
/// batch); a differing value or a failed launch keeps the stock kernel.
/// Kill: `DARKBLOOM_QWEN4_QSA_QK_LANES=0`.
enum Qwen4ExpQSAQKLanes {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_LANES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var verified = false
    /// The self-check only: forces the stock (false) or this (true) kernel.
    @TaskLocal static var override: Bool?

    static var active: Bool { override ?? (enabled && verified) }

    /// `DARKBLOOM_QWEN4_QSA_QK_FAST`: 0B-TGP, 0-barrier (`simd_shuffle`), `vec4`-store Q/K norm+RoPE (`QG=1,2,4`).
    static let fastEnvKey = "DARKBLOOM_QWEN4_QSA_QK_FAST"
    enum FastEnvMode: Sendable { case off, race, force1, force2, force4 }
    static let fastEnvMode: FastEnvMode = {
        let r = Qwen4ExpEnvironment.snapshot[fastEnvKey]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "force" || r == "force_1h" { return .force1 }
        if r == "force_2h" { return .force2 }
        if r == "force_4h" { return .force4 }
        return ["1", "true", "on", "yes", "race", "auto"].contains(r) ? .race : .off
    }()
    private static let fastLock = NSLock()
    nonisolated(unsafe) private static var fastNarrowQG = 0, fastWideQG = 0, fastPrefillQG = 0, fastPairQG = 0

    static func selectedFastQG(length: Int, pair: Bool, dimensions: Int, queryHeads: Int, keyHeads: Int, rotaryDim: Int, dtype: DType) -> Int {
        guard override == nil, fastEnvMode != .off, active, dimensions == 256, rotaryDim == 64, dtype == .bfloat16 || dtype == .float16 else { return 0 }
        let qg = fastLock.withLock { pair ? fastPairQG : (length <= 4 ? fastNarrowQG : (length <= 16 ? fastWideQG : fastPrefillQG)) }
        return (qg > 0 && queryHeads % qg == 0 && keyHeads % min(qg, keyHeads) == 0) ? qg : 0
    }

    static func fastGridZ(batch: Int, length: Int, queryHeads: Int, keyHeads: Int, qg: Int) -> Int {
        batch * length * (queryHeads / qg + keyHeads / min(qg, keyHeads))
    }

    static let fastGrpKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_fast_grp",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: """
        constexpr int HALF = ROT / 2, KG = QG >= HK ? HK : QG;
        static_assert(sizeof(T) == 2 && D == 256 && ROT == 64 && HALF == 32 && HQ % QG == 0 && HK % KG == 0, "qkl");
        const uint lane = thread_index_in_simdgroup, L = uint(xq_shape[1]);
        uint row = threadgroup_position_in_grid.z;
        const uint tq = uint(xq_shape[0]) * uint(HQ / QG) * L;
        const bool is_q = row < tq;
        if (!is_q) row -= tq;
        const uint heads = is_q ? uint(HQ) : uint(HK), grp = is_q ? uint(QG) : uint(KG), ng = heads / grp;
        const uint l = row % L, g = (row / L) % ng, b = row / (L * ng), h0 = g * grp;
        const int64_t hs = is_q ? xq_strides[2] : xk_strides[2], step = is_q ? xq_strides[3] : xk_strides[3];
        const int64_t b0 = is_q ? b*xq_strides[0]+l*xq_strides[1]+h0*hs : b*xk_strides[0]+l*xk_strides[1]+h0*hs;
        const device T* wr = is_q ? wq : wk;
        const int64_t ws = is_q ? wq_strides[0] : wk_strides[0];
        vec<T, 4> w0, w1;
        if (ws == 1 && (reinterpret_cast<ulong>(wr) & 7ul) == 0ul) {
         w0 = *(const device vec<T, 4>*)(wr + int(lane)*4); w1 = *(const device vec<T, 4>*)(wr + 128 + int(lane)*4);
        } else {
         for (int i = 0; i < 4; ++i) { w0[i] = wr[(int(lane)*4+i)*ws]; w1[i] = wr[(128+int(lane)*4+i)*ws]; }
        }
        const int off = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
        const float th = (1.0f * float(int(l) + off)) * metal::precise::exp2(-(float(int(lane)) / float(HALF)) * log_base[0]);
        const float cs = metal::fast::cos(th), sn = metal::fast::sin(th), ev = eps[0];
        const uint el = lane & 3u;
        const device T* xb = (is_q ? xq : xk) + b0;
        device T* yb = is_q ? yq : yk;
        const bool xf = (step == 1) && ((reinterpret_cast<ulong>(xb) & 7ul) == 0ul) && ((hs & 3) == 0);
        for (uint sub = 0u; sub < uint(QG); ++sub) {
         if (!is_q && sub >= uint(KG)) break;
         const uint h = h0 + sub;
         const device T* xr = xb + int64_t(sub) * hs;
         vec<T, 4> x0, x1;
         if (xf) { x0 = *(const device vec<T, 4>*)(xr + int(lane)*4); x1 = *(const device vec<T, 4>*)(xr + 128 + int(lane)*4); }
         else { for (int i = 0; i < 4; ++i) { x0[i] = xr[(int(lane)*4+i)*step]; x1[i] = xr[(128+int(lane)*4+i)*step]; } }
         float tot = 0.0f;
         {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int i = 0; i < 4; ++i) { const float v = float(x0[i]); tot = (v * v) + tot; }
          for (int i = 0; i < 4; ++i) { const float v = float(x1[i]); tot = (v * v) + tot; }
          tot = 0.0f + tot;
         }
         tot = simd_sum(tot);
         device T* out = yb + size_t(PAIR_OUT ? ((l >> 2)*heads*4u + h*4u + (l & 3u)) : (b*heads*L + h*L + l)) * D;
         vec<T, 4> nv0, nv1;
         {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          const float inv = metal::precise::rsqrt(tot * (1.0f / float(D)) + ev);
          for (int i = 0; i < 4; ++i) {
           nv0[i] = T((float(x0[i])*inv)*(1.0f+float(w0[i])));
           nv1[i] = T((float(x1[i])*inv)*(1.0f+float(w1[i])));
          }
         }
         *(device vec<T, 4>*)(out + 128 + int(lane)*4) = nv1;
         if (lane >= 16u) *(device vec<T, 4>*)(out + int(lane)*4) = nv0;
         const uint2 pk = as_type<uint2>(nv0);
         const float r1 = float(as_type<vec<T, 4>>(simd_shuffle(pk, ushort(lane >> 2)))[el]);
         const float r2 = float(as_type<vec<T, 4>>(simd_shuffle(pk, ushort(8u + (lane >> 2))))[el]);
         float rx1, rx2;
         if (CONTRACT == 1) { rx1 = metal::fma(r1, cs, -(r2*sn)); rx2 = metal::fma(r1, sn, r2*cs); }
         else if (CONTRACT == 0) {
          #pragma clang fp contract(off)
          rx1 = r1*cs - r2*sn; rx2 = r1*sn + r2*cs;
         }
         else { rx1 = r1*cs - r2*sn; rx2 = r1*sn + r2*cs; }
         out[lane] = T(rx1); out[lane + 32u] = T(rx2);
        }
        """,
        ensureRowContiguous: false)

    static let kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_lanes",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            constexpr int PAIRS = (HALF + 31) / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint L = uint(xq_shape[1]);
            uint row = threadgroup_position_in_grid.z;
            const uint total_q = uint(xq_shape[0]) * uint(HQ) * uint(L);
            const bool is_q = row < total_q;
            if (!is_q) { row -= total_q; }
            const uint heads = is_q ? uint(HQ) : uint(HK);
            const uint l = row % uint(L);
            const uint h = (row / uint(L)) % heads;
            const uint b = row / (uint(L) * heads);
            const int64_t base = is_q
                ? b * xq_strides[0] + l * xq_strides[1] + h * xq_strides[2]
                : b * xk_strides[0] + l * xk_strides[1] + h * xk_strides[2];
            const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
            // The angles need only the offset: computed while the row loads.
            const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
            const float pos_l = static_cast<float>(int(l) + offset);
            float cs[PAIRS];
            float sn[PAIRS];
            for (int p = 0; p < PAIRS; ++p) {
              const int d = p * 32 + int(lane);
              // rope_single_impl / rope_impl, verbatim.
              float dd = static_cast<float>(d) / static_cast<float>(HALF);
              float inv_freq = metal::precise::exp2(-dd * log_base[0]);
              float L_ = 1.0f * pos_l;
              float theta = L_ * inv_freq;
              cs[p] = metal::fast::cos(theta);
              sn[p] = metal::fast::sin(theta);
            }
            const device T* xr = (is_q ? xq : xk) + base;
            const device T* wr = is_q ? wq : wk;
            const int64_t wstep = is_q ? wq_strides[0] : wk_strides[0];
            alignas(16) threadgroup T normed[ROT];
            float values[BLOCKS * N_READS];
            float wpre[BLOCKS * N_READS];
            if (step == 1 && (reinterpret_cast<ulong>(xr) & 7ul) == 0) {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                const vec<T, 4> v4 =
                    *(const device vec<T, 4>*)(xr + blk * 32 * N_READS + int(lane) * N_READS);
                for (int i = 0; i < N_READS; ++i) values[blk * N_READS + i] = static_cast<float>(v4[i]);
              }
            } else {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  values[blk * N_READS + i] = static_cast<float>(xr[idx * step]);
                }
              }
            }
            if (wstep == 1 && (reinterpret_cast<ulong>(wr) & 7ul) == 0) {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                const vec<T, 4> w4 =
                    *(const device vec<T, 4>*)(wr + blk * 32 * N_READS + int(lane) * N_READS);
                for (int i = 0; i < N_READS; ++i) wpre[blk * N_READS + i] = static_cast<float>(w4[i]);
              }
            } else {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  wpre[blk * N_READS + i] = static_cast<float>(wr[idx * wstep]);
                }
              }
            }
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const float v = values[blk * N_READS + i];
                  const float squared = v * v;
                  total = squared + total;
                }
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            const uint orow = b * heads * uint(L) + h * uint(L) + l;
            device T* out = (is_q ? yq : yk) + size_t(orow) * D;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float n = values[blk * N_READS + i] * inv;
                  const float scale = 1.0f + wpre[blk * N_READS + i];
                  const T nv = static_cast<T>(n * scale);
                  if (idx < ROT) {
                    normed[idx] = nv;
                  } else {
                    out[idx] = nv;
                  }
                }
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = 0; p < PAIRS; ++p) {
              const int d = p * 32 + int(lane);
              if (d < HALF) {
                const float costheta = cs[p];
                const float sintheta = sn[p];
                float x1 = static_cast<float>(normed[d]);
                float x2 = static_cast<float>(normed[d + HALF]);
                float rx1;
                float rx2;
                if (CONTRACT == 1) {
                  rx1 = metal::fma(x1, costheta, -(x2 * sintheta));
                  rx2 = metal::fma(x1, sintheta, x2 * costheta);
                } else if (CONTRACT == 0) {
                  #pragma clang fp contract(off)
                  rx1 = x1 * costheta - x2 * sintheta;
                  rx2 = x1 * sintheta + x2 * costheta;
                } else {
                  rx1 = x1 * costheta - x2 * sintheta;
                  rx2 = x1 * sintheta + x2 * costheta;
                }
                out[d] = static_cast<T>(rx1);
                out[d + HALF] = static_cast<T>(rx2);
              }
            }
            \(KernelScratch.clear("normed"))
            """,
        ensureRowContiguous: false)

    /// Dedicated paired 8-row Q/K norm + RoPE kernel writing `[2, H, 4, D]`
    /// directly without modifying single-window `kernel`.
    static let pairKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_lanes_pair",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            constexpr int PAIRS = (HALF + 31) / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint L = uint(xq_shape[1]);
            uint row = threadgroup_position_in_grid.z;
            const uint total_q = uint(xq_shape[0]) * uint(HQ) * uint(L);
            const bool is_q = row < total_q;
            if (!is_q) { row -= total_q; }
            const uint heads = is_q ? uint(HQ) : uint(HK);
            const uint l = row % uint(L);
            const uint h = (row / uint(L)) % heads;
            const uint b = row / (uint(L) * heads);
            const int64_t base = is_q
                ? b * xq_strides[0] + l * xq_strides[1] + h * xq_strides[2]
                : b * xk_strides[0] + l * xk_strides[1] + h * xk_strides[2];
            const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
            const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
            const float pos_l = static_cast<float>(int(l) + offset);
            float cs[PAIRS];
            float sn[PAIRS];
            for (int p = 0; p < PAIRS; ++p) {
              const int d = p * 32 + int(lane);
              float dd = static_cast<float>(d) / static_cast<float>(HALF);
              float inv_freq = metal::precise::exp2(-dd * log_base[0]);
              float L_ = 1.0f * pos_l;
              float theta = L_ * inv_freq;
              cs[p] = metal::fast::cos(theta);
              sn[p] = metal::fast::sin(theta);
            }
            const device T* xr = (is_q ? xq : xk) + base;
            const device T* wr = is_q ? wq : wk;
            const int64_t wstep = is_q ? wq_strides[0] : wk_strides[0];
            alignas(16) threadgroup T normed[ROT];
            float values[BLOCKS * N_READS];
            float wpre[BLOCKS * N_READS];
            if (step == 1 && (reinterpret_cast<ulong>(xr) & 7ul) == 0) {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                const vec<T, 4> v4 =
                    *(const device vec<T, 4>*)(xr + blk * 32 * N_READS + int(lane) * N_READS);
                for (int i = 0; i < N_READS; ++i) values[blk * N_READS + i] = static_cast<float>(v4[i]);
              }
            } else {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  values[blk * N_READS + i] = static_cast<float>(xr[idx * step]);
                }
              }
            }
            if (wstep == 1 && (reinterpret_cast<ulong>(wr) & 7ul) == 0) {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                const vec<T, 4> w4 =
                    *(const device vec<T, 4>*)(wr + blk * 32 * N_READS + int(lane) * N_READS);
                for (int i = 0; i < N_READS; ++i) wpre[blk * N_READS + i] = static_cast<float>(w4[i]);
              }
            } else {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  wpre[blk * N_READS + i] = static_cast<float>(wr[idx * wstep]);
                }
              }
            }
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const float v = values[blk * N_READS + i];
                  const float squared = v * v;
                  total = squared + total;
                }
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            const uint orow = (l >> 2) * heads * 4u + h * 4u + (l & 3u);
            device T* out = (is_q ? yq : yk) + size_t(orow) * D;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float n = values[blk * N_READS + i] * inv;
                  const float scale = 1.0f + wpre[blk * N_READS + i];
                  const T nv = static_cast<T>(n * scale);
                  if (idx < ROT) {
                    normed[idx] = nv;
                  } else {
                    out[idx] = nv;
                  }
                }
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = 0; p < PAIRS; ++p) {
              const int d = p * 32 + int(lane);
              if (d < HALF) {
                const float costheta = cs[p];
                const float sintheta = sn[p];
                float x1 = static_cast<float>(normed[d]);
                float x2 = static_cast<float>(normed[d + HALF]);
                float rx1;
                float rx2;
                if (CONTRACT == 1) {
                  rx1 = metal::fma(x1, costheta, -(x2 * sintheta));
                  rx2 = metal::fma(x1, sintheta, x2 * costheta);
                } else if (CONTRACT == 0) {
                  #pragma clang fp contract(off)
                  rx1 = x1 * costheta - x2 * sintheta;
                  rx2 = x1 * sintheta + x2 * costheta;
                } else {
                  rx1 = x1 * costheta - x2 * sintheta;
                  rx2 = x1 * sintheta + x2 * costheta;
                }
                out[d] = static_cast<T>(rx1);
                out[d + HALF] = static_cast<T>(rx2);
              }
            }
            \(KernelScratch.clear("normed"))
            """,
        ensureRowContiguous: false)

    /// Load-time comparison with the stock launch on one attention layer's
    /// q/k norm weights (`Qwen4ExpTextModel.prepare`).
    static func preCheck(_ layer: Qwen4ExpAttention?) {
        guard enabled, Qwen4ExpQSAQKKernel.isEnabled, let layer, layer.rope is RoPE,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let heads = layer.attentionHeads
        let kvHeads = layer.kvHeads
        let dimensions = layer.headDim
        verified = qwen4PromptLaunchMatches("qwen4-qsa-qk-lanes") {
            var differing = 0
            var seed: UInt64 = 900
            for (batch, length) in [(1, 1), (1, 2), (1, 3), (1, 4), (4, 1), (1, 9)] {
                seed += 4
                // q as the attention reads it: the first half of each head's
                // [query, gate] pair.
                let pair = (MLXRandom.normal(
                    [batch, length, heads, 2 * dimensions], key: MLXRandom.key(seed)) * 3)
                    .asType(layer.qNorm.weight.dtype)
                let q = pair.split(parts: 2, axis: -1)[0]
                let k = (MLXRandom.normal(
                    [batch, length, kvHeads, dimensions], key: MLXRandom.key(seed + 1)) * 3)
                    .asType(q.dtype)
                let offsets = MLXRandom.randInt(Int32(0) ..< 200_000, [batch], key: MLXRandom.key(seed + 2))
                func run(_ lanes: Bool) -> [MLXArray]? {
                    $override.withValue(lanes) {
                        Qwen4ExpQSAQKKernel.apply(
                            q: q, k: k, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                            eps: layer.qNorm.eps, offsets: offsets, rotaryDim: layer.ropeDims,
                            base: layer.ropeBase
                        ).map { [$0.queries, $0.keys] }
                    }
                }
                guard let stock = run(false), let lanes = run(true) else { return -1 }
                for (a, b) in zip(stock, lanes) {
                    guard a.shape == b.shape, a.dtype.size == 2 else { return -1 }
                    differing += notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self)
                }
            }
            return differing
        }
        if verified { preCheckFast(layer) }
    }

    private static func preCheckFast(_ layer: Qwen4ExpAttention) {
        guard fastEnvMode != .off, layer.headDim == 256, layer.ropeDims == 64,
            layer.attentionHeads % 4 == 0, layer.kvHeads % 2 == 0
        else { return }
        let dt = layer.qNorm.weight.dtype
        guard dt == .bfloat16 || dt == .float16 else { return }
        let hq = layer.attentionHeads, hk = layer.kvHeads, d = layer.headDim, rot = layer.ropeDims
        let epsA = Qwen4ExpRMSNormKernel.cachedScalar(layer.qNorm.eps), lbA = Qwen4ExpRMSNormKernel.cachedScalar(log2(layer.ropeBase))
        let qW = layer.qNorm.weight, kW = layer.kNorm.weight
        func run(_ q: MLXArray, _ k: MLXArray, _ o: MLXArray, _ pair: Bool, _ qg: Int) -> [MLXArray] {
            let b = q.dim(0), l = q.dim(1), sh = pair ? [[2, hq, 4, d], [2, hk, 4, d]] : [[b, hq, l, d], [b, hk, l, d]]
            let base: [(String, any KernelTemplateArg)] = [("T", dt), ("D", d), ("HQ", hq), ("HK", hk), ("ROT", rot), ("CONTRACT", 2)]
            if qg == 0 {
                return (pair ? pairKernel : kernel)([q, k, qW, kW, epsA, o, lbA], template: base, grid: (32, 1, b * l * (hq + hk)), threadGroup: (32, 1, 1), outputShapes: sh, outputDTypes: [dt, dt])
            }
            return fastGrpKernel([q, k, qW, kW, epsA, o, lbA], template: base + [("PAIR_OUT", pair), ("QG", qg)], grid: (32, 1, fastGridZ(batch: b, length: l, queryHeads: hq, keyHeads: hk, qg: qg)), threadGroup: (32, 1, 1), outputShapes: sh, outputDTypes: [dt, dt])
        }
        let res: (Int, Int, Int, Int) = (try? withError { fault -> (Int, Int, Int, Int) in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var okS: Set<Int> = [], okP: Set<Int> = []
            func mk(_ len: Int, _ s: UInt64, _ sc: Float) -> (MLXArray, MLXArray) {
                ((MLXRandom.normal([1, len, hq, 2 * d], key: MLXRandom.key(s)) * sc).asType(dt).split(parts: 2, axis: -1)[0],
                 (MLXRandom.normal([1, len, hk, d], key: MLXRandom.key(s + 1)) * sc).asType(dt))
            }
            func match(_ q: MLXArray, _ k: MLXArray, _ o: MLXArray, _ pair: Bool, _ qg: Int) throws -> Bool {
                let a = run(q, k, o, pair, 0), b = run(q, k, o, pair, qg); try fault.check()
                let c0 = all(a[0].view(dtype: .uint16) .== b[0].view(dtype: .uint16)), c1 = all(a[1].view(dtype: .uint16) .== b[1].view(dtype: .uint16))
                try checkedEval(c0, c1); return c0.item(Bool.self) && c1.item(Bool.self)
            }
            for qg in [1, 2, 4] {
                var sOK = true, pOK = true
                for (i, len) in [1, 2, 4, 8, 64].enumerated() {
                    let s = UInt64(0x514b_F000 + qg * 32 + i * 4), (q, k) = mk(len, s, 2.5)
                    if !(try match(q, k, MLXRandom.randInt(Int32(0) ..< 131_000, [1], key: MLXRandom.key(s + 2)), false, qg)) { sOK = false; break }
                }
                if sOK { okS.insert(qg) }
                for (i, ov) in [0, 37, 1021].enumerated() {
                    let (q, k) = mk(8, UInt64(0x514b_F400 + qg * 32 + i * 4), 2.5)
                    if !(try match(q, k, MLXArray([Int32(ov)]), true, qg)) { pOK = false; break }
                }
                if pOK { okP.insert(qg) }
            }
            let s1 = okS.contains(1) ? 1 : 0, p1 = okP.contains(1) ? 1 : 0
            switch fastEnvMode {
            case .off: return (0, 0, 0, 0)
            case .force1: return (s1, s1, s1, p1)
            case .force2: let s2 = okS.contains(2) ? 2 : s1; return (s1, s2, s2, okP.contains(2) ? 2 : p1)
            case .force4: let s4 = okS.contains(4) ? 4 : s1; return (s1, s4, s4, okP.contains(4) ? 4 : p1)
            case .race: break
            }
            func race(_ lbl: String, _ len: Int, _ pair: Bool, _ pb: Int, _ cands: [Int]) throws -> Int {
                guard !cands.isEmpty else { return 0 }
                var qs: [MLXArray] = [], ks: [MLXArray] = [], os: [MLXArray] = []
                for idx in 0 ..< (3 * pb) {
                    let (q, k) = mk(len, UInt64(0x514b_A000 + len * 64 + (pair ? 32 : 0) + idx * 3), 1.5)
                    qs.append(q); ks.append(k); os.append(MLXArray([Int32(512 + idx * 4)]))
                }
                try checkedEval(qs + ks + os)
                var w: [MLXArray] = []
                for qg in [0] + cands { w.append(contentsOf: run(qs[0], ks[0], os[0], pair, qg)) }
                try checkedEval(w); try fault.check()
                var best = 0
                for c in cands {
                    let inc = best
                    let won = try Qwen4ExpKernelChoice.preferAlternative("\(lbl) qg=\(c) vs \(inc)", outputs: pb * 2, timeGraphConstruction: false, trials: 16, cutoff: 0.985, run: { alt, i in
                        let qg = alt ? c : inc
                        var ys: [MLXArray] = []
                        for j in 0 ..< pb { ys.append(contentsOf: run(qs[i * pb + j], ks[i * pb + j], os[i * pb + j], pair, qg)) }
                        return ys
                    })
                    try fault.check(); if won { best = c }
                }
                return best
            }
            let sC = [1, 2, 4].filter { okS.contains($0) }, pC = [1, 2, 4].filter { okP.contains($0) }
            return (
                try race("qsa qk fast L=4", 4, false, 4, okS.contains(1) ? [1] : []),
                try race("qsa qk fast L=8", 8, false, 4, sC),
                try race("qsa qk fast L=512", 512, false, 1, sC),
                try race("qsa qk fast pair8", 8, true, 4, pC)
            )
        }) ?? (0, 0, 0, 0)
        fastLock.withLock { fastNarrowQG = res.0; fastWideQG = res.1; fastPrefillQG = res.2; fastPairQG = res.3 }
        FileHandle.standardError.write(Data("[qwen4-qsa-qk-fast] qg n=\(res.0) w8=\(res.1) p8=\(res.3) pf=\(res.2)\n".utf8))
    }
}
