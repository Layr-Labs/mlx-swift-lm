// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Direct pairs from the original A3B banks. Inspired by the four-row loads
// of akki-rock05's dcdb138e, without a second bank or a packing pass.
// DARKBLOOM_QWEN4_MOE_FRONT_WORDS=0 excludes both layouts.

import MLX
import MLXLMCommon

extension Qwen4ExpExpertFront {
    static let wordsEnabled =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_FRONT_WORDS") && Qwen4ExpRouteOnce.enabled
        && Qwen4ExpAffineQMV.isEnabled()
        && Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8) == 1

    // eligible() already checked bits, groups, weight shapes and activation geometry.
    func wordProducts(_ x: MLXArray, shuffle: Bool) -> Output? {
        func valid(_ bank: Packed, _ shape: [Int]) -> Bool {
            bank.weight.dtype == .uint32 && bank.scales.dtype == .bfloat16
                && bank.biases.dtype == .bfloat16 && bank.scales.shape == shape
                && bank.biases.shape == shape
        }
        let rows = x.dim(1)
        guard Self.wordsEnabled, (2 ... 4).contains(rows),
            valid(gate, [512, 16]), valid(up, [512, 16]), valid(gateLogit, [1, 32]),
            valid(routed, [256, 1024, 32]), let route = Qwen4ExpRouteOnce.apply(logits),
            route.ids.shape == [rows, 8], route.ids.dtype == .uint32,
            route.scores.shape == [rows, 8], route.scores.dtype == .bfloat16
        else { return nil }
        let out = Self.project(
            x, gate, up, gateLogit, routed, ids: route.ids, shuffle: shuffle)
        guard out.count == 3 else { return nil }
        return (out[0], out[1], out[2], route.ids, route.scores)
    }

    static let wordsCompactEnabled = Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_MOE_FRONT_WORDS_COMPACT")

    private static func project(
        _ x: MLXArray, _ gate: Packed, _ up: Packed, _ gateLogit: Packed, _ routed: Packed,
        ids: MLXArray, shuffle: Bool
    ) -> [MLXArray] {
        let rows = x.dim(1)
        let compact = wordsCompactEnabled
        return (compact ? compactWordKernel : wordKernel)(
            [
                x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                gateLogit.weight, gateLogit.scales, gateLogit.biases,
                routed.weight, routed.scales, routed.biases, ids,
            ],
            template: [("T", DType.bfloat16), ("W", rows), ("SHUFFLE", shuffle)],
            grid: (32, 2, 128 + 1 + (compact ? 256 : 64) * 8 * rows), threadGroup: (32, 2, 1),
            outputShapes: [[1, rows, 512], [1, rows, 1], [rows * 8, 512]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
    }

    // One active lane with sum = dot = 1 + 2^-23. With scale 1.5 and bias
    // -1.5, the two possible contractions give opposite residuals (±2^-24).
    // No contraction gives zero. Alternate which projection cancels so that
    // SwiGLU cannot mask a difference. All slots index the one synthetic expert.
    static func contractionMatches(rows: Int, shuffle: Bool) throws -> Bool {
        var values = [Float](repeating: 0, count: rows * 2048)
        for t in 0 ..< rows {
            let i = t * 2048 + (t % 2) * 2
            values[i] = 1
            values[i + 1] = 0x1p-23
        }
        let x = MLXArray(values).reshaped(1, rows, 2048).asType(.bfloat16)
        let ids = MLXArray.zeros([rows, 8], dtype: .uint32)
        func bank(_ shape: [Int], _ pattern: MLXArray, _ bits: Int, _ gs: Int) -> Packed {
            let groups = Array(shape.dropLast()) + [2048 / gs]
            return (
                MLXArray.full(shape, values: pattern, dtype: .uint32),
                MLXArray.full(groups, values: MLXArray(Float(1.5)), dtype: .bfloat16),
                MLXArray.full(groups, values: MLXArray(Float(-1.5)), dtype: .bfloat16), bits, gs
            )
        }
        let g = bank([512, 512], MLXArray(UInt32(0x0202_0101)), 8, 128)
        let u = bank([512, 512], MLXArray(UInt32(0x0101_0202)), 8, 128)
        let l = bank([1, 512], MLXArray(UInt32(0x0101_0101)), 8, 64)
        let pattern = (0 ..< 1024).map { UInt32($0 < 512 ? 0x2211_2211 : 0x1122_1122) }
        let r = bank([1, 1024, 256], MLXArray(pattern).reshaped(1, 1024, 1), 4, 64)
        guard
            let ref = Qwen4ExpAffineQMV.tryMoEFront(
                x: x, gate: g, up: u, gateLogit: l, routedGateUp: r, indices: ids, topK: 8,
                rowsAdjacent: true)
        else { return false }
        let want = [ref.swiglu, ref.gateLogit, ref.routed]
        let got = project(x, g, u, l, r, ids: ids, shuffle: shuffle)
        return try matches(want, got)
    }

    private static let wordKernel = MLXFast.metalKernel(
        name: "qwen4_front_words",
        inputNames: [
            "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "w_r", "s_r", "b_r", "idx",
        ],
        outputNames: ["y", "yl", "yr"], source: wordSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + wordHeader + "\n",
        ensureRowContiguous: true)

    private static let compactWordKernel = MLXFast.metalKernel(
        name: "qwen4_front_words_compact",
        inputNames: [
            "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "w_r", "s_r", "b_r", "idx",
        ],
        outputNames: ["y", "yl", "yr"],
        source: wordSource
            .replacingOccurrences(of: "const uint n = (task - 129) / (8 * W) * 8 + sg * 4;",
                with: "const uint n = (task - 129) / (8 * W) * 2 + sg;")
            .replacingOccurrences(of: "front_words<T, 4, 4, 1, SHUFFLE>(",
                with: "front_words<T, 4, 1, 1, SHUFFLE>("),
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + compactWordHeader + "\n",
        ensureRowContiguous: true)

    /// Zero-spill `51-60 GPR` header derived from `wordHeader` (`col`/`t` unroll(disable),
    /// streaming per `r` instead of hoisting `words[2*P]`+`scales`+`biases`).
    private static let compactWordHeader: String = {
        let lo = "  for (uint col = 0; col < 2048; col += 32 * VPT) {"
        let hi = "  #pragma unroll\n  for (uint t = 0; t < ROWS; ++t) {"
        guard let a = wordHeader.range(of: lo), let b = wordHeader.range(of: hi) else { return wordHeader }
        return String(wordHeader[..<a.lowerBound]) + """
  #pragma clang loop unroll(disable)
  for (uint col = 0; col < 2048; col += 32 * VPT) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < P; ++r) {
      const uint w = (n + r) * WORDS + col * BITS / 32 + lane * 2;
      const uint2 wg_w = uint2(*(const device packed_uint2*)(wg + w));
      const uint2 wu_w = uint2(*(const device packed_uint2*)(wu + w));
      const uint g = r * GROUPS + (col + lane * VPT) / GS;
      float scg, bsg, scu, bsu;
      if (SHUFFLE) {
        const uint j = r * GROUPS / 32;
        const auto gval = as_type<vec<T, 2>>(simd_shuffle(pairs[0][j], ushort(g % 32)));
        scg = float(gval.x); bsg = float(gval.y);
        const auto uval = as_type<vec<T, 2>>(simd_shuffle(pairs[1][j], ushort(g % 32)));
        scu = float(uval.x); bsu = float(uval.y);
      } else {
        const uint i = n * GROUPS + g;
        scg = float(sg[i]); bsg = float(bg[i]); scu = float(su[i]); bsu = float(bu[i]);
      }
      #pragma clang loop unroll(disable)
      for (uint t = 0; t < ROWS; ++t) {
        float xv[VPT];
        const device T* xp = x + t * 2048 + col + lane * VPT;
        const float sum = BITS == 4 ? dedup_stock_load_vector_4<T, VPT>(xp, xv)
                                    : dedup_qmv_load_vector<T, VPT, 8>(xp, xv);
        acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>((const thread uint8_t*)&wg_w, xv, scg, bsg, sum);
        acc[t][P + r] += dedup_qmv_qdot_bytes<VPT, BITS>((const thread uint8_t*)&wu_w, xv, scu, bsu, sum);
      }
    }
  }
""" + String(wordHeader[b.lowerBound...])
    }()

    private static let wordHeader = """
        static_assert(alignof(packed_uint2) == 4, "scalar-aligned weight pairs");

        // A SIMD group owns P gate rows and the matching P up rows. It needs
        // no threadgroup exchange. The shared rows serve all W input tokens.
        template <typename T, int BITS, int P, int ROWS, bool SHUFFLE>
        inline void front_words(
            const device T* x, const device uint* wg, const device T* sg, const device T* bg,
            const device uint* wu, const device T* su, const device T* bu,
            uint n, uint lane, device T* out) {
          constexpr uint VPT = 64 / BITS;
          constexpr uint GS = BITS == 4 ? 64 : 128;
          constexpr uint GROUPS = 2048 / GS;
          constexpr uint WORDS = 2048 * BITS / 32;
          constexpr uint STRIPES = P * GROUPS / 32;
          float acc[ROWS][2 * P] = {};

          // Optional distributed cache: a lane holds the original BF16 pair
          // for one group per stripe. Each stripe spans one W4 or two W8 rows.
          uint pairs[2][STRIPES];
          if (SHUFFLE) {
            #pragma unroll
            for (uint j = 0; j < STRIPES; ++j) {
              const uint i = n * GROUPS + 32 * j + lane;
              pairs[0][j] = as_type<uint>(vec<T, 2>(sg[i], bg[i]));
              pairs[1][j] = as_type<uint>(vec<T, 2>(su[i], bu[i]));
            }
          }
          for (uint col = 0; col < 2048; col += 32 * VPT) {
            uint2 words[2 * P];
            float scales[2 * P], biases[2 * P];
            #pragma unroll
            for (uint r = 0; r < P; ++r) {
              const uint w = (n + r) * WORDS + col * BITS / 32 + lane * 2;
              words[r] = uint2(*(const device packed_uint2*)(wg + w));
              words[P + r] = uint2(*(const device packed_uint2*)(wu + w));
              const uint g = r * GROUPS + (col + lane * VPT) / GS;
              if (SHUFFLE) {
                const uint j = r * GROUPS / 32;
                const auto gval = as_type<vec<T, 2>>(simd_shuffle(pairs[0][j], ushort(g % 32)));
                scales[r] = float(gval.x); biases[r] = float(gval.y);
                const auto uval = as_type<vec<T, 2>>(simd_shuffle(pairs[1][j], ushort(g % 32)));
                scales[P + r] = float(uval.x); biases[P + r] = float(uval.y);
              } else {
                const uint i = n * GROUPS + g;
                scales[r] = float(sg[i]); biases[r] = float(bg[i]);
                scales[P + r] = float(su[i]); biases[P + r] = float(bu[i]);
              }
            }
            #pragma unroll
            for (uint t = 0; t < ROWS; ++t) {
              float xv[VPT];
              const device T* xp = x + t * 2048 + col + lane * VPT;
              // Routed gate/up widens BEFORE the four-term activation sums.
              const float sum = BITS == 4 ? dedup_stock_load_vector_4<T, VPT>(xp, xv)
                                          : dedup_qmv_load_vector<T, VPT, 8>(xp, xv);
              #pragma unroll
              for (uint r = 0; r < 2 * P; ++r) {
                acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                    (const thread uint8_t*)&words[r], xv,
                    scales[r], biases[r], sum);
              }
            }
          }
          #pragma unroll
          for (uint t = 0; t < ROWS; ++t) {
            #pragma unroll
            for (uint r = 0; r < P; ++r) {
              const T g = T(simd_sum(acc[t][r]));
              const T u = T(simd_sum(acc[t][P + r]));
              if (lane == 0) {
                const T a = g * DedupSharedSigmoid()(g);
                out[t * 512 + n + r] = a * u;
              }
            }
          }
        }
        """

    private static let wordSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint task = threadgroup_position_in_grid.z;
        if (task < 128) {
          front_words<T, 8, 2, W, SHUFFLE>(
              x, w_g, s_g, b_g, w_u, s_u, b_u, task * 4 + sg * 2, lane, y);
        } else if (task == 128) {
          // The single shared gate logit has one pack per lane, not two.
          for (uint t = sg; t < W; t += 2) {
            float acc = 0.0f;
            for (uint col = lane * 4; col < 2048; col += 128) {
              float xv[4];
              const float sum = dedup_qmv_load_vector<T, 4, 8>(x + t * 2048 + col, xv);
              const uint word = w_l[col / 4];
              acc += dedup_qmv_qdot_bytes<4, 8>(
                  (const thread uint8_t*)&word, xv, float(s_l[col / 64]), float(b_l[col / 64]), sum);
            }
            const T value = T(simd_sum(acc));
            if (lane == 0) yl[t] = value;
          }
        } else {
          // Visit the same output tile across all slots before advancing.
          const uint slot = (task - 129) % (8 * W);
          const uint n = (task - 129) / (8 * W) * 8 + sg * 4;
          const uint base = idx[slot] * 1024;
          front_words<T, 4, 4, 1, SHUFFLE>(
              x + (slot / 8) * 2048,
              w_r + base * 256, s_r + base * 32, b_r + base * 32,
              w_r + (base + 512) * 256, s_r + (base + 512) * 32, b_r + (base + 512) * 32,
              n, lane, yr + slot * 512);
        }
        """
}
