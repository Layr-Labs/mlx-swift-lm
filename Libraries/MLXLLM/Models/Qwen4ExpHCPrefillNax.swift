// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Hyper-connection prefill on the tensor units (Neural Accelerators): the up
// projection and the stream mix in one launch, after oMLX `hc_prefill_nax.py`
// (jundot/omlx, Apache-2.0). Where the mixer's canonical graph runs MLX's NAX
// quantized matmul for the up projection (`qmm_t_nax`, T >= 64 rows, below
// the Fusion tile's floor), this kernel repeats that matmul's arithmetic per
// output element (the weight dequantized as MLX does it, `T(float(scale) * q
// + float(bias))`; 16x32x16 tensor ops over 16-deep K slices in ascending
// order, accumulated in fp32 and rounded once to T) on column tiles that hold
// 16 hidden columns of all four streams. Its epilogue is `qwen4_hc_tail`'s:
// sigmoid of the rounded up value times the normed stream in T, MLX's
// col_reduce_small order, times 1/hc, so the [T, hc*H] gate never reaches
// memory and the outputs keep the canonical bits.
//
// The tile loop and the fragment helpers are transcribed from Apple MLX
// (`steel/gemm/nax.h`, `quantized_nax.h`; MIT, Copyright © 2023-2025 Apple
// Inc.) by way of oMLX. Kill: DARKBLOOM_QWEN4_HC_PREFILL_NAX=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum Qwen4ExpHCPrefillNaxInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    static func record() { lock.withLock { calls += 1 } }
    public static func snapshot() -> Int { lock.withLock { calls } }
}

enum Qwen4ExpHCPrefillNax {
    static let envFlag = "DARKBLOOM_QWEN4_HC_PREFILL_NAX"
    /// MLX takes its NAX qmm for the up projection from here on (below,
    /// qmv and the split-K variants serve the rows).
    static let minimumRows = 64

    static func isEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        guard let raw = environment[envFlag]?.trimmingCharacters(in: .whitespaces).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    /// Neural Accelerators (MLX's NAX probe: OS, architecture and build).
    static let available: Bool = {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        return GPU.gemma4ExpertQMMDiagnostics().naxAvailable
        #else
        return false
        #endif
    }()

    /// The up bank when the canonical graph would run MLX's NAX qmm on
    /// `[tokens, rows]` activations; nil otherwise.
    static func bank(_ up: Linear, tokens: Int, rows: Int, hidden: Int, hcCount: Int)
        -> QuantizedLinear?
    {
        guard isEnabled(), available, hcCount == 4, tokens >= minimumRows,
            rows % 64 == 0, hidden % 16 == 0,
            let bank = up as? QuantizedLinear,
            ObjectIdentifier(type(of: bank)) == ObjectIdentifier(QuantizedLinear.self),
            bank.bias == nil, bank.mode == .affine, bank.groupSize == 64,
            [4, 5, 6, 8].contains(bank.bits), let biases = bank.biases,
            bank.weight.dtype == .uint32, bank.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16,
            bank.weight.shape == [hcCount * hidden, rows * bank.bits / 32],
            bank.scales.shape == [hcCount * hidden, rows / 64]
        else { return nil }
        // The Fusion tile serves this projection from its row floor on.
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: tokens, inputDim: rows, outputDim: hcCount * hidden, bits: bank.bits,
                groupSize: bank.groupSize)
        {
            return nil
        }
        return bank
    }

    /// `(mixed, injection)` for `act` = silu(down / hc) `[1, T, rows]`, the
    /// normed streams `[1, T, hc*H]` and the raw inject rows `[1, T, hc]`
    /// (nil: ones, the final mixer's).
    static func upTail(
        _ act: MLXArray, up: QuantizedLinear, normed: MLXArray, injectRaw: MLXArray?, hidden: Int
    ) -> (MLXArray, MLXArray) {
        let tokens = act.dim(1)
        let rows = act.dim(2)
        let outputs = kernel(
            [
                act.reshaped([tokens, rows]), up.weight, up.scales, up.biases!,
                normed.reshaped([tokens, 4 * hidden]),
                (injectRaw ?? normed).reshaped([tokens, -1]),
            ],
            template: [
                ("T", act.dtype), ("BITS", up.bits), ("R", rows), ("H", hidden),
                ("INJECT", injectRaw != nil),
            ],
            grid: ((hidden / 16) * 128, (tokens + 63) / 64, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, tokens, hidden], [1, tokens, 4]],
            outputDTypes: [act.dtype, act.dtype])
        Qwen4ExpHCPrefillNaxInvocation.record()
        let injection =
            injectRaw == nil ? MLXArray.ones([1, tokens, 4], dtype: act.dtype) : outputs[1]
        return (outputs[0], injection)
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_hc_up_tail_nax",
        inputNames: ["act", "w", "scales", "biases", "xn", "raw"],
        outputNames: ["mixed", "inj"],
        source: source,
        // MLX appends the kernel's template line right after the header:
        // keep its trailing newline.
        header: header,
        ensureRowContiguous: true)

    static let header = #"""
        \#(ThreadgroupScratch.metalSource)
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

        using namespace metal;

        // MLX quantized_nax.h packing in 8-bit words.
        template <int bits>
        inline constexpr short hcn_pack_factor() {
          return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 8 / bits);
        }

        template <int bits>
        inline constexpr short hcn_bytes_per_pack() {
          constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
          return power_of_2_bits ? 1 : (bits == 5 ? 5 : 3);
        }

        // A 64 x 64 weight tile per 64-deep K step (one quantization group):
        // thread t dequantizes NR packs of tile row t / 2.
        template <int bits>
        struct HcnLoader {
          static constant constexpr short PF = hcn_pack_factor<bits>();
          static constant constexpr short BPP = hcn_bytes_per_pack<bits>();
          static constant constexpr short BCP = 64 / PF;
          static constant constexpr short NR = BCP * 64 / 128;
          static_assert(NR * BPP % 4 == 0, "whole 32-bit words per loader thread");
        };

        inline uint hcn_byte(thread const uint32_t* wv, int k) {
          return (wv[k >> 2] >> ((k & 3) * 8)) & 0xffu;
        }

        // MLX's dequantize() expression on the same integers.
        template <typename T, int bits>
        inline void hcn_load_w(
            const device uint8_t* src, T scale, T bias, threadgroup T* dst) {
          using L = HcnLoader<bits>;
          constexpr int NW = L::NR * L::BPP / 4;
          const float s = float(scale);
          const float b = float(bias);
          uint32_t wv[NW];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < NW; i++) {
            wv[i] = ((const device uint32_t*)src)[i];
          }
          if (bits == 4) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < NW; i++) {
              vec<T, 8> v;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; j++) {
                v[j] = static_cast<T>(s * float((wv[i] >> (4 * j)) & 0xfu) + b);
              }
              *(threadgroup vec<T, 8>*)(dst + 8 * i) = v;
            }
          } else if (bits == 8) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < NW; i++) {
              vec<T, 4> v;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; j++) {
                v[j] = static_cast<T>(s * float((wv[i] >> (8 * j)) & 0xffu) + b);
              }
              *(threadgroup vec<T, 4>*)(dst + 4 * i) = v;
            }
          } else if (bits == 5) {
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < L::NR; p++) {
              const uint w0 = hcn_byte(wv, 5 * p);
              const uint w1 = hcn_byte(wv, 5 * p + 1);
              const uint w2 = hcn_byte(wv, 5 * p + 2);
              const uint w3 = hcn_byte(wv, 5 * p + 3);
              const uint w4 = hcn_byte(wv, 5 * p + 4);
              vec<T, 8> v;
              v[0] = static_cast<T>(float(w0 & 0x1f) * s + b);
              v[1] = static_cast<T>(float(((w0 & 0xe0) >> 5) + ((w1 & 0x3) << 3)) * s + b);
              v[2] = static_cast<T>(float((w1 & 0x7c) >> 2) * s + b);
              v[3] = static_cast<T>(float(((w1 & 0x80) >> 7) + ((w2 & 0xf) << 1)) * s + b);
              v[4] = static_cast<T>(float(((w2 & 0xf0) >> 4) + ((w3 & 0x1) << 4)) * s + b);
              v[5] = static_cast<T>(float((w3 & 0x3e) >> 1) * s + b);
              v[6] = static_cast<T>(float(((w3 & 0xc0) >> 6) + ((w4 & 0x7) << 2)) * s + b);
              v[7] = static_cast<T>(float((w4 & 0xf8) >> 3) * s + b);
              *(threadgroup vec<T, 8>*)(dst + 8 * p) = v;
            }
          } else if (bits == 6) {
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < L::NR; p++) {
              const uint w0 = hcn_byte(wv, 3 * p);
              const uint w1 = hcn_byte(wv, 3 * p + 1);
              const uint w2 = hcn_byte(wv, 3 * p + 2);
              vec<T, 4> v;
              v[0] = static_cast<T>(float(w0 & 0x3f) * s + b);
              v[1] = static_cast<T>(float(((w0 >> 6) & 0x03) + ((w1 & 0x0f) << 2)) * s + b);
              v[2] = static_cast<T>(float(((w1 >> 4) & 0x0f) + ((w2 & 0x03) << 4)) * s + b);
              v[3] = static_cast<T>(float((w2 >> 2) & 0x3f) * s + b);
              *(threadgroup vec<T, 4>*)(dst + 4 * p) = v;
            }
          }
        }

        // MLX steel/gemm/nax.h: 16x16 fragment coordinates and the 16x32x16
        // multiply-accumulate (BaseNAXFrag::mma).
        inline short2 hcn_frag_coord(ushort lane) {
          const short qid = short(lane >> 2);
          const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
          const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
          return short2(fn, fm);
        }

        typedef vec<float, 8> hcn_acc;

        template <typename T>
        inline void hcn_mma(
            thread hcn_acc& c0,
            thread hcn_acc& c1,
            thread const vec<T, 8>& a,
            thread const vec<T, 8>& b0,
            thread const vec<T, 8>& b1) {
          constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
              16, 32, 16, false, true, true,
              mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
          mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
          auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
          auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
          auto ct_c = gemm_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(ct_a)>,
              metal::remove_addrspace_t<decltype(ct_b)>,
              float>();
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 8; i++) {
            ct_a[i] = a[i];
          }
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 8; i++) {
            ct_b[i] = b0[i];
            ct_b[8 + i] = b1[i];
          }
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 8; i++) {
            ct_c[i] = c0[i];
            ct_c[8 + i] = c1[i];
          }
          gemm_op.run(ct_a, ct_b, ct_c);
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 8; i++) {
            c0[i] = ct_c[i];
            c1[i] = ct_c[8 + i];
          }
        }

        // An activation fragment (rows fm, fm + 8; columns fn .. fn + 3);
        // unless FULL, rows at or past `rows` read as zero.
        template <typename T, bool FULL>
        inline vec<T, 8> hcn_load_a(const device T* src, int ld, short2 fc, int rows) {
          vec<T, 8> v;
          _Pragma("clang loop unroll(full)")
          for (short r = 0; r < 2; r++) {
            const int row = fc.y + r * 8;
            vec<T, 4> q = vec<T, 4>(0);
            if (FULL || row < rows) {
              q = *(const device vec<T, 4>*)(src + row * ld + fc.x);
            }
            v[4 * r] = q[0];
            v[4 * r + 1] = q[1];
            v[4 * r + 2] = q[2];
            v[4 * r + 3] = q[3];
          }
          return v;
        }

        template <typename T, int LD>
        inline vec<T, 8> hcn_load_b(const threadgroup T* src, short2 fc) {
          vec<T, 8> v;
          _Pragma("clang loop unroll(full)")
          for (short r = 0; r < 2; r++) {
            const vec<T, 4> q =
                *(const threadgroup vec<T, 4>*)(src + (fc.y + r * 8) * LD + fc.x);
            v[4 * r] = q[0];
            v[4 * r + 1] = q[1];
            v[4 * r + 2] = q[2];
            v[4 * r + 3] = q[3];
          }
          return v;
        }

        // One 32x32 simdgroup tile: per 64-deep K step the weight tile is
        // dequantized between two barriers, then the four 16-deep slices run
        // in ascending K order.
        template <typename T, int bits, int BKP, bool FULL>
        inline void hcn_gemm(
            thread hcn_acc (&C)[2][2],
            const device T* xa,
            int K,
            const threadgroup T* wt,
            const device uint8_t* wsrc,
            const device T* ssrc,
            const device T* bsrc,
            threadgroup T* wdst,
            short2 fc,
            int rows) {
          using L = HcnLoader<bits>;
          for (int k = 0; k < K; k += 64) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hcn_load_w<T, bits>(wsrc + k * L::BPP / L::PF, ssrc[k / 64], bsrc[k / 64], wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(disable)")
            for (short kk1 = 0; kk1 < 64; kk1 += 32) {
              vec<T, 8> A[2][2];
              vec<T, 8> B[2][2];
              _Pragma("clang loop unroll(full)")
              for (short i = 0; i < 2; i++) {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j++) {
                  A[i][j] = hcn_load_a<T, FULL>(
                      xa + (i * 16) * K + k + kk1 + j * 16, K, fc, rows - i * 16);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (short i = 0; i < 2; i++) {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j++) {
                  B[i][j] = hcn_load_b<T, BKP>(wt + (i * 16) * BKP + kk1 + j * 16, fc);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (short mm = 0; mm < 2; mm++) {
                _Pragma("clang loop unroll(full)")
                for (short kk = 0; kk < 2; kk++) {
                  hcn_mma<T>(C[mm][0], C[mm][1], A[mm][kk], B[0][kk], B[1][kk]);
                }
              }
            }
          }
        }

        // MLX's Sigmoid functor on T.
        template <typename T>
        inline T hcn_sigmoid(T x) {
          auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
          return (x < 0) ? y : 1 - y;
        }

        """#

    // Threadgroup (column tile, row tile): 64 rows x the up rows
    // {s*H + h0 + j : s < 4, j < 16}. Simdgroups 2x2 of 32x32: column half
    // 0 holds streams 0 and 1, half 1 streams 2 and 3. The epilogue is
    // `qwen4_hc_tail`'s per element; half 0 hands its partial sum over.
    static let source = #"""
                constexpr int BKP = 64 + 16 / sizeof(T);
                using L = HcnLoader<BITS>;
                constexpr int KW = R * L::BPP / L::PF;
                constexpr int KG = R / 64;
                constexpr int WIDTH = 4 * H;
                alignas(16) threadgroup T Ws[64 * BKP];
                alignas(16) threadgroup T half01[64 * 16];
                const int M = int(act_shape[0]);
                const uint t = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const ushort lane = ushort(thread_index_in_simdgroup);
                const int y_row = int(threadgroup_position_in_grid.y) * 64;
                const int h0 = int(threadgroup_position_in_grid.x) * 16;
                const int bi = (L::NR * int(t)) / L::BCP;
                const int bj = (L::NR * int(t)) % L::BCP;
                const int wrow = (bi / 16) * H + h0 + (bi % 16);
                const device uint8_t* wsrc =
                    (const device uint8_t*)w + (size_t)wrow * KW + bj * L::BPP;
                const device T* ssrc = scales + (size_t)wrow * KG;
                const device T* bsrc = biases + (size_t)wrow * KG;
                threadgroup T* wdst = Ws + bi * BKP + bj * L::PF;
                const short tm = 32 * short(sg / 2);
                const short tn = 32 * short(sg % 2);
                const short2 fc = hcn_frag_coord(lane);
                const int rows = M - (y_row + tm);
                const device T* xa = act + (size_t)(y_row + tm) * R;
                const int s0 = 2 * int(sg % 2);
                vec<T, 4> xq[2][2][2];
                for (short mm = 0; mm < 2; mm++) {
                    for (short r = 0; r < 2; r++) {
                        const int lr = mm * 16 + fc.y + r * 8;
                        const int row = lr < rows ? y_row + tm + lr : 0;
                        const device T* xr = xn + (size_t)row * WIDTH + h0 + fc.x;
                        for (short nn = 0; nn < 2; nn++) {
                            xq[mm][r][nn] = *(const device vec<T, 4>*)(xr + (s0 + nn) * H);
                        }
                    }
                }
                hcn_acc C[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
                if (y_row + 64 <= M) {
                    hcn_gemm<T, BITS, BKP, true>(
                        C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
                } else {
                    hcn_gemm<T, BITS, BKP, false>(
                        C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
                }
                // qwen4_hc_tail per element: lifted_s = T(T(sigmoid(T(up_s))) * xn_s)
                // + 0; total = lifted_0, then lifted_s + total; mean = total * 1/4.
                T zero = T(0);
                T lifted[2][2][2][4];
                for (short mm = 0; mm < 2; mm++) {
                    for (short r = 0; r < 2; r++) {
                        for (short nn = 0; nn < 2; nn++) {
                            for (short c = 0; c < 4; c++) {
                                T up = static_cast<T>(C[mm][nn][r * 4 + c]);
                                T gate = hcn_sigmoid(up);
                                T product = gate * xq[mm][r][nn][c];
                                lifted[mm][r][nn][c] = product + zero;
                            }
                        }
                    }
                }
                if (s0 == 0) {
                    for (short mm = 0; mm < 2; mm++) {
                        for (short r = 0; r < 2; r++) {
                            const int lr = mm * 16 + fc.y + r * 8;
                            for (short c = 0; c < 4; c++) {
                                T total = lifted[mm][r][0][c];
                                total = lifted[mm][r][1][c] + total;
                                half01[(tm + lr) * 16 + fc.x + c] = total;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (s0 != 0) {
                    for (short mm = 0; mm < 2; mm++) {
                        for (short r = 0; r < 2; r++) {
                            const int lr = mm * 16 + fc.y + r * 8;
                            if (lr >= rows) continue;
                            device T* op = mixed + (size_t)(y_row + tm + lr) * H + h0 + fc.x;
                            for (short c = 0; c < 4; c++) {
                                T total = half01[(tm + lr) * 16 + fc.x + c];
                                total = lifted[mm][r][0][c] + total;
                                total = lifted[mm][r][1][c] + total;
                                op[c] = total * T(0.25f);
                            }
                        }
                    }
                }
                if (INJECT && threadgroup_position_in_grid.x == 0) {
                    for (int i = int(t); i < 64 * 4; i += 128) {
                        const int row = y_row + i / 4;
                        if (row >= M) continue;
                        const int r = i % 4;
                        T value = raw[(size_t)row * 4 + r];
                        T scaled = value / T(4.0f);
                        T gate = hcn_sigmoid(scaled);
                        inj[(size_t)row * 4 + r] = T(2.0f) * gate;
                    }
                }
                threadgroup_clear(
                    thread_index_in_threadgroup, threads_per_threadgroup.x, Ws, half01);
        """#
}
