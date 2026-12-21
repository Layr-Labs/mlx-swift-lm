// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Verbatim copies of `qwen4AffineQMVMultiTokenHeader` and
// `qwen4AffineQMVTileSource` (MLXLMCommon, not visible from this module).
// The alu harness checks they equal the originals after literal dedent.
// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.

/// Copy of `qwen4AffineQMVMultiTokenHeader` (Qwen4ExpAffineQMV.swift).
let aluCopyMultiTokenHeader = """

    template <int N, int bits>
    inline void qmv_unpack(const device uint8_t* w, thread float* wf) {
        if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            for (int i = 0; i < N / 4; ++i) {
                wf[4 * i] = ws[i] & 0x000f;
                wf[4 * i + 1] = ws[i] & 0x00f0;
                wf[4 * i + 2] = ws[i] & 0x0f00;
                wf[4 * i + 3] = ws[i] & 0xf000;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const device uint8_t* wb = w + 5 * i;
                thread float* w12 = wf + 12 * i;
                w12[0] = wb[0] & 0x1f;
                w12[1] = wb[0] & 0xe0;
                w12[2] = wb[1] & 0x3;
                w12[3] = wb[1] & 0x7c;
                w12[4] = wb[1] & 0x80;
                w12[5] = wb[2] & 0xf;
                w12[6] = wb[2] & 0xf0;
                w12[7] = wb[3] & 0x1;
                w12[8] = wb[3] & 0x3e;
                w12[9] = wb[3] & 0xc0;
                w12[10] = wb[4] & 0x7;
                w12[11] = wb[4] & 0xf8;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const device uint8_t* wb = w + 3 * i;
                thread float* w6 = wf + 6 * i;
                w6[0] = wb[0] & 0x3f;
                w6[1] = wb[0] & 0xc0;
                w6[2] = wb[1] & 0x0f;
                w6[3] = wb[1] & 0xf0;
                w6[4] = wb[2] & 0x03;
                w6[5] = wb[2] & 0xfc;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) wf[i] = w[i];
        }
    }

    /// `qmv_unpack` with the 6- and 8-bit values converted through half
    /// (`ushort -> half -> float`) instead of straight integer to float, which
    /// takes the conversion off the integer-to-float pipe. Exact: a masked
    /// 6-bit value is at most 0xfc (252) and an 8-bit value at most 255, both
    /// far below 2048, so every one is representable in half (11-bit
    /// significand) and the float is the same. Other widths: unchanged code.
    template <int N, int bits>
    inline void qmv_unpack_h(const device uint8_t* w, thread float* wf) {
        if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const device uint8_t* wb = w + 3 * i;
                thread float* w6 = wf + 6 * i;
                w6[0] = float(half(ushort(wb[0] & 0x3f)));
                w6[1] = float(half(ushort(wb[0] & 0xc0)));
                w6[2] = float(half(ushort(wb[1] & 0x0f)));
                w6[3] = float(half(ushort(wb[1] & 0xf0)));
                w6[4] = float(half(ushort(wb[2] & 0x03)));
                w6[5] = float(half(ushort(wb[2] & 0xfc)));
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) wf[i] = float(half(ushort(w[i])));
        } else {
            qmv_unpack<N, bits>(w, wf);
        }
    }

    /// Floats `qmv_unpack` writes for N values.
    template <int N, int bits>
    inline constexpr int qmv_unpacked_count() {
        return bits == 5 ? N / 8 * 12 : (bits == 6 ? N / 4 * 6 : N);
    }

    template <int N, int bits>
    inline float qmv_qdot_unpacked(
        const thread float* wf,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        float accum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N / 4; ++i) {
                accum +=
                    (xt[4 * i] * wf[4 * i]
                     + xt[4 * i + 1] * wf[4 * i + 1]
                     + xt[4 * i + 2] * wf[4 * i + 2]
                     + xt[4 * i + 3] * wf[4 * i + 3]);
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const thread float* x8 = xt + 8 * i;
                const thread float* w12 = wf + 12 * i;
                accum += w12[0] * x8[0];
                accum += w12[1] * x8[1];
                accum += w12[2] * (x8[1] * 256.0f);
                accum += w12[3] * x8[2];
                accum += w12[4] * x8[3];
                accum += w12[5] * (x8[3] * 256.0f);
                accum += w12[6] * x8[4];
                accum += w12[7] * (x8[4] * 256.0f);
                accum += w12[8] * x8[5];
                accum += w12[9] * x8[6];
                accum += w12[10] * (x8[6] * 256.0f);
                accum += w12[11] * x8[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const thread float* x4 = xt + 4 * i;
                const thread float* w6 = wf + 6 * i;
                accum += w6[0] * x4[0];
                accum += w6[1] * x4[1];
                accum += w6[2] * (x4[1] * 256.0f);
                accum += w6[3] * x4[2];
                accum += w6[4] * (x4[2] * 256.0f);
                accum += w6[5] * x4[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * wf[i];
        }
        return scale * accum + sum * bias;
    }
    """

/// Copy of `qwen4AffineQMVTileSource` (Qwen4ExpTileQMV.swift).
let aluCopyTileSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int WPT = qmv_unpacked_count<VPT, BITS>();
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int R = ROWS;
    constexpr int TC = TOKENS_PER_TG;
    constexpr int BN = 2 * R;
    static_assert(K_SIZE % BLOCK == 0, "whole blocks only");
    constexpr bool N_TAIL = (N_SIZE % BN) != 0;
    uint n_tile = threadgroup_position_in_grid.z;
    uint chunk = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int out_row = int(n_tile) * BN + int(sg) * R;
    if (N_TAIL && out_row >= N_SIZE) {
      return;
    }
    const int rows_here = N_TAIL ? min(R, N_SIZE - out_row) : R;
    int in_vec_size_w = K_SIZE * BP / PF;
    int in_vec_size_g = K_SIZE / GS;
    const device uint8_t* ws = (const device uint8_t*)w
        + out_row * in_vec_size_w + int(lane) * PPT * BP;
    auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    const device T* xp = x + int(chunk) * TC * K_SIZE + int(lane) * VPT;
    const int count = PARTIAL ? min(TC, int(tokens) - int(chunk) * TC) : TC;
    float result[TC][R];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TC; ++t) {
      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < R; ++row) result[t][row] = 0.0f;
    }
    for (int k = 0; k < K_SIZE; k += BLOCK) {
      float xv[TC][VPT];
      float sums[TC];
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < TC; ++t) {
        if (!PARTIAL || t < count) {
          sums[t] = qmv_load_vector<T, VPT, BITS>(xp + t * K_SIZE, xv[t]);
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < R; ++row) {
        if (row < rows_here) {
          float wf[WPT];
          qmv_unpack<VPT, BITS>(ws + row * in_vec_size_w, wf);
          const float s = float(sc[row * in_vec_size_g]);
          const float b = float(bs[row * in_vec_size_g]);
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            if (!PARTIAL || t < count) {
              result[t][row] += qmv_qdot_unpacked<VPT, BITS>(wf, xv[t], s, b, sums[t]);
            }
          }
        }
      }
      ws += BLOCK * BP / PF;
      sc += BLOCK / GS;
      bs += BLOCK / GS;
      xp += BLOCK;
    }
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TC; ++t) {
      if (PARTIAL && t >= count) {
        break;
      }
      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < R; ++row) {
        int n = out_row + row;
        float r = simd_sum(result[t][row]);
        if (lane == 0 && row < rows_here) {
          y[(int(chunk) * TC + t) * N_SIZE + n] = T(r);
        }
      }
    }
    """

/// `aluCopyTileSource` with the half-pipe unpack (`qmv_unpack_h`).
let aluCopyTileHalfSource = aluCopyTileSource.replacingOccurrences(
    of: "qmv_unpack<VPT, BITS>", with: "qmv_unpack_h<VPT, BITS>")
