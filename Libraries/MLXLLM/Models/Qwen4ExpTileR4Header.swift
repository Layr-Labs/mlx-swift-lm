// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Verbatim copy of `qwen4AffineQMVHeader` (MLXLMCommon/Qwen4ExpAffineQMV.swift, internal there, so not visible from this
// module): the qmv helper functions the R=4 tile (`Qwen4ExpTileR4`) is built on. Only the Swift name differs. The
// R=4 tile checks itself at load against the one-row route, so a drifted copy keeps the stock route.
// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.

let aluCopyAffineQMVHeader = """
    using namespace metal;

    template <int bits>
    inline constexpr short qmv_pack_factor() {
        return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
    }

    template <int bits>
    inline constexpr short qmv_bytes_per_pack() {
        constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
        return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
    }

    template <typename T, int N, int bits>
    inline float qmv_load_vector(const device T* x, thread float* xt) {
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 16.0f;
                xt[i + 2] = x[i + 2] / 256.0f;
                xt[i + 3] = x[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                    + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 32.0f;
                xt[i + 2] = x[i + 2] / 4.0f;
                xt[i + 3] = x[i + 3] / 128.0f;
                xt[i + 4] = x[i + 4] / 16.0f;
                xt[i + 5] = x[i + 5] / 2.0f;
                xt[i + 6] = x[i + 6] / 64.0f;
                xt[i + 7] = x[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += x[i];
                xt[i] = x[i];
            }
        }
        return sum;
    }

    template <typename T, int N, int bits>
    inline float qmv_load_vector_bounded(
        const device T* x_row, int col, int K, thread float* xt) {
        T tmp[N];
        for (int i = 0; i < N; ++i) {
            tmp[i] = (col + i < K) ? x_row[col + i] : T(0);
        }
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 16.0f;
                xt[i + 2] = tmp[i + 2] / 256.0f;
                xt[i + 3] = tmp[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3]
                    + tmp[i + 4] + tmp[i + 5] + tmp[i + 6] + tmp[i + 7];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 32.0f;
                xt[i + 2] = tmp[i + 2] / 4.0f;
                xt[i + 3] = tmp[i + 3] / 128.0f;
                xt[i + 4] = tmp[i + 4] / 16.0f;
                xt[i + 5] = tmp[i + 5] / 2.0f;
                xt[i + 6] = tmp[i + 6] / 64.0f;
                xt[i + 7] = tmp[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 64.0f;
                xt[i + 2] = tmp[i + 2] / 16.0f;
                xt[i + 3] = tmp[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += tmp[i];
                xt[i] = tmp[i];
            }
        }
        return sum;
    }

    template <int N, int bits>
    inline float qmv_qdot(
        const device uint8_t* w,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        float accum = 0.0f;
        if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            for (int i = 0; i < N / 4; ++i) {
                accum +=
                    (xt[4 * i] * (ws[i] & 0x000f)
                     + xt[4 * i + 1] * (ws[i] & 0x00f0)
                     + xt[4 * i + 2] * (ws[i] & 0x0f00)
                     + xt[4 * i + 3] * (ws[i] & 0xf000));
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const thread float* x8 = xt + 8 * i;
                const device uint8_t* wb = w + 5 * i;
                accum += (wb[0] & 0x1f) * x8[0];
                accum += (wb[0] & 0xe0) * x8[1];
                accum += (wb[1] & 0x3) * (x8[1] * 256.0f);
                accum += (wb[1] & 0x7c) * x8[2];
                accum += (wb[1] & 0x80) * x8[3];
                accum += (wb[2] & 0xf) * (x8[3] * 256.0f);
                accum += (wb[2] & 0xf0) * x8[4];
                accum += (wb[3] & 0x1) * (x8[4] * 256.0f);
                accum += (wb[3] & 0x3e) * x8[5];
                accum += (wb[3] & 0xc0) * x8[6];
                accum += (wb[4] & 0x7) * (x8[6] * 256.0f);
                accum += (wb[4] & 0xf8) * x8[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const thread float* x4 = xt + 4 * i;
                const device uint8_t* wb = w + 3 * i;
                accum += (wb[0] & 0x3f) * x4[0];
                accum += (wb[0] & 0xc0) * x4[1];
                accum += (wb[1] & 0x0f) * (x4[1] * 256.0f);
                accum += (wb[1] & 0xf0) * x4[2];
                accum += (wb[2] & 0x03) * (x4[2] * 256.0f);
                accum += (wb[2] & 0xfc) * x4[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
        }
        return scale * accum + sum * bias;
    }
    """
