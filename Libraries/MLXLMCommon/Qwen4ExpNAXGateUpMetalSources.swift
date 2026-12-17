// SPDX-License-Identifier: Apache-2.0 AND MIT
// Qwen4 (qwen4_moe A3B) sorted expert GEMMs on the tensor units: an adaptation
// of oMLX's m5_gather_qmm_nax (jundot/omlx #3995 47876fbc, SwiGLU epilogue
// #4022 d6dbc997, row map #4029) to A3B's 4-bit g64 affine banks. The NAX tile
// primitives (BaseNAXFrag, NAXTile, tile_matmad_nax) and the one-threadgroup
// tile scan are the package's pinned copies in MiMoV26NAXMetalSources (Apple
// MIT notice there; the NAX primitives are line-identical to our MLX fork's
// steel/gemm/nax.h at 72dffa2d). oMLX notice/license: docs/mimo-v26/LICENSE-OMLX.
//
// Per output element this issues the tensor ops of our MLX fork's sorted
// kernel (affine_gather_qmm_rhs_nax, the path the A3B prefill takes today):
// the weight tile dequantized like MLX (fp32 `scale * q + bias` rounded once to
// the activation dtype), 16x32x16 multiply-accumulates over the same 16-row
// activation fragments in the same K order (64-deep K steps of two 32-deep
// sub-steps), fp32 accumulators rounded once at the store. Only the schedule
// around them changes (tile cut, barriers, grid layout, where the activation
// rows are read from, what happens after the rounding).

enum Qwen4ExpNAXGateUpMetalSources {
    static let header = #"""
        using namespace metal;
        using namespace mlx::steel;

        namespace qwen4_gqmm {

        STEEL_CONST int kBM = 64;
        STEEL_CONST int kBN = 64;
        STEEL_CONST int kBK = 64;
        STEEL_CONST int kWM = 2;
        STEEL_CONST int kWN = 2;
        STEEL_CONST int kThreads = kWM * kWN * 32;
        STEEL_CONST short kSK = 32;
        STEEL_CONST short kSM = kBM / kWM;
        STEEL_CONST short kSN = kBN / kWN;
        STEEL_CONST short kTM = kSM / 16;
        STEEL_CONST short kTN = kSN / 16;
        // Affine 4-bit, group 64: every loader thread dequantizes kVPT
        // consecutive values of one weight row per K step (one group).
        STEEL_CONST int kGS = 64;
        STEEL_CONST int kVPT = kBN * kBK / kThreads;
        STEEL_CONST int kTPR = kBK / kVPT;
        STEEL_CONST int kWords = kVPT / 8;
        static_assert(kGS % kVPT == 0, "one group per loader thread and K step");
        static_assert(kWords * 8 == kVPT, "whole packed words per loader thread");
        static_assert(kTN == 2, "paired 16x32x16 tensor ops");

        // The pinned MLX functors of the compiled silu(gate) * up (our MLX fork
        // 72dffa2d, unary_ops.h Sigmoid and binary_ops.h Multiply), renamed.
        struct Qwen4NAXSigmoid {
          template <typename T>
          T operator()(T x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        struct Qwen4NAXMultiply {
          template <typename T>
          T operator()(T x, T y) thread {
            return x * y;
          }
        };

        // Weight-tile loader. Thread lid owns tile row lid / kTPR and the kVPT
        // values from column (lid % kTPR) * kVPT of each 64-deep K step. Plain
        // tiles hold weight rows col_block * 64 + r. SwiGLU tiles (a fused
        // [gate; up] bank of N = 2 n rows) hold 16-row blocks alternating the
        // gate and up rows of the same 16 outputs: block b of 4 is row
        // (b & 1) * n + col_block * 32 + (b >> 1) * 16 + r % 16.
        template <typename T, bool EPI>
        struct AffineTileLoader {
          const device uint32_t* src;
          const device T* scales;
          const device T* biases;
          const short row;
          const short col;
          uint32_t raw[kWords];
          float s;
          float b;

          METAL_FUNC AffineTileLoader(
              const device uint32_t* w,
              const device T* scales_,
              const device T* biases_,
              const uint expert,
              const int N,
              const int K,
              const int col_block,
              const uint lid) thread
              : row(short(lid / kTPR)), col(short((lid % kTPR) * kVPT)) {
            int r;
            if constexpr (EPI) {
              const int blk = row / 16;
              r = (blk & 1) * (N / 2) + col_block * (kBN / 2) + (blk >> 1) * 16 +
                  (row & 15);
            } else {
              r = col_block * kBN + row;
            }
            const size_t wr = size_t(expert) * size_t(N) + size_t(r);
            src = w + wr * size_t(K / 8) + col / 8;
            scales = scales_ + wr * size_t(K / kGS);
            biases = biases_ + wr * size_t(K / kGS);
          }

          METAL_FUNC void fetch(const int kb) thread {
            const device uint32_t* p = src + kb * (kBK / 8);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kWords; i++) {
              raw[i] = p[i];
            }
            const int g = (kb * kBK + col) / kGS;
            s = float(scales[g]);
            b = float(biases[g]);
          }

          METAL_FUNC void store(threadgroup T* Ws) const thread {
            constexpr int BKP = kBK + 16 / sizeof(T);
            threadgroup T* dst = Ws + row * BKP + col;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kWords; i++) {
              vec<T, 8> v;
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < 8; j++) {
                v[j] = static_cast<T>(s * float((raw[i] >> (4 * j)) & 0xfu) + b);
              }
              *(threadgroup vec<T, 8>*)(dst + i * 8) = v;
            }
          }
        };

        // One single-expert tile of up to kBM sorted rows x 64 weight rows.
        // DB: double-buffered weight tiles (one barrier per K step) instead of
        // MLX's single buffer between two barriers. ROW_MAP: activation row i of
        // the tile is token row row_map[i] of x instead of row i of a replicated
        // copy. EPI: the fused [gate; up] bank with silu(gate) * up applied after
        // the two projections are rounded where the plain store rounds them.
        // Activation fragments are read straight from device memory; rows past
        // the tile are clamped to its last row and never stored; 16-row fragments
        // without rows are skipped.
        template <typename T, bool DB, bool ROW_MAP, bool EPI>
        METAL_FUNC void gather_tile(
            const device T* x,
            const device uint32_t* w,
            const device T* scales,
            const device T* biases,
            const device uint32_t* tiles,
            const device uint32_t* row_map,
            device T* y,
            const int N,
            const int K,
            const int tile,
            const int col_block,
            threadgroup T* Ws,
            const uint sgid,
            const uint lane) {
          constexpr int BKP = kBK + 16 / sizeof(T);
          constexpr int kTile = kBN * BKP;
          const uint4 desc = *((const device uint4*)tiles + tile);
          const int row_start = int(desc.x);
          const uint expert = desc.y;
          const int tile_rows = int(desc.z);
          const int K_it = K / kBK;

          AffineTileLoader<T, EPI> loader(
              w, scales, biases, expert, N, K, col_block, sgid * 32 + lane);

          const int m0 = kSM * int(sgid / kWN);
          const int rows = min(int(kSM), tile_rows - m0);
          const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
          const short2 sc = BaseNAXFrag::get_coord();
          size_t x_off[kTM][2];
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kTM; i++) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; h++) {
              size_t off = 0;
              if (rows > 0) {
                const int r = min(int(i * 16 + sc.y + h * 8), rows - 1);
                const int sorted_row = row_start + m0 + r;
                const size_t xr =
                    ROW_MAP ? size_t(row_map[sorted_row]) : size_t(sorted_row);
                off = xr * size_t(K) + size_t(sc.x);
              }
              x_off[i][h] = off;
            }
          }
          const threadgroup T* wsg = Ws + (sgid % kWN) * kSN * BKP;

          NAXTile<float, kTM, kTN> D;
          D.clear();

          auto k_step = [&](const threadgroup T* wb, const int kb) {
            STEEL_PRAGMA_NO_UNROLL
            for (short kk1 = 0; kk1 < kBK; kk1 += kSK) {
              NAXTile<T, kTN, 2> Btile;
              Btile.template load<T, BKP, 1>(wb + kk1);
              const int k = kb * kBK + kk1;
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < kTM; i++) {
                if (i < m_frags) {
                  NAXTile<T, 1, 2> Atile;
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    const device T* xp = x + x_off[i][h] + k;
                    const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
                    const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; c++) {
                      Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
                      Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
                    }
                  }
                  STEEL_PRAGMA_UNROLL
                  for (short kk = 0; kk < 2; kk++) {
                    BaseNAXFrag::mma(
                        D.frag_at(i, 0),
                        D.frag_at(i, 1),
                        Atile.frag_at(0, kk),
                        metal::bool_constant<false>{},
                        Btile.frag_at(0, kk),
                        Btile.frag_at(1, kk),
                        metal::bool_constant<true>{});
                  }
                }
              }
            }
          };

          if constexpr (DB) {
            loader.fetch(0);
            loader.store(Ws);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kb = 0; kb < K_it; kb++) {
              const bool more = kb + 1 < K_it;
              if (more) {
                loader.fetch(kb + 1);
              }
              k_step(wsg + (kb & 1) * kTile, kb);
              if (more) {
                loader.store(Ws + ((kb + 1) & 1) * kTile);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
          } else {
            for (int kb = 0; kb < K_it; kb++) {
              threadgroup_barrier(mem_flags::mem_threadgroup);
              loader.fetch(kb);
              loader.store(Ws);
              threadgroup_barrier(mem_flags::mem_threadgroup);
              k_step(wsg, kb);
            }
          }

          if (rows <= 0) {
            return;
          }
          if constexpr (EPI) {
            const int NO = N / 2;
            NAXTile<T, kTM, 1> act;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kTM; i++) {
              STEEL_PRAGMA_UNROLL
              for (short e = 0; e < BaseNAXFrag::kElemsPerFrag; e++) {
                const T g = static_cast<T>(D.frag_at(i, 0)[e]);
                const T u = static_cast<T>(D.frag_at(i, 1)[e]);
                act.frag_at(i, 0)[e] =
                    Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
              }
            }
            device T* yb = y + size_t(row_start + m0) * size_t(NO) + col_block * (kBN / 2) +
                16 * (sgid % kWN);
            if (rows >= kSM) {
              act.store(yb, NO);
            } else {
              act.store_safe(yb, NO, short2(16, short(rows)));
            }
          } else {
            device T* yb = y + size_t(row_start + m0) * size_t(N) + col_block * kBN +
                kSN * (sgid % kWN);
            if (rows >= kSM) {
              D.store(yb, N);
            } else {
              D.store_safe(yb, N, short2(kSN, short(rows)));
            }
          }
        }

        } // namespace qwen4_gqmm
        """#

    /// Grid: (column blocks, tiles) as MLX lays it out (GX == 0), or tiles on
    /// x in groups of GX with (group, column block) on y.
    static let source = #"""
            constexpr int BKP = qwen4_gqmm::kBK + 16 / sizeof(T);
            threadgroup T Ws[(DB ? 2 : 1) * qwen4_gqmm::kBN * BKP];
            const int N = params[0];
            const int K = params[1];
            const int col_blocks = N / qwen4_gqmm::kBN;
            const uint3 tg = threadgroup_position_in_grid;
            int tile;
            int col_block;
            if (GX > 0) {
                tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
                col_block = int(tg.y % uint(col_blocks));
            } else {
                tile = int(tg.y);
                col_block = int(tg.x);
            }
            if (tile >= int(tile_count[0])) {
                return;
            }
            qwen4_gqmm::gather_tile<T, DB, ROW_MAP, EPI>(
                x, w, scales, biases, tiles, row_map, y, N, K, tile, col_block, Ws,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """#
}
