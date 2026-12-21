// SPDX-License-Identifier: Apache-2.0 AND MIT
// oMLX PR #3995, 47876fbc310fbb311cd382c4eba8572ec4368308.
// Modified for Swift: embedded pinned headers; MXFP4-only instantiations.
// Apple headers: MLX 3fa8f25e6451174d7b06be372c3a24272b77d88e.
/*
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

/// Package-visible so other models' adaptations reuse the same pinned primitives.
package enum MiMoV26NAXMetalSources {
    package static let scanHeader = #"""
        \#(ThreadgroupScratch.metalSource)
        using namespace metal;

        // Cuts the sorted rows into (row_start, expert, rows, 0) tiles of at most
        // BM rows of one expert, expert-major (the tile order of mlx's segmented
        // gather_qmm). One threadgroup: the run bounds of every expert are found in
        // parallel over the rows, then a threadgroup scan of the per-expert tile
        // counts gives each expert's first tile. At most max_tiles tiles are
        // written (a guard for unsorted input, which the contract excludes).
        template <int BM>
        METAL_FUNC void omlx_gqmm_tile_scan(
            const device uint32_t* idx,
            const constant int* params,
            device uint32_t* tiles,
            device uint32_t* tile_count,
            threadgroup uint32_t* run_start,
            threadgroup uint32_t* run_end,
            threadgroup uint32_t* simd_tot,
            const uint lid,
            const uint tg_size,
            const uint sg,
            const uint lane) {
          const int M = params[0];
          const int E = params[1];
          const uint32_t max_tiles = uint32_t(params[2]);
          for (int e = int(lid); e < E; e += int(tg_size)) {
            run_start[e] = 0;
            run_end[e] = 0;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          // Each thread walks 4 consecutive rows per step, with their neighbours
          // (0xffffffff past either end, never a valid expert).
          for (int g0 = 4 * int(lid); g0 < M; g0 += 4 * int(tg_size)) {
            const int cnt = min(4, M - g0);
            uint32_t v[6];
            v[0] = g0 > 0 ? idx[g0 - 1] : 0xffffffffu;
            for (int j = 0; j < 4; j++) {
              v[j + 1] = j < cnt ? idx[g0 + j] : 0xffffffffu;
            }
            v[5] = g0 + 4 < M ? idx[g0 + 4] : 0xffffffffu;
            for (int j = 0; j < cnt; j++) {
              const uint32_t e = v[j + 1];
              if (e < uint32_t(E)) {
                if (v[j] != e) {
                  run_start[e] = uint32_t(g0 + j);
                }
                if (v[j + 2] != e) {
                  run_end[e] = uint32_t(g0 + j + 1);
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const uint n_simd = (tg_size + 31) / 32;
          uint32_t running = 0;
          for (int base = 0; base < E; base += int(tg_size)) {
            const int e = base + int(lid);
            uint32_t start = 0;
            uint32_t cnt = 0;
            if (e < E) {
              start = run_start[e];
              const uint32_t end = run_end[e];
              cnt = end > start ? end - start : 0;
            }
            const uint32_t nt = (cnt + BM - 1) / BM;
            const uint32_t local = simd_prefix_exclusive_sum(nt);
            const uint32_t stot = simd_sum(nt);
            if (lane == 0) {
              simd_tot[sg] = stot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint32_t prefix = 0;
            uint32_t total = 0;
            for (uint s = 0; s < n_simd; s++) {
              const uint32_t v = simd_tot[s];
              prefix += (s < sg) ? v : 0;
              total += v;
            }
            const uint32_t off = running + prefix + local;
            for (uint32_t j = 0; j < nt && off + j < max_tiles; j++) {
              const uint32_t r = start + j * BM;
              *((device uint4*)tiles + off + j) =
                  uint4(r, uint32_t(e), min(uint32_t(BM), start + cnt - r), 0);
            }
            running += total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (lid == 0) {
            tile_count[0] = min(running, max_tiles);
          }
        }
        """#

    package static let scanSource = #"""
            alignas(16) threadgroup uint32_t run_start[MAXE];
            alignas(16) threadgroup uint32_t run_end[MAXE];
            alignas(16) threadgroup uint32_t simd_tot[32];
            omlx_gqmm_tile_scan<BM>(
                idx, params, tiles, tile_count, run_start, run_end, simd_tot,
                thread_index_in_threadgroup, threads_per_threadgroup.x,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            threadgroup_clear(
                thread_index_in_threadgroup, threads_per_threadgroup.x,
                run_start, run_end, simd_tot);
        """#

    package static let mlxHeader = #"""
        // Copyright © 2025 Apple Inc.


        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        #include <metal_stdlib>

        // Copyright © 2024 Apple Inc.


        #define STEEL_CONST static constant constexpr const
        #define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
        #define STEEL_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")

        // Copyright © 2024 Apple Inc.


        #include <metal_stdlib>
        // Copyright © 2024 Apple Inc.


        #include <metal_stdlib>

        #pragma METAL internals : enable

        namespace metal {

        template <typename T>
        struct is_empty : metal::bool_constant<__is_empty(T)> {};

        #ifdef __cpp_variable_templates
        template <typename T>
        constexpr constant bool is_empty_v = is_empty<T>::value;
        #endif

        template <typename... Ts>
        struct make_void {
          typedef void type;
        };

        template <typename... Ts>
        using void_t = typename make_void<Ts...>::type;

        template <class T>
        struct is_static : metal::bool_constant<is_empty<remove_cv_t<T>>::value> {};

        template <typename T>
        struct pointer_element {};

        template <typename T>
        struct pointer_element<thread T*> {
          using type = remove_cv_t<T>;
        };
        template <typename T>
        struct pointer_element<device T*> {
          using type = remove_cv_t<T>;
        };
        template <typename T>
        struct pointer_element<constant T*> {
          using type = remove_cv_t<T>;
        };
        template <typename T>
        struct pointer_element<threadgroup T*> {
          using type = remove_cv_t<T>;
        };

        template <typename T>
        using pointer_element_t = typename pointer_element<remove_cv_t<T>>::type;

        } // namespace metal

        #pragma METAL internals : disable

        #pragma METAL internals : enable

        namespace mlx {
        namespace steel {

        ///////////////////////////////////////////////////////////////////////////////
        // Integral constant with casting
        ///////////////////////////////////////////////////////////////////////////////

        template <typename T, T v>
        struct integral_constant {
          static constexpr constant T value = v;
          using value_type = T;
          using type = integral_constant;

          METAL_FUNC constexpr operator value_type() const thread noexcept {
            return value;
          }
        };

        template <bool B>
        using bool_constant = integral_constant<bool, B>;
        using true_type = bool_constant<true>;
        using false_type = bool_constant<false>;

        template <class T>
        struct is_integral : bool_constant<metal::is_integral<T>::value> {};

        template <class T, T v>
        struct is_integral<integral_constant<T, v>>
            : bool_constant<metal::is_integral<T>::value> {};

        template <typename T>
        constexpr constant bool is_integral_v = is_integral<T>::value;

        template <int val>
        using Int = integral_constant<int, val>;

        ///////////////////////////////////////////////////////////////////////////////
        // Binary Operators on Integral constants
        ///////////////////////////////////////////////////////////////////////////////

        #define integral_const_binop(__op__, __operator__)          \
          template <typename T, T tv, typename U, U uv>             \
          METAL_FUNC constexpr auto __operator__(                   \
              integral_constant<T, tv>, integral_constant<U, uv>) { \
            constexpr auto res = tv __op__ uv;                      \
            using res_t = metal::remove_addrspace_t<decltype(res)>; \
            return integral_constant<res_t, res>{};                 \
          }

        integral_const_binop(+, operator+);
        integral_const_binop(-, operator-);
        integral_const_binop(*, operator*);
        integral_const_binop(/, operator/);

        integral_const_binop(==, operator==);
        integral_const_binop(!=, operator!=);
        integral_const_binop(<, operator<);
        integral_const_binop(>, operator>);
        integral_const_binop(<=, operator<=);
        integral_const_binop(>=, operator>=);

        integral_const_binop(&&, operator&&);
        integral_const_binop(||, operator||);

        template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
        METAL_FUNC constexpr auto operator||(true_type, T) {
          return true_type{};
        }
        template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
        METAL_FUNC constexpr auto operator||(T, true_type) {
          return true_type{};
        }

        template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
        METAL_FUNC constexpr auto operator&&(false_type, T) {
          return false_type{};
        }

        template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
        METAL_FUNC constexpr auto operator&&(T, false_type) {
          return false_type{};
        }

        // Dispatch utilities
        template <typename F>
        void dispatch_bool(bool v, F f) {
          if (v) {
            f(true_type{});
          } else {
            f(false_type{});
          }
        }

        template <int start, int stop, int step, typename F>
        constexpr void const_for_loop(F f) {
          if constexpr (start < stop) {
            constexpr auto idx = Int<start>{};
            f(idx);
            const_for_loop<start + step, stop, step, F>(f);
          }
        }

        #undef integral_const_binop

        ///////////////////////////////////////////////////////////////////////////////
        // Reduction operators
        ///////////////////////////////////////////////////////////////////////////////

        template <typename T>
        METAL_FUNC constexpr T sum(T x) {
          return x;
        }

        template <typename T, typename... Us>
        METAL_FUNC constexpr auto sum(T x, Us... us) {
          return x + sum(us...);
        }

        } // namespace steel
        } // namespace mlx

        #pragma METAL internals : disable


        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

        using namespace metal;

        ///////////////////////////////////////////////////////////////////////////////
        // MMA helper
        ///////////////////////////////////////////////////////////////////////////////

        namespace mlx {
        namespace steel {

        ///////////////////////////////////////////////////////////////////////////////
        // NAX Steel with new tiles
        ///////////////////////////////////////////////////////////////////////////////

        struct BaseNAXFrag {
          STEEL_CONST short kFragRows = 16;
          STEEL_CONST short kFragCols = 16;

          STEEL_CONST short kElemsPerFrag = (kFragRows * kFragCols) / 32;

          STEEL_CONST short kElemRows = 2;
          STEEL_CONST short kElemCols = 4;

          STEEL_CONST short kElemRowsJump = 8;

          static_assert(
              kElemRows * kElemCols == kElemsPerFrag,
              "MMAFrag shape is not consistent with MMAFrag size");

          template <typename U>
          using dtype_frag_t = typename metal::vec<U, kElemsPerFrag>;

          METAL_FUNC static short2 get_coord() {
            const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
            const short qid = simd_lane_id >> 2;
            const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
            const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4;
            return short2{fn, fm};
          }

          METAL_FUNC static short2 get_coord(short idx) {
            const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
            const short qid = simd_lane_id >> 2;
            const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3)) + (idx >> 2) * 8;
            const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4 + idx % 4;
            return short2{fn, fm};
          }

          template <
              typename T,
              typename SrcPtrType,
              typename StrX,
              typename StrY,
              typename OffX = Int<0>,
              typename OffY = Int<0>>
          METAL_FUNC static constexpr void load(
              thread dtype_frag_t<T>& dst,
              SrcPtrType src,
              StrX str_x,
              StrY str_y,
              OffX off_x = {},
              OffY off_y = {}) {
            const short2 sc = get_coord();
            src += sc.y * str_x + sc.x * str_y;

            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemRows; i++) {
              const auto r = off_x + i * kElemRowsJump;
              const auto c = off_y;

              if constexpr (metal::is_same_v<StrY, Int<1>>) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kElemCols; j++) {
                  dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + j]);
                }
              } else {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kElemCols; j++) {
                  dst[i * kElemCols + j] =
                      static_cast<T>(src[r * str_x + (c + j) * str_y]);
                }
              }
            }
          }

          template <
              typename T,
              typename SrcPtrType,
              typename StrX,
              typename StrY,
              typename LimX,
              typename OffX = Int<0>,
              typename OffY = Int<0>>
          METAL_FUNC static constexpr void load_rows(
              thread dtype_frag_t<T>& dst,
              SrcPtrType src,
              StrX str_x,
              StrY str_y,
              LimX lim_x,
              OffX off_x = {},
              OffY off_y = {}) {
            const short2 sc = get_coord();
            src += sc.y * str_x + sc.x * str_y;
            auto lx = lim_x - sc.y;

            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemRows; i++) {
              const auto r = off_x + i * kElemRowsJump;
              const auto c = off_y;

              if (r < lx) {
                if constexpr (metal::is_same_v<StrY, Int<1>>) {
                  STEEL_PRAGMA_UNROLL
                  for (short j = 0; j < kElemCols; j++) {
                    dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + j)]);
                  }
                } else {
                  STEEL_PRAGMA_UNROLL
                  for (short j = 0; j < kElemCols; j++) {
                    dst[i * kElemCols + j] =
                        static_cast<T>(src[r * str_x + (c + j) * str_y]);
                  }
                }

              } else {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kElemCols; j++) {
                  dst[i * kElemCols + j] = T(0);
                }
              }
            }
          }

          template <
              typename T,
              typename SrcPtrType,
              typename StrX,
              typename StrY,
              typename LimX,
              typename LimY,
              typename OffX = Int<0>,
              typename OffY = Int<0>>
          METAL_FUNC static constexpr void load_safe(
              thread dtype_frag_t<T>& dst,
              SrcPtrType src,
              StrX str_x,
              StrY str_y,
              LimX lim_x,
              LimY lim_y,
              OffX off_x = {},
              OffY off_y = {}) {
            const short2 sc = get_coord();
            src += sc.y * str_x + sc.x * str_y;
            auto lx = lim_x - sc.y;
            auto ly = lim_y - sc.x;

            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemRows; i++) {
              const auto r = off_x + i * kElemRowsJump;
              const auto c = off_y;
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < kElemCols; j++) {
                if ((r < lx) && ((c + j) < ly)) {
                  dst[i * kElemCols + j] =
                      static_cast<T>(src[r * str_x + (c + j) * str_y]);
                } else {
                  dst[i * kElemCols + j] = T(0);
                }
              }
            }
          }

          template <
              typename T,
              typename DstPtrType,
              typename StrX,
              typename StrY,
              typename OffX = Int<0>,
              typename OffY = Int<0>>
          METAL_FUNC static constexpr void store(
              const thread dtype_frag_t<T>& src,
              DstPtrType dst,
              StrX str_x,
              StrY str_y,
              OffX off_x = {},
              OffY off_y = {}) {
            using U = pointer_element_t<DstPtrType>;

            const short2 sc = get_coord();
            dst += sc.y * str_x + sc.x * str_y;

            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemRows; i++) {
              const auto r = off_x + i * kElemRowsJump;
              const auto c = off_y;

              if constexpr (metal::is_same_v<StrY, Int<1>>) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kElemCols; j++) {
                  dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
                }
              } else {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kElemCols; j++) {
                  dst[r * str_x + (c + j) * str_y] =
                      static_cast<U>(src[i * kElemCols + j]);
                }
              }
            }
          }

          template <
              typename T,
              typename DstPtrType,
              typename StrX,
              typename StrY,
              typename LimX,
              typename OffX = Int<0>,
              typename OffY = Int<0>>
          METAL_FUNC static constexpr void store_rows(
              const thread dtype_frag_t<T>& src,
              DstPtrType dst,
              StrX str_x,
              StrY str_y,
              LimX lim_x,
              OffX off_x = {},
              OffY off_y = {}) {
            using U = pointer_element_t<DstPtrType>;

            const short2 sc = get_coord();
            dst += sc.y * str_x + sc.x * str_y;
            auto lx = lim_x - sc.y;

            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemRows; i++) {
              const auto r = off_x + i * kElemRowsJump;
              const auto c = off_y;

              if (r < lx) {
                if constexpr (metal::is_same_v<StrY, Int<1>>) {
                  STEEL_PRAGMA_UNROLL
                  for (short j = 0; j < kElemCols; j++) {
                    dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
                  }
                } else {
                  STEEL_PRAGMA_UNROLL
                  for (short j = 0; j < kElemCols; j++) {
                    dst[r * str_x + (c + j) * str_y] =
                        static_cast<U>(src[i * kElemCols + j]);
                  }
                }
              }
            }
          }

          template <
              typename T,
              typename DstPtrType,
              typename StrX,
              typename StrY,
              typename LimX,
              typename LimY,
              typename OffX = Int<0>,
              typename OffY = Int<0>>
          METAL_FUNC static constexpr void store_safe(
              const thread dtype_frag_t<T>& src,
              DstPtrType dst,
              StrX str_x,
              StrY str_y,
              LimX lim_x,
              LimY lim_y,
              OffX off_x = {},
              OffY off_y = {}) {
            using U = pointer_element_t<DstPtrType>;

            const short2 sc = get_coord();
            dst += sc.y * str_x + sc.x * str_y;
            auto lx = lim_x - sc.y;
            auto ly = lim_y - sc.x;

            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemRows; i++) {
              const auto r = off_x + i * kElemRowsJump;
              const auto c = off_y;

              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < kElemCols; j++) {
                if (r < lx && (c + j) < ly) {
                  dst[r * str_x + (c + j) * str_y] =
                      static_cast<U>(src[i * kElemCols + j]);
                }
              }
            }
          }

          template <
              typename T,
              typename DstPtrType,
              typename StrX,
              typename StrY,
              typename StartX,
              typename StopX,
              typename StartY,
              typename StopY,
              typename OffX = Int<0>,
              typename OffY = Int<0>>
          METAL_FUNC static constexpr void store_slice(
              const thread dtype_frag_t<T>& src,
              DstPtrType dst,
              StrX str_x,
              StrY str_y,
              StartX start_x,
              StopX stop_x,
              StartY start_y,
              StopY stop_y,
              OffX off_x = Int<0>{},
              OffY off_y = Int<0>{}) {
            using U = pointer_element_t<DstPtrType>;

            const short2 sc = get_coord();

            const_for_loop<0, kElemRows, 1>([&](auto idx_row) {
              const auto r = off_x + idx_row * Int<kElemRowsJump>{};
              if (r >= stop_x - sc.y || r < start_x - sc.y) {
                return;
              }

              const_for_loop<0, kElemCols, 1>([&](auto idx_col) {
                const auto c = off_y + idx_col;
                if (c >= stop_y - sc.x || c < start_y - sc.x) {
                  return;
                }

                const auto src_idx = idx_row * Int<kElemCols>{} + idx_col;
                dst[(r + sc.y) * str_x + (c + sc.x) * str_y] =
                    static_cast<U>(src[src_idx]);
              });
            });
          }

          template <typename Op, typename T>
          METAL_FUNC static constexpr void row_reduce(
              thread const dtype_frag_t<T>& inp_vals,
              thread T* reduced_vals) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemRows; i++) {
              T thr_reduce = Op::apply(
                  Op::apply(inp_vals[i * kElemCols + 0], inp_vals[i * kElemCols + 1]),
                  Op::apply(inp_vals[i * kElemCols + 2], inp_vals[i * kElemCols + 3]));

              T qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
              qgr_reduce = Op::apply(thr_reduce, qgr_reduce);

              T sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
              sgr_reduce = Op::apply(qgr_reduce, sgr_reduce);

              reduced_vals[i] = Op::apply(reduced_vals[i], sgr_reduce);
            }
          }

          template <typename Op, typename T>
          METAL_FUNC static constexpr void row_bin_op(
              thread dtype_frag_t<T>& inp_vals,
              thread T* row_vals) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemRows; i++) {
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < kElemCols; j++) {
                inp_vals[i * kElemCols + j] =
                    Op::apply(inp_vals[i * kElemCols + j], row_vals[i]);
              }
            }
          }

          template <
              typename CType,
              typename AType,
              typename BType,
              bool transpose_a = false,
              bool transpose_b = false>
          METAL_FUNC static constexpr void mma(
              thread dtype_frag_t<CType>& Cn0,
              thread dtype_frag_t<CType>& Cn1,
              const thread dtype_frag_t<AType>& A,
              metal::bool_constant<transpose_a>,
              const thread dtype_frag_t<BType>& Bn0,
              const thread dtype_frag_t<BType>& Bn1,
              metal::bool_constant<transpose_b>) {
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                16,
                32,
                16,
                transpose_a,
                transpose_b,
                true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

            // Create matmul op
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

            // Create matmul operands in registers
            auto ct_a =
                gemm_op
                    .template get_left_input_cooperative_tensor<AType, BType, CType>();
            auto ct_b =
                gemm_op
                    .template get_right_input_cooperative_tensor<AType, BType, CType>();

            // Create matmul output in register
            auto ct_c = gemm_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(ct_b)>,
                CType>();

            // Load A in to left operand registers
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_a[i] = A[i];
            }

            // Load B into right operand registers
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_b[i] = Bn0[i];
              ct_b[kElemsPerFrag + i] = Bn1[i];
            }

            // Load C into output registers (op handles accumulation)
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_c[i] = Cn0[i];
              ct_c[kElemsPerFrag + i] = Cn1[i];
            }

            // Do matmul
            gemm_op.run(ct_a, ct_b, ct_c);

            // Copy out results
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemsPerFrag; i++) {
              Cn0[i] = ct_c[i];
              Cn1[i] = ct_c[kElemsPerFrag + i];
            }
          }

          template <
              typename CType,
              typename AType,
              typename BType,
              bool transpose_a = false,
              bool transpose_b = false>
          METAL_FUNC static constexpr void mma(
              thread dtype_frag_t<CType>& Cm0,
              thread dtype_frag_t<CType>& Cm1,
              const thread dtype_frag_t<AType>& Am0,
              const thread dtype_frag_t<AType>& Am1,
              metal::bool_constant<transpose_a>,
              const thread dtype_frag_t<BType>& B,
              metal::bool_constant<transpose_b>) {
            // Create Matmul descriptor
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                16,
                32,
                16,
                transpose_a,
                transpose_b,
                true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

            // Create matmul op
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

            // Create matmul operands in registers
            auto ct_a =
                gemm_op
                    .template get_left_input_cooperative_tensor<AType, BType, CType>();
            auto ct_b =
                gemm_op
                    .template get_right_input_cooperative_tensor<AType, BType, CType>();

            // Create matmul output in register
            auto ct_c = gemm_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(ct_b)>,
                CType>();

            // Load A in to left operand registers
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_a[i] = Am0[i];
              ct_a[kElemsPerFrag + i] = Am1[i];
            }

            // Load B into right operand registers
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_b[i] = B[i];
            }

            // Load C into output registers (op handles accumulation)
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_c[i] = Cm0[i];
              ct_c[kElemsPerFrag + i] = Cm1[i];
            }

            // Do matmul
            gemm_op.run(ct_a, ct_b, ct_c);

            // Copy out results
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kElemsPerFrag; i++) {
              Cm0[i] = ct_c[i];
              Cm1[i] = ct_c[kElemsPerFrag + i];
            }
          }
        };

        template <
            typename T,
            short kTileRows_,
            short kTileCols_,
            class NAXFrag_ = BaseNAXFrag>
        struct NAXTile {
          using NAXFrag_t = NAXFrag_;
          using elem_type = T;

          STEEL_CONST short kFragRows = NAXFrag_t::kFragRows;
          STEEL_CONST short kFragCols = NAXFrag_t::kFragCols;
          STEEL_CONST short kElemsPerFrag = NAXFrag_t::kElemsPerFrag;

          STEEL_CONST short kTileRows = kTileRows_;
          STEEL_CONST short kTileCols = kTileCols_;

          STEEL_CONST short kRows = kTileRows * kFragRows;
          STEEL_CONST short kCols = kTileCols * kFragCols;

          STEEL_CONST short kNumFrags = kTileRows * kTileCols;
          STEEL_CONST short kElemsPerTile = kNumFrags * kElemsPerFrag;

          STEEL_CONST short kFragThrRows = NAXFrag_t::kElemRows;
          STEEL_CONST short kFragThrCols = NAXFrag_t::kElemCols;
          STEEL_CONST short kFragRowsJump = NAXFrag_t::kElemRowsJump;

          STEEL_CONST short kRowsPerThread = kTileRows * NAXFrag_t::kElemRows;
          STEEL_CONST short kColsPerThread = kTileCols * NAXFrag_t::kElemCols;

          typedef typename NAXFrag_t::template dtype_frag_t<T> frag_type;

          frag_type val_frags[kNumFrags]; // = {frag_type(0)};

          METAL_FUNC NAXTile() thread {}

          METAL_FUNC constexpr void clear() thread {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kNumFrags; ++i) {
              val_frags[i] = frag_type(0);
            }
          }

          METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j)
              thread {
            return val_frags[i * kTileCols + j];
          }

          METAL_FUNC constexpr const thread frag_type& frag_at(
              const short i,
              const short j) const thread {
            return val_frags[i * kTileCols + j];
          }

          template <int i, int j>
          METAL_FUNC constexpr thread frag_type& frag_at() thread {
            return val_frags[i * kTileCols + j];
          }

          template <int i, int j>
          METAL_FUNC constexpr const thread frag_type& frag_at() const thread {
            return val_frags[i * kTileCols + j];
          }

          template <bool transpose>
          METAL_FUNC constexpr thread frag_type& frag_at(
              const short i,
              const short j,
              metal::bool_constant<transpose>) thread {
            if constexpr (transpose) {
              return frag_at(j, i);
            } else {
              return frag_at(i, j);
            }
          }

          template <bool transpose>
          METAL_FUNC constexpr const thread frag_type& frag_at(
              const short i,
              const short j,
              metal::bool_constant<transpose>) const thread {
            if constexpr (transpose) {
              return frag_at(j, i);
            } else {
              return frag_at(i, j);
            }
          }

          template <int i, int j, bool transpose>
          METAL_FUNC constexpr thread frag_type& frag_at() thread {
            if constexpr (transpose) {
              return frag_at<j, i>();
            } else {
              return frag_at<i, j>();
            }
          }

          template <int i, int j, bool transpose>
          METAL_FUNC constexpr const thread frag_type& frag_at() const thread {
            if constexpr (transpose) {
              return frag_at<j, i>();
            } else {
              return frag_at<i, j>();
            }
          }

          METAL_FUNC thread elem_type* elems() thread {
            return reinterpret_cast<thread elem_type*>(val_frags);
          }

          METAL_FUNC const thread elem_type* elems() const thread {
            return reinterpret_cast<const thread elem_type*>(val_frags);
          }

          template <typename Op>
          METAL_FUNC void row_reduce(
              thread metal::vec<T, kRowsPerThread>& vals) const thread {
            auto vptr = (thread T*)(&vals);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kTileRows; ++i) {
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < kTileCols; ++j) {
                NAXFrag_t::template row_reduce<Op>(
                    frag_at(i, j), &vptr[i * kFragThrRows]);
              }
            }
          }

          template <typename Op>
          METAL_FUNC void row_bin_op(
              thread metal::vec<T, kRowsPerThread>& vals) thread {
            auto vptr = (thread T*)(&vals);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kTileRows; ++i) {
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < kTileCols; ++j) {
                NAXFrag_t::template row_bin_op<Op>(
                    frag_at(i, j), &vptr[i * kFragThrRows]);
              }
            }
          }

          template <typename U, int str_x, int str_y>
          METAL_FUNC void load(const threadgroup U* src) thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::load(
                    frag_at<idx_row.value, idx_col.value>(),
                    src,
                    Int<str_x>{},
                    Int<str_y>{},
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }

          template <typename U, int str_x, int str_y>
          METAL_FUNC void store(threadgroup U* dst) const thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::store(
                    frag_at<idx_row.value, idx_col.value>(),
                    dst,
                    Int<str_x>{},
                    Int<str_y>{},
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }

          template <typename U>
          METAL_FUNC void load(const device U* src, const int ld) thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::load(
                    frag_at<idx_row.value, idx_col.value>(),
                    src,
                    ld,
                    Int<1>{},
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }

          template <typename U>
          METAL_FUNC void store(device U* dst, const int ld) const thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::store(
                    frag_at<idx_row.value, idx_col.value>(),
                    dst,
                    ld,
                    Int<1>{},
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }

          template <typename U>
          METAL_FUNC void
          load_rows(const device U* src, const int ld, const short n_rows) thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::load_rows(
                    frag_at<idx_row.value, idx_col.value>(),
                    src,
                    ld,
                    Int<1>{},
                    n_rows,
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }

          template <typename U>
          METAL_FUNC void load_safe(
              const device U* src,
              const int ld,
              const short2 src_tile_dims) thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::load_safe(
                    frag_at<idx_row.value, idx_col.value>(),
                    src,
                    ld,
                    Int<1>{},
                    src_tile_dims.y,
                    src_tile_dims.x,
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }

          template <typename U>
          METAL_FUNC void store_rows(device U* dst, const int ld, const short n_rows)
              const thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::store_rows(
                    frag_at<idx_row.value, idx_col.value>(),
                    dst,
                    ld,
                    Int<1>{},
                    n_rows,
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }

          template <typename U>
          METAL_FUNC void store_safe(
              device U* dst,
              const int ld,
              const short2 dst_tile_dims) const thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::store_safe(
                    frag_at<idx_row.value, idx_col.value>(),
                    dst,
                    ld,
                    Int<1>{},
                    dst_tile_dims.y,
                    dst_tile_dims.x,
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }

          template <typename U>
          METAL_FUNC void store_slice(
              device U* dst,
              const int ld,
              const short2 start,
              const short2 stop) const thread {
            const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
              const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
                NAXFrag_t::store_slice(
                    frag_at<idx_row.value, idx_col.value>(),
                    dst,
                    ld,
                    Int<1>{},
                    start.y,
                    stop.y,
                    start.x,
                    stop.x,
                    idx_row * Int<kFragRows>{},
                    idx_col * Int<kFragCols>{});
              });
            });
          }
        };

        template <
            class CTile,
            class ATile,
            class BTile,
            bool transpose_a,
            bool transpose_b>
        METAL_FUNC void tile_matmad_nax(
            thread CTile& C,
            thread ATile& A,
            metal::bool_constant<transpose_a>,
            thread BTile& B,
            metal::bool_constant<transpose_b>) {
          // Static checks
          constexpr short TMa = transpose_a ? ATile::kTileCols : ATile::kTileRows;
          constexpr short TM = CTile::kTileRows;
          static_assert(TMa == TM, "MXU tile matmul: M dimensions do not match");

          constexpr short TNb = transpose_b ? BTile::kTileRows : BTile::kTileCols;
          constexpr short TN = CTile::kTileCols;
          static_assert(TNb == TN, "MXU tile matmul: N dimensions do not match");

          constexpr short TKa = transpose_a ? ATile::kTileRows : ATile::kTileCols;
          constexpr short TK = transpose_b ? BTile::kTileCols : BTile::kTileRows;
          static_assert(TKa == TK, "MXU tile matmul: K dimensions do not match");

          constexpr auto ta = metal::bool_constant<transpose_a>{};
          constexpr auto tb = metal::bool_constant<transpose_b>{};

          if constexpr (TN == 1 && TM % 2 == 0) {
            STEEL_PRAGMA_UNROLL
            for (short mm = 0; mm < TM; mm += 2) {
              STEEL_PRAGMA_UNROLL
              for (short nn = 0; nn < TN; ++nn) {
                STEEL_PRAGMA_UNROLL
                for (short kk = 0; kk < TK; ++kk) {
                  CTile::NAXFrag_t::mma(
                      C.frag_at(mm, nn),
                      C.frag_at(mm + 1, nn),
                      A.frag_at(mm, kk, ta),
                      A.frag_at(mm + 1, kk, ta),
                      metal::bool_constant<transpose_a>{},
                      B.frag_at(kk, nn, tb),
                      metal::bool_constant<transpose_b>{});
                }
              }
            }
          } else if constexpr (TN % 2 == 0) {
            STEEL_PRAGMA_UNROLL
            for (short mm = 0; mm < TM; ++mm) {
              STEEL_PRAGMA_UNROLL
              for (short nn = 0; nn < TN; nn += 2) {
                STEEL_PRAGMA_UNROLL
                for (short kk = 0; kk < TK; ++kk) {
                  CTile::NAXFrag_t::mma(
                      C.frag_at(mm, nn),
                      C.frag_at(mm, nn + 1),
                      A.frag_at(mm, kk, ta),
                      metal::bool_constant<transpose_a>{},
                      B.frag_at(kk, nn, tb),
                      B.frag_at(kk, nn + 1, tb),
                      metal::bool_constant<transpose_b>{});
                }
              }
            }
          }
        }

        } // namespace steel
        } // namespace mlx


        constant constexpr float F8E4M3_MAX = 448.0f;
        constant constexpr float F4E2M1_MAX = 6.0f;

        struct fp4_e2m1 {
          fp4_e2m1(float x) thread {
            if (metal::isnan(x)) {
              bits = 0x7;
              return;
            }

            const uint8_t sign_bit = (metal::signbit(x)) ? 0x8 : 0x0;
            x = metal::abs(x);

            if (x > 5.0f) {
              bits = 0x7;
            } else if (x >= 3.5f) {
              bits = 0x6;
            } else if (x > 2.5f) {
              bits = 0x5;
            } else if (x >= 1.75f) {
              bits = 0x4;
            } else if (x > 1.25f) {
              bits = 0x3;
            } else if (x >= 0.75f) {
              bits = 0x2;
            } else if (x > 0.25f) {
              bits = 0x1;
            } else {
              bits = 0x0;
            }
            bits |= sign_bit;
          }

          operator float16_t() thread {
            half converted = as_type<half>(ushort((bits & 7) << 9));
            converted *= 16384.0;
            return bits & 8 ? -converted : converted;
          }

          operator float() thread {
            return static_cast<float>(this->operator float16_t());
          }

          operator bfloat16_t() thread {
            return static_cast<bfloat16_t>(this->operator float16_t());
          }

          uint8_t bits;
        };

        struct fp8_e8m0 {
          fp8_e8m0(float x) thread {
            if (!metal::isfinite(x)) {
              bits = 0xFF;
              return;
            }
            if (x < 0.0f) {
              bits = 0x00;
              return;
            }
            float le = metal::log2(x);
            int n = int(metal::round(le));

            n = n < -127 ? -127 : n;
            n = n > 127 ? 127 : n;
            bits = static_cast<uint8_t>(n + 127);
          }

          operator bfloat16_t() thread {
            uint16_t out = (bits == 0 ? 0x40 : (static_cast<uint16_t>(bits) << 7));
            return as_type<bfloat16_t>(out);
          }

          operator float() thread {
            uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
            return as_type<float>(out);
          }

          uint8_t bits;
        };


        """#

    package static let matmulHeader = #"""
        using namespace metal;
        using namespace mlx::steel;

        namespace omlx_gqmm {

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
        STEEL_CONST short kTK = kSK / 16;
        // Every loader thread dequantizes kVPT consecutive values of one weight row
        // (the split of mlx's QuantizedBlockLoader for a 64x64 tile).
        STEEL_CONST int kVPT = kBN * kBK / kThreads;
        STEEL_CONST int kTPR = kBK / kVPT;

        // MXFP4: e2m1 values times the e8m0 group scale, dequantized to bfloat like
        // mlx's fp QuantizedBlockLoader (Wtype = bfloat).
        template <int GS>
        struct Mxfp4Q {
          using WT = bfloat;
          STEEL_CONST int kBits = 4;
          STEEL_CONST int kGroup = GS;
          const device uint8_t* scales;
          float s;

          METAL_FUNC void advance(const size_t n) thread {
            scales += n;
          }
          METAL_FUNC void load_params(const int g) thread {
            uint8_t sb = scales[g];
            s = float(static_cast<bfloat>(*(thread fp8_e8m0*)(&sb)));
          }
          METAL_FUNC WT dq(const uint32_t q) const thread {
            uint8_t qb = uint8_t(q);
            return static_cast<WT>(s * float(*(thread fp4_e2m1*)(&qb)));
          }
        };

        // Weight-tile loader: thread lid owns row lid / kTPR of the BN x BK tile
        // and the kVPT values from column (lid % kTPR) * kVPT. fetch() reads the
        // packed words and group parameters of one K step, store() dequantizes
        // them into threadgroup memory (row stride BKP).
        template <typename Q>
        struct TileLoader {
          using WT = typename Q::WT;
          STEEL_CONST int kBits = Q::kBits;
          STEEL_CONST int kWords = kVPT * kBits / 32;
          STEEL_CONST int kPer = 32 / kBits;
          STEEL_CONST uint32_t kMask = (1u << kBits) - 1u;
          static_assert(kWords * 32 == kVPT * kBits, "whole words per thread");
          static_assert(Q::kGroup % kVPT == 0, "one group per thread and K step");

          const device uint32_t* src;
          Q q;
          const short row;
          const short col;
          uint32_t raw[kWords];

          METAL_FUNC TileLoader(
              const device uint8_t* w_tile,
              const int K,
              thread const Q& q_,
              const uint lid) thread
              : q(q_), row(short(lid / kTPR)), col(short((lid % kTPR) * kVPT)) {
            src = (const device uint32_t*)(w_tile + size_t(row) * (K * kBits / 8) +
                                           col * kBits / 8);
            q.advance(size_t(row) * (K / Q::kGroup));
          }

          METAL_FUNC void fetch(const int kb) thread {
            const device uint32_t* p = src + kb * (kBK * kBits / 32);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kWords; i++) {
              raw[i] = p[i];
            }
            q.load_params((kb * kBK + col) / Q::kGroup);
          }

          METAL_FUNC void store(threadgroup WT* Ws) const thread {
            threadgroup WT* dst = Ws + row * (kBK + 16 / sizeof(WT)) + col;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kWords; i++) {
              vec<WT, kPer> v;
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < kPer; j++) {
                v[j] = q.dq((raw[i] >> (kBits * j)) & kMask);
              }
              *(threadgroup vec<WT, kPer>*)(dst + i * kPer) = v;
            }
          }

          METAL_FUNC void zero(threadgroup WT* Ws) const thread {
            threadgroup WT* dst = Ws + row * (kBK + 16 / sizeof(WT)) + col;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kVPT; i++) {
              dst[i] = WT(0);
            }
          }
        };

        // seg: mlx's segmented sorted gather kernel (affine_gather_qmm_rhs_seg_nax /
        // fp_gather_qmm_rhs_seg_nax): one single-expert BM x BN tile per
        // threadgroup, the weight tile dequantized into threadgroup memory between
        // two barriers per K step, then tile_matmad_nax. K tail: both operands are
        // zero past K. N tail: weight rows past N are zero, stores are bounded.
        template <typename T, typename Q, bool ALIGN_N, bool ALIGN_K>
        METAL_FUNC void gather_seg(
            const device T* x,
            const device uint8_t* w,
            thread Q& q,
            const device uint32_t* tiles,
            device T* y,
            const int N,
            const int K,
            threadgroup typename Q::WT* Ws,
            const uint3 tid,
            const uint sgid,
            const uint lane) {
          using WT = typename Q::WT;
          constexpr int BKP = kBK + 16 / sizeof(WT);
          const uint4 desc = *((const device uint4*)tiles + tid.y);
          const int row_start = int(desc.x);
          const uint32_t expert = desc.y;
          const int rows = int(desc.z);

          const int K_w = K * Q::kBits / 8;
          const int K_g = K / Q::kGroup;
          const int K_it = K / kBK;
          const int y_col = int(tid.x) * kBN;
          const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
          const int k_remain = K - K_it * kBK;

          const size_t w_row = size_t(expert) * N + y_col;
          q.advance(w_row * K_g);
          TileLoader<Q> loader(w + w_row * K_w, K, q, sgid * 32 + lane);
          const bool row_live = ALIGN_N || loader.row < tgp_bn;

          x += size_t(row_start) * K;
          y += size_t(row_start) * N + y_col;

          const short tm = kSM * short(sgid / kWN);
          const short tn = kSN * short(sgid % kWN);
          const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
          const short sgp_sn =
              ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + tn))));
          const bool sg_active = sgp_sm > 0;

          NAXTile<float, kTM, kTN> Dtile;
          Dtile.clear();
          const device T* xn = x + tm * K;

          dispatch_bool(sgp_sm == kSM, [&](auto kAlignedM) {
            for (int k = 0; k < K_it; k++) {
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (row_live) {
                loader.fetch(k);
                loader.store(Ws);
              } else {
                loader.zero(Ws);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);

              STEEL_PRAGMA_NO_UNROLL
              for (int kk1 = 0; kk1 < kBK; kk1 += kSK) {
                if (sg_active) {
                  NAXTile<WT, kTN, kTK> Btile;
                  if constexpr (kAlignedM.value) {
                    NAXTile<T, kTM, kTK> Atile;

                    volatile int compiler_barrier;

                    Atile.load(xn + kk1, K);
                    Btile.template load<WT, BKP, 1>(Ws + tn * BKP + kk1);

                    tile_matmad_nax(
                        Dtile,
                        Atile,
                        metal::bool_constant<false>{},
                        Btile,
                        metal::bool_constant<true>{});

                    (void)compiler_barrier;
                  } else {
                    // Partial tile: skip the 16-row fragments without rows (the
                    // tensor ops of the others are the ones tile_matmad_nax issues).
                    Btile.template load<WT, BKP, 1>(Ws + tn * BKP + kk1);
                    STEEL_PRAGMA_UNROLL
                    for (short mm = 0; mm < kTM; mm++) {
                      if (mm * 16 < sgp_sm) {
                        NAXTile<T, 1, kTK> Arow;
                        Arow.load_safe(
                            xn + mm * 16 * K + kk1, K, short2(kSK, sgp_sm - mm * 16));
                        STEEL_PRAGMA_UNROLL
                        for (short nn = 0; nn < kTN; nn += 2) {
                          STEEL_PRAGMA_UNROLL
                          for (short kk = 0; kk < kTK; kk++) {
                            BaseNAXFrag::mma(
                                Dtile.frag_at(mm, nn),
                                Dtile.frag_at(mm, nn + 1),
                                Arow.frag_at(0, kk),
                                metal::bool_constant<false>{},
                                Btile.frag_at(nn, kk),
                                Btile.frag_at(nn + 1, kk),
                                metal::bool_constant<true>{});
                          }
                        }
                      }
                    }
                  }
                }
              }
              xn += kBK;
            }

            if (!ALIGN_K) {
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (row_live && loader.col < k_remain) {
                loader.fetch(K_it);
                loader.store(Ws);
              } else {
                loader.zero(Ws);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);

              STEEL_PRAGMA_NO_UNROLL
              for (int kk1 = 0; kk1 < kBK; kk1 += kSK) {
                if (sg_active) {
                  NAXTile<T, kTM, kTK> Atile;
                  NAXTile<WT, kTN, kTK> Btile;

                  volatile int compiler_barrier;

                  const short psk = short(min(int(kSK), max(0, k_remain - kk1)));
                  Atile.load_safe(xn + kk1, K, short2(psk, sgp_sm));
                  Btile.template load<WT, BKP, 1>(Ws + tn * BKP + kk1);

                  tile_matmad_nax(
                      Dtile,
                      Atile,
                      metal::bool_constant<false>{},
                      Btile,
                      metal::bool_constant<true>{});

                  (void)compiler_barrier;
                }
              }
            }

            if (kAlignedM.value && sgp_sn == kSN) {
              Dtile.store(y + tm * N + tn, N);
            } else if (sg_active) {
              Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
            }
          });
        }

        // db: the same tiles and arithmetic with double-buffered weight tiles: the
        // packed words of step k + 1 are fetched before the tensor ops of step k and
        // dequantized into the other buffer after them, so each K step has a single
        // barrier. Activation fragments are read straight from device memory (rows
        // past the tile are clamped to its last row and never stored) and 16-row
        // fragments without rows of the tile are skipped. Requires K % 64 == 0 and
        // N % 64 == 0.
        template <typename T, typename Q>
        METAL_FUNC void gather_db(
            const device T* x,
            const device uint8_t* w,
            thread Q& q,
            const device uint32_t* tiles,
            device T* y,
            const int N,
            const int K,
            threadgroup typename Q::WT* Ws,
            const uint3 tid,
            const uint sgid,
            const uint lane) {
          using WT = typename Q::WT;
          constexpr int BKP = kBK + 16 / sizeof(WT);
          constexpr int kTile = kBN * BKP;
          const uint4 desc = *((const device uint4*)tiles + tid.y);
          const int row_start = int(desc.x);
          const uint32_t expert = desc.y;
          const int tile_rows = int(desc.z);

          const int K_w = K * Q::kBits / 8;
          const int K_g = K / Q::kGroup;
          const int K_it = K / kBK;
          const int y_col = int(tid.x) * kBN;

          const size_t w_row = size_t(expert) * N + y_col;
          q.advance(w_row * K_g);
          TileLoader<Q> loader(w + w_row * K_w, K, q, sgid * 32 + lane);

          const int m0 = kSM * int(sgid / kWN);
          const int rows = min(int(kSM), tile_rows - m0);
          const device T* xs =
              x + size_t(row_start + max(0, min(m0, tile_rows - 1))) * K;

          const short2 sc = BaseNAXFrag::get_coord();
          int x_off[kTM][2];
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kTM; i++) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; h++) {
              const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
              x_off[i][h] = r * K + sc.x;
            }
          }
          const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
          const threadgroup WT* wsg = Ws + (sgid % kWN) * kSN * BKP;

          NAXTile<float, kTM, kTN> D;
          D.clear();

          loader.fetch(0);
          loader.store(Ws);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int kb = 0; kb < K_it; kb++) {
            const bool more = kb + 1 < K_it;
            if (more) {
              loader.fetch(kb + 1);
            }
            const threadgroup WT* wb = wsg + (kb & 1) * kTile;
            STEEL_PRAGMA_UNROLL
            for (short kk1 = 0; kk1 < kBK; kk1 += kSK) {
              NAXTile<WT, kTN, 2> Btile;
              Btile.template load<WT, BKP, 1>(wb + kk1);
              const int k = kb * kBK + kk1;
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < kTM; i++) {
                if (i < m_frags) {
                  NAXTile<T, 1, 2> Atile;
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    const device T* xp = xs + x_off[i][h] + k;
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
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < kTN; j += 2) {
                      BaseNAXFrag::mma(
                          D.frag_at(i, j),
                          D.frag_at(i, j + 1),
                          Atile.frag_at(0, kk),
                          metal::bool_constant<false>{},
                          Btile.frag_at(j, kk),
                          Btile.frag_at(j + 1, kk),
                          metal::bool_constant<true>{});
                    }
                  }
                }
              }
            }
            if (more) {
              loader.store(Ws + ((kb + 1) & 1) * kTile);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }

          device T* yb = y + size_t(row_start + m0) * N + y_col + kSN * (sgid % kWN);
          if (rows >= kSM) {
            D.store(yb, N);
          } else if (rows > 0) {
            D.store_safe(yb, N, short2(kSN, short(rows)));
          }
        }

        } // namespace omlx_gqmm
        """#

    package static let matmulSource = #"""
            using Q = omlx_gqmm::Mxfp4Q<GS>;
            constexpr int BKP = omlx_gqmm::kBK + 16 / sizeof(bfloat);
            threadgroup bfloat Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP];
            if (threadgroup_position_in_grid.y >= tile_count[0]) {
                return;
            }
            Q q{scales, 0.0f};
            if constexpr (SCHED == 1) {
                omlx_gqmm::gather_db<T, Q>(
                    x, (const device uint8_t*)w, q, tiles, y, params[0], params[1],
                    Ws, threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                    thread_index_in_simdgroup);
            } else {
                omlx_gqmm::gather_seg<T, Q, ALIGN_N, ALIGN_K>(
                    x, (const device uint8_t*)w, q, tiles, y, params[0], params[1],
                    Ws, threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                    thread_index_in_simdgroup);
            }
        """#

}
