// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The DeltaNet out-projection (8-bit g64 affine, bf16) for one half of a split
/// prompt window (`Qwen4ExpGDNPrefill.splitRows`, full form). MLX sends 256 rows
/// of this shape to its split-K kernel, whose bits differ from the 512-row
/// window's. This is MLX's own staged kernel for the 512-row window
/// (quantized_nax.h `qmm_t_nax_staged_impl`, Apple, MIT; BM 64, BK 64, BN 64,
/// 16 rows a SIMD group), launched on the half's rows: every output element is
/// the same chain as in the whole window. Checked at load against MLX's
/// 512-row result (`preCheck`).
enum Qwen4ExpGDNHalfOut {
    nonisolated(unsafe) static var verified = false
    /// Strict parser: off unless `1/true/on/yes/race/auto` (race) or `force`.
    static func parseMode(_ raw: String?) -> String {
        let r = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "force" { return "force" }
        if ["1", "true", "on", "yes", "race", "auto"].contains(r) { return "race" }
        return "off"
    }
    /// `DARKBLOOM_QWEN4_GDN_HALF_OUT_V2`: swizzled 16 KiB + `streamA` staged kernel; default off.
    nonisolated(unsafe) static var useV2 = false
    static let v2Mode = parseMode(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_HALF_OUT_V2"])

    static func supports(_ linear: Linear) -> QuantizedLinear? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == 64,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.globalScale == nil, q.weight.ndim == 2,
            q.weight.dim(0) % 64 == 0, (q.weight.dim(1) * 4) % 64 == 0
        else { return nil }
        return q
    }

    /// `x` `[M, K]` bf16 -> `[M, N]`.
    static func launch(_ x: MLXArray, _ q: QuantizedLinear) -> MLXArray {
        // Launch order (`Qwen4ExpPrefillDense`).
        if Qwen4ExpPrefillDense.active, let y = Qwen4ExpPrefillDense.applyGDNOut(x, q) { return y }
        return runKernel(x, q, v2: useV2)
    }

    /// Serving entry for the split prompt window's halves: the same launches
    /// as `launch`, plus the v2 dispatch evidence when that kernel serves.
    static func dispatch(_ x: MLXArray, _ q: QuantizedLinear) -> MLXArray {
        if Qwen4ExpPrefillDense.active, let y = Qwen4ExpPrefillDense.applyGDNOut(x, q) { return y }
        let v2 = useV2
        let y = runKernel(x, q, v2: v2)
        if v2 {
            Qwen4PrefillSelectorActivation.note(
                .gdnHalfOutV2,
                detail:
                    "rows=\(x.ndim > 0 ? x.dim(0) : 0) cols=\(x.ndim > 1 ? x.dim(1) : 0)")
        }
        return y
    }

    private static func runKernel(_ x: MLXArray, _ q: QuantizedLinear, v2: Bool) -> MLXArray {
        let n = q.weight.dim(0)
        let k = q.weight.dim(1) * 4
        let m = x.dim(0)
        let kObj = v2 ? kernelV2 : kernel
        return kObj(
            [x, q.weight, q.scales, q.biases!],
            template: [("T", x.dtype), ("K", k), ("N", n)],
            grid: (n / 64 * 128, (m + 63) / 64, 1), threadGroup: (128, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype])[0]
    }

    /// Both halves of a 512-row window against MLX's whole-window result, plus
    /// a bit-exact check and cold race of `v2` when its switch is on.
    static func preCheck(_ linear: Linear?, allLayers: [Linear] = []) {
        verified = false
        if v2Mode != "off" { useV2 = false }
        guard let linear, let q = supports(linear) else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let k = q.weight.dim(1) * 4
        let ok =
            (try? withError { error -> Bool in
                for seed in 0 ..< 2 {
                    let x =
                        (MLXRandom.normal([1, 512, k], key: MLXRandom.key(UInt64(6300 + seed)))
                        * Float(seed + 1)).asType(.bfloat16)
                    let want = Qwen4ExpAffineQMM.apply(linear, x).reshaped([512, -1])
                    let flat = x.reshaped([512, k])
                    let got = concatenated(
                        [
                            runKernel(flat[..<256], q, v2: false),
                            runKernel(flat[256...], q, v2: false),
                        ],
                        axis: 0)
                    try error.check()
                    try checkedEval(want, got)
                    guard Qwen4ExpPrefillMoE.sameBits(want, got) else { return false }
                }
                return true
            }) ?? false
        verified = ok
        var v2Note = ""
        if ok, v2Mode != "off" {
            let v2Exact =
                (try? withError { error -> Bool in
                    for seed in 0 ..< 2 {
                        let flat =
                            (MLXRandom.normal([512, k], key: MLXRandom.key(UInt64(6320 + seed)))
                            * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                        let want = concatenated(
                            [
                                runKernel(flat[..<256], q, v2: false),
                                runKernel(flat[256...], q, v2: false),
                            ],
                            axis: 0)
                        let got = concatenated(
                            [
                                runKernel(flat[..<256], q, v2: true),
                                runKernel(flat[256...], q, v2: true),
                            ],
                            axis: 0)
                        try error.check()
                        guard try Qwen4ExpGDNPrefill.sameBits([got], [want]) else { return false }
                    }
                    return true
                }) ?? false
            if Qwen4PrefillSelectorActivation.deterministicSelection(
                mode: v2Mode, exact: v2Exact, qualified: true
            ) {
                useV2 = true
                v2Note = ", v2=forced"
            } else if v2Exact {
                let src = allLayers.isEmpty ? [linear] : allLayers
                let maxCold = 24
                let step = max(1, src.count / maxCold)
                var cold = [QuantizedLinear]()
                var i = 0
                while i < src.count && cold.count < maxCold {
                    if let cq = supports(src[i]), cq.weight.dim(1) * 4 == k { cold.append(cq) }
                    i += step
                }
                if !cold.isEmpty {
                    let px = MLXRandom.normal([256, k], key: MLXRandom.key(6340)).asType(.bfloat16)
                    let _ = try? checkedEval(px)
                    let res = try? withError { err -> Qwen4ExpColdRace in
                        let r = try Qwen4ExpHCPrefillNax.coldRace(
                            "GDN half out v2", pairs: 12, warmup: 2, cutoff: 0.985
                        ) { alt in
                            var outs = [MLXArray]()
                            outs.reserveCapacity(cold.count)
                            for cq in cold { outs.append(runKernel(px, cq, v2: alt)) }
                            try err.check()
                            return outs
                        }
                        try err.check()
                        return r
                    }
                    if let res {
                        useV2 = res.won
                        v2Note = ", v2=\(res.won ? "on" : "off")(\(cold.count) cold, \(res.text))"
                    }
                }
            } else {
                v2Note = ", v2=DIFFERENT"
            }
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(
                String(
                    format:
                        "[qwen4-gdn-half-out] load-time check against MLX's 512-row out-projection: %@%@, %.0f ms\n",
                    ok ? "same" : "DIFFERENT, off", v2Note, ms
                ).utf8))
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_gdn_half_out_staged",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            alignas(16) threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
            \(KernelScratch.clear("Ws"))
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + staged + "\n",
        ensureRowContiguous: true)
    private static let kernelV2 = MLXFast.metalKernel(
        name: "qwen4_gdn_half_out_staged_v2",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            alignas(16) threadgroup T Ws[2 * 64 * 64];
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16, true>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
            \(KernelScratch.clear("Ws"))
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + staged + "\n",
        ensureRowContiguous: true)

    // MLX quantized_nax.h (Apple, MIT): pack helpers, dequantize, the staged
    // loader and qmm_t_nax_staged_impl, unchanged except that K, N and M are
    // passed by value.
    static let staged = #"""
        using namespace metal;

        #define MLX_MTL_CONST static constant constexpr const

        MLX_MTL_CONST int SIMD_SIZE = 32;
        MLX_MTL_CONST int QUAD_SIZE = 4;

        template <int bits, int wsize = 8>
        inline constexpr short get_affine_pack_factor() {
          return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
        }

        template <int bits, int wsize = 8>
        inline constexpr short get_bytes_per_pack() {
          constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
          return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
        }

        template <
            typename U,
            int N,
            int bits,
            typename BytePtr = const device uint8_t*,
            typename OutPtr = threadgroup U*>
        inline void dequantize(BytePtr w, U scale, U bias, OutPtr w_local) {
          static_assert(
              bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
                  bits == 6 || bits == 8,
              "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

          const float s = float(scale);
          const float b = float(bias);

          if (bits == 1) {
            float sc[8] = {
                s,
                s / 2.0f,
                s / 4.0f,
                s / 8.0f,
                s / 16.0f,
                s / 32.0f,
                s / 64.0f,
                s / 128.0f};
            for (int i = 0; i < (N / 8); i++) {
              w_local[8 * i] = static_cast<U>(sc[0] * (w[i] & 0x01) + b);
              w_local[8 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0x02) + b);
              w_local[8 * i + 2] = static_cast<U>(sc[2] * (w[i] & 0x04) + b);
              w_local[8 * i + 3] = static_cast<U>(sc[3] * (w[i] & 0x08) + b);
              w_local[8 * i + 4] = static_cast<U>(sc[4] * (w[i] & 0x10) + b);
              w_local[8 * i + 5] = static_cast<U>(sc[5] * (w[i] & 0x20) + b);
              w_local[8 * i + 6] = static_cast<U>(sc[6] * (w[i] & 0x40) + b);
              w_local[8 * i + 7] = static_cast<U>(sc[7] * (w[i] & 0x80) + b);
            }
          }

          else if (bits == 2) {
            float sc[4] = {s, s / 4.0f, s / 16.0f, s / 64.0f};
            for (int i = 0; i < (N / 4); i++) {
              w_local[4 * i] = static_cast<U>(sc[0] * (w[i] & 0x03) + b);
              w_local[4 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0x0c) + b);
              w_local[4 * i + 2] = static_cast<U>(sc[2] * (w[i] & 0x30) + b);
              w_local[4 * i + 3] = static_cast<U>(sc[3] * (w[i] & 0xc0) + b);
            }
          }

          else if (bits == 3) {
            for (int i = 0; i < (N / 8); i++) {
              w_local += 8 * i;
              w += 3 * i;

              w_local[0] = static_cast<U>((w[0] & 0x7) * s + b);
              w_local[1] = static_cast<U>(((w[0] & 0x38) >> 3) * s + b);
              w_local[2] =
                  static_cast<U>((((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * s + b);
              w_local[3] = static_cast<U>(((w[1] & 0xe) >> 1) * s + b);
              w_local[4] = static_cast<U>(((w[1] & 0x70) >> 4) * s + b);
              w_local[5] =
                  static_cast<U>((((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * s + b);
              w_local[6] = static_cast<U>(((w[2] & 0x1c) >> 2) * s + b);
              w_local[7] = static_cast<U>(((w[2] & 0xe0) >> 5) * s + b);
            }
          }

          else if (bits == 4) {
            float sc[2] = {s, s / 16.0f};
            for (int i = 0; i < (N / 2); i++) {
              w_local[2 * i] = static_cast<U>(sc[0] * (w[i] & 0x0f) + b);
              w_local[2 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0xf0) + b);
            }
          }

          else if (bits == 5) {
            for (int i = 0; i < (N / 8); i++) {
              w_local += 8 * i;
              w += 5 * i;

              w_local[0] = static_cast<U>((w[0] & 0x1f) * s + b);
              w_local[1] =
                  static_cast<U>((((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * s + b);
              w_local[2] = static_cast<U>(((w[1] & 0x7c) >> 2) * s + b);
              w_local[3] =
                  static_cast<U>((((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * s + b);
              w_local[4] =
                  static_cast<U>((((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * s + b);
              w_local[5] = static_cast<U>(((w[3] & 0x3e) >> 1) * s + b);
              w_local[6] =
                  static_cast<U>((((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * s + b);
              w_local[7] = static_cast<U>(((w[4] & 0xf8) >> 3) * s + b);
            }
          }

          else if (bits == 6) {
            for (int i = 0; i < (N / 4); i++) {
              w_local += 4 * i;
              w += 3 * i;
              w_local[0] = static_cast<U>((w[0] & 0x3f) * s + b);
              w_local[1] =
                  static_cast<U>((((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * s + b);
              w_local[2] =
                  static_cast<U>((((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * s + b);
              w_local[3] = static_cast<U>(((w[2] >> 2) & 0x3f) * s + b);
            }
          }

          else if (bits == 8) {
            for (int i = 0; i < N; i++) {
              w_local[i] = static_cast<U>(s * w[i] + b);
            }
          }
        }

        template <
            typename T,
            short BROWS,
            short BCOLS,
            short dst_ld,
            short tgp_size,
            short group_size,
            short bits,
            bool SWIZ = false>
        struct QuantizedBlockLoaderStaged {
          MLX_MTL_CONST short pack_factor = get_affine_pack_factor<bits, 8>();
          MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
          MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
          MLX_MTL_CONST short n_reads = (BCOLS_PACKED * BROWS) / tgp_size;
          MLX_MTL_CONST short n_words = n_reads * bytes_per_pack / 4;

          static_assert(
              BCOLS_PACKED * BROWS >= tgp_size &&
                  n_words * 4 == n_reads * bytes_per_pack,
              "Every thread loads whole words");
          static_assert(
              n_reads * pack_factor <= group_size && n_reads * pack_factor <= BCOLS,
              "A thread's values must lie in one row and quantization group");

          const short thread_idx;
          const short bi;
          const short bj;
          const device uint8_t* src;
          const device T* scales;
          const device T* biases;
          uint32_t raw[n_words];
          T scale;
          T bias;

          QuantizedBlockLoaderStaged(
              const device uint8_t* src_,
              const device T* scales_,
              const device T* biases_,
              const int src_ld,
              ushort simd_group_id,
              ushort simd_lane_id) thread
              : thread_idx(simd_group_id * 32 + simd_lane_id),
                bi(n_reads* thread_idx / BCOLS_PACKED),
                bj((n_reads * thread_idx) % BCOLS_PACKED),
                src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
                    bj * bytes_per_pack),
                scales(scales_ + bi * src_ld / group_size),
                biases(biases_ + bi * src_ld / group_size) {}

          // k: first column of the step
          void fetch(const int k) thread {
            auto p = (const device uint32_t*)(src + k * bytes_per_pack / pack_factor);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_words; i++) {
              raw[i] = p[i];
            }
            if constexpr (SWIZ && BCOLS == 64 && group_size == 128 && (bits == 4 || bits == 6 || bits == 8)) {
              if ((k & 64) != 0) { return; }
            }
            const int g = (k + bj * pack_factor) / group_size;
            scale = scales[g];
            bias = biases[g];
          }

          // Dequantize into registers, then write 8 values per store
          void store(threadgroup T* dst) const thread {
            constexpr short n_vals = n_reads * pack_factor;
            static_assert(n_vals % 8 == 0, "8-value stores");
            T v[n_vals];
            // Unpack with shifts (constant indices keep it in registers)
            uint8_t b[n_words * 4];
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_words * 4; i++) {
              b[i] = uint8_t(raw[i / 4] >> (8 * (i % 4)));
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_reads; i++) {
              dequantize<T, pack_factor, bits>(
                  b + i * bytes_per_pack, scale, bias, v + i * pack_factor);
            }
            if constexpr (SWIZ) {
              const int rb = (bi / 4) * 64 + (bi % 4) * 8;
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < n_vals; i += 8) {
                const int col = bj * pack_factor + i, pn = col / 16, pc = ((col / 8) & 1) ^ (pn >> 1);
                *(threadgroup vec<T, 8>*)(dst + pn * 1024 + rb + pc * 32) = *(thread vec<T, 8>*)(v + i);
              }
            } else {
              dst += bi * dst_ld + bj * pack_factor;
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < n_vals; i += 8) {
                *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
              }
            }
          }
        };

        // Each simdgroup computes SM rows and prefetches the next activation tile.
        // Weights use two threadgroup buffers with one barrier between K steps.
        template <
            typename T,
            int group_size,
            int bits,
            typename U = T,
            int BM = 64,
            int BK = 64,
            int BN = 64,
            int SM = 16,
            bool SWIZ = false>
        METAL_FUNC void qmm_t_nax_staged_impl(
            const device uint32_t* w,
            const device T* scales,
            const device T* biases,
            const device T* x,
            device U* y,
            threadgroup T* Ws,
            const int K,
            const int N,
            const int M,
            const int k_end,
            uint3 tid [[threadgroup_position_in_grid]],
            uint simd_gid [[simdgroup_index_in_threadgroup]],
            uint simd_lid [[thread_index_in_simdgroup]]) {
          static_assert(BK == 64 && BN == 64, "64-column tiles");
          static_assert(SM > 0 && SM % 16 == 0 && BM % SM == 0, "Whole row fragments");
          static_assert(
              sizeof(T) == 2, "Two tiles fit threadgroup memory for 16-bit T");

          constexpr int pack_factor = get_affine_pack_factor<bits, 8>();
          constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
          constexpr int BK_padded = (BK + 16 / sizeof(T));
          constexpr int tile_size = SWIZ ? BN * BK : BN * BK_padded;

          using loader_w_t = QuantizedBlockLoaderStaged<
              T,
              BN,
              BK,
              BK_padded,
              (BM / SM) * SIMD_SIZE,
              group_size,
              bits,
              SWIZ>;
          using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;

          const int K_w = K * bytes_per_pack / pack_factor;
          const int K_g = K / group_size;
          const int y_row = tid.y * BM;
          const int y_col = tid.x * BN;

          loader_w_t loader_w(
              (const device uint8_t*)w + y_col * K_w,
              scales + y_col * K_g,
              biases + y_col * K_g,
              K,
              simd_gid,
              simd_lid);

          // This simdgroup's rows and the two rows each thread holds in a fragment
          const int tile_rows = min(BM, M - y_row);
          constexpr int TM = SM / 16;
          const int sm = SM * int(simd_gid);
          const int rows = min(SM, tile_rows - sm);
          const short2 sc = BaseNAXFrag::get_coord();
          const device T* x0[TM];
          const device T* x1[TM];
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < TM; m++) {
            const int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
            const int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
            x0[m] = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
            x1[m] = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;
          }

          NAXTile<float, TM, BN / 16> Dtile;
          Dtile.clear();
          if constexpr (SWIZ) {
            loader_w.fetch(0);
            loader_w.store(Ws);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0, it = 0; k < k_end; k += BK, it++) {
              const bool more = k + BK < k_end;
              if (more) loader_w.fetch(k + BK);
              if (rows > 0) {
                const threadgroup T* ws = Ws + (it & 1) * tile_size;
                _Pragma("clang loop unroll_count(2)")
                for (short s = 0; s < BK / 16; s++) {
                  frag_t a_s[TM];
                  STEEL_PRAGMA_UNROLL for (short m = 0; m < TM; m++) {
                    const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0[m] + k + s * 16);
                    const vec<T, 4> a1 = *(const device vec<T, 4>*)(x1[m] + k + s * 16);
                    STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) {
                      a_s[m][c] = a0[c]; a_s[m][4 + c] = a1[c];
                    }
                  }
                  const int lo = (int(simd_lid) * 4) ^ ((s >> 1) * 32);
                  STEEL_PRAGMA_UNROLL for (short j = 0; j < BN / 16; j += 2) {
                    const threadgroup T* p0 = ws + s * 1024 + j * 256 + lo, *p1 = p0 + 256;
                    frag_t b0, b1;
                    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
                      const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0 + h * 128);
                      const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p1 + h * 128);
                      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) {
                        b0[h * 4 + c] = u0[c]; b1[h * 4 + c] = u1[c];
                      }
                    }
                    STEEL_PRAGMA_UNROLL for (short m = 0; m < TM; m++) {
                      BaseNAXFrag::mma(Dtile.frag_at(m, j), Dtile.frag_at(m, j + 1), a_s[m],
                          metal::bool_constant<false>{}, b0, b1, metal::bool_constant<true>{});
                    }
                  }
                }
              }
              if (more) {
                loader_w.store(Ws + ((it + 1) & 1) * tile_size);
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
            }
            if (rows <= 0) return;
            y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
            if (rows == SM) Dtile.store(y, N); else Dtile.store_safe(y, N, short2(BN, rows));
            return;
          }
          vec<T, 4> a_cur[BK / 16][TM][2];
          vec<T, 4> a_next[BK / 16][TM][2];

          loader_w.fetch(0);
          loader_w.store(Ws);
          if (rows > 0) {
            STEEL_PRAGMA_UNROLL
            for (short s = 0; s < BK / 16; s++) {
              STEEL_PRAGMA_UNROLL
              for (short m = 0; m < TM; m++) {
                a_cur[s][m][0] = *(const device vec<T, 4>*)(x0[m] + s * 16);
                a_cur[s][m][1] = *(const device vec<T, 4>*)(x1[m] + s * 16);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int k = 0, it = 0; k < k_end; k += BK, it++) {
            const bool more = k + BK < k_end;
            if (more) {
              loader_w.fetch(k + BK);
            }
            if (rows > 0) {
              const int kn = more ? k + BK : k;
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short m = 0; m < TM; m++) {
                  a_next[s][m][0] = *(const device vec<T, 4>*)(x0[m] + kn + s * 16);
                  a_next[s][m][1] = *(const device vec<T, 4>*)(x1[m] + kn + s * 16);
                }
              }
              const threadgroup T* ws =
                  Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < BN / 16; j += 2) {
                  const threadgroup T* p0 = ws + (j * 16) * BK_padded + s * 16;
                  const threadgroup T* p1 = p0 + 16 * BK_padded;
                  frag_t b0;
                  frag_t b1;
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    const vec<T, 4> u0 =
                        *(const threadgroup vec<T, 4>*)(p0 + h * 8 * BK_padded);
                    const vec<T, 4> u1 =
                        *(const threadgroup vec<T, 4>*)(p1 + h * 8 * BK_padded);
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; c++) {
                      b0[h * 4 + c] = u0[c];
                      b1[h * 4 + c] = u1[c];
                    }
                  }
                  STEEL_PRAGMA_UNROLL
                  for (short m = 0; m < TM; m++) {
                    frag_t a;
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; c++) {
                      a[c] = a_cur[s][m][0][c];
                      a[4 + c] = a_cur[s][m][1][c];
                    }
                    BaseNAXFrag::mma(
                        Dtile.frag_at(m, j),
                        Dtile.frag_at(m, j + 1),
                        a,
                        metal::bool_constant<false>{},
                        b0,
                        b1,
                        metal::bool_constant<true>{});
                  }
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short m = 0; m < TM; m++) {
                  a_cur[s][m][0] = a_next[s][m][0];
                  a_cur[s][m][1] = a_next[s][m][1];
                }
              }
            }
            if (more) {
              loader_w.store(Ws + ((it + 1) & 1) * tile_size);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }

          if (rows <= 0) {
            return;
          }
          y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
          if (rows == SM) {
            Dtile.store(y, N);
          } else {
            Dtile.store_safe(y, N, short2(BN, rows));
          }
        }
        """#
}

extension Qwen4ExpGDNHalfOut {
    /// Strict opt-in (`1/true/on/yes/force/race/auto`); default off.
    static func parseOptIn(_ raw: String?) -> Bool {
        let r = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["1", "true", "on", "yes", "force", "race", "auto"].contains(r)
    }
    static let joinEnabled = parseOptIn(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_HALF_OUT_JOIN"])

    nonisolated(unsafe) static var joinVerified = false

    static func launchJoined(first: MLXArray, _ x: MLXArray, _ q: QuantizedLinear) -> MLXArray? {
        guard joinEnabled, joinVerified else { return nil }
        if Qwen4ExpPrefillDense.active, let y = Qwen4ExpPrefillDense.applyGDNOut(x, q) {
            return concatenated([first, y], axis: 0)
        }
        return runJoined(first: first, x, q)
    }

    private static func runJoined(first: MLXArray, _ x: MLXArray, _ q: QuantizedLinear)
        -> MLXArray?
    {
        let n = q.weight.dim(0)
        let k = q.weight.dim(1) * 4
        guard x.ndim == 2, first.ndim == 2, x.dim(1) == k, x.dtype == .bfloat16,
            first.dtype == x.dtype, first.dim(1) == n, n % 64 == 0
        else { return nil }
        let m = x.dim(0)
        guard m > 0, first.dim(0) == m, let biases = q.biases else { return nil }
        let out = joinKernel(
            [x, q.weight, q.scales, biases, first],
            template: [("T", x.dtype), ("K", k), ("N", n)],
            grid: (n / 64 * 128, (m + 63) / 64, 1), threadGroup: (128, 1, 1),
            outputShapes: [[2 * m, n]], outputDTypes: [x.dtype])
        guard out.count == 1, out[0].shape == [2 * m, n] else { return nil }
        return out[0]
    }

    static func preCheckJoin(_ linear: Linear?) {
        joinVerified = false
        guard joinEnabled, verified, let linear, let q = supports(linear) else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let k = q.weight.dim(1) * 4
        let ok =
            (try? withError { error -> Bool in
                for seed in 0 ..< 3 {
                    let half = seed == 2 ? 128 : 256
                    let x =
                        (MLXRandom.normal([2 * half, k], key: MLXRandom.key(UInt64(6330 + seed)))
                        * Float(seed == 1 ? 24 : 1)).asType(.bfloat16)
                    let a = x[..<half]
                    let b = x[half...]
                    let outA = launch(a, q)
                    let want = concatenated([outA, launch(b, q)], axis: 0)
                    guard let got = runJoined(first: outA, b, q) else { return false }
                    try error.check()
                    guard try Qwen4ExpGDNPrefill.sameBits([got], [want]) else { return false }
                }
                return true
            }) ?? false
        joinVerified = ok
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(
                String(
                    format:
                        "[qwen4-gdn-half-out-join] load-time check against the concatenated halves: %@, %.0f ms\\n",
                    ok ? "same, on" : "DIFFERENT, off", ms
                ).utf8))
    }

    private static let joinKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_half_out_staged_join",
        inputNames: ["x", "w", "scales", "biases", "first"],
        outputNames: ["y"],
        source: """
            alignas(16) threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            {
              const int rows_a = int(first_shape[0]);
              const int r0 = int(threadgroup_position_in_grid.y) * 64;
              const int c0 = int(threadgroup_position_in_grid.x) * 64;
              const uint lid = simdgroup_index_in_threadgroup * 32u + thread_index_in_simdgroup;
              for (uint i = lid; i < 512u; i += 128u) {
                const int r = r0 + int(i >> 3);
                if (r < rows_a) {
                  const size_t o = size_t(r) * size_t(N) + size_t(c0) + size_t(i & 7u) * 8;
                  *((device uint4*)(y + o)) = *((const device uint4*)(first + o));
                }
              }
            }
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16>(
                w, scales, biases, x, y + size_t(first_shape[0]) * size_t(N), Ws, K, N,
                int(x_shape[0]), K, threadgroup_position_in_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            \(KernelScratch.clear("Ws"))
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + staged + "\n",
        ensureRowContiguous: true)
}
