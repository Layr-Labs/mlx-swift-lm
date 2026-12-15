import Foundation
import MLX

/// The row-exact kernel pipelines a task dispatches, for tests. MLX compiles a
/// custom kernel once for each set of template values, at its first dispatch;
/// each recorded key is one such set (kernel name and template values).
/// Nothing is recorded unless the task binds `log`.
enum ModelOptRowExactPipelines {
    final class Log: @unchecked Sendable {
        private let lock = NSLock()
        private var keys = Set<String>()

        var recorded: Set<String> { lock.withLock { keys } }

        fileprivate func insert(_ key: String) { _ = lock.withLock { keys.insert(key) } }
    }

    @TaskLocal static var log: Log?

    static func record(_ kernel: String, _ template: [(String, any KernelTemplateArg)]) {
        guard let log else { return }
        log.insert(kernel + template.map { " \($0.0)=\($0.1)" }.joined())
    }
}

/// Row-exact matrix-vector products for 1 to 16 rows. Every row of the result
/// is bit-identical to MLX's single-vector product (`GEMVKernel::run`,
/// `kernels/gemv.h` at mlx cb77239b, non-transposed, SM 1, SN 32, TN 4) on
/// that row alone, while one dispatch reads each weight once for up to
/// `rowsPerDispatch` rows: the same per-output order of products, simd
/// shuffles and threadgroup sums, kept in separate accumulators per row.
/// Weights are dense (dtype T) or E4M3FN bytes decoded with the eager
/// ModelOpt rounding `T(decode(byte) * scale)`.
public enum ModelOptRowExact {
    public static let maximumRows = 16
    static let rowsPerDispatch = 8
    /// Applies the FP8 activation cast inside the product (default); cleared
    /// only to measure the separate cast pass.
    nonisolated(unsafe) static var fusedActivation = true
    /// Benchmarks only: (output rows per thread, simdgroups per threadgroup)
    /// in place of MLX's choice; the per-output order is unchanged.
    nonisolated(unsafe) static var geometryOverride: (Int, Int)?

    /// How a product schedules its work. Every schedule gives the same bytes:
    /// only where the FP8 activation cast runs and how output rows map to
    /// threads change, never the order of a row's sums.
    public struct Schedule: Sendable, Equatable {
        /// The FP8 activation cast runs once per activation as its own pass,
        /// not inside the product for every weight row a thread reads.
        public var separateActivationCast: Bool
        /// Two output rows per thread and one simdgroup per threadgroup,
        /// which keeps eight accumulator sets in registers.
        public var twoRowsPerThread: Bool

        public init(separateActivationCast: Bool, twoRowsPerThread: Bool) {
            self.separateActivationCast = separateActivationCast
            self.twoRowsPerThread = twoRowsPerThread
        }

        /// MLX's one-row geometry with the cast inside the product.
        public static let standard = Schedule(
            separateActivationCast: false, twoRowsPerThread: false)
        /// Both switches: the schedule for verify windows of up to 16 rows.
        public static let windows = Schedule(separateActivationCast: true, twoRowsPerThread: true)
    }

    private static let kernel = MLXFast.metalKernel(
        name: "modelopt_row_exact_gemv",
        inputNames: ["mat", "scale", "in_vec", "act_multipliers", "act_bound"],
        outputNames: ["out_vec"],
        source: source,
        header: ThreadgroupScratch.metalSource + ModelOptActivationKernels.header + vectorHeader)

    static let source = """
            constexpr int SM = 1;
            constexpr int SN = 32;
            constexpr int TN = 4;
            constexpr int threadsM = BM * SM;
            constexpr int threadsN = BN * SN;
            constexpr int blockM = threadsM * TM;
            constexpr int blockN = threadsN * TN;
            constexpr int tgp_size = BN > 1 ? BN * (blockM + TM) : 1;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const uint simd_lid = thread_index_in_simdgroup;
            const float weight_scale = scale[0];
            const float nan_value = metal::numeric_limits<float>::quiet_NaN();
            thread float result[V][TM];
            for (int v = 0; v < V; v++) {
                for (int tm = 0; tm < TM; tm++) {
                    result[v][tm] = 0;
                }
            }
            thread T inter[TN];
            thread float v_coeff[V][TN];
            const int thrM = 0;
            const int thrN = int(simd_lid);
            const int sgN = BN != 1 ? (simd_gid % BN) : 0;
            const int simdM = BN != 1 ? SM * (simd_gid / BN) : int(SM * simd_gid);
            const int simdN = BN != 1 ? SN * (simd_gid % BN) : 0;
            int bm = (simdM + thrM) * TM;
            int bn = (simdN + thrN) * TN;
            int out_row = threadgroup_position_in_grid.x * blockM + bm;
            if (out_row >= N) {
                return;
            }
            // Only BN > 1 uses it, and then BM is 1: the whole threadgroup takes the return above.
            alignas(16) threadgroup float tgp_memory[V * tgp_size];
            out_row = out_row + TM <= N ? out_row : N - TM;
            const device auto* rows = mat + size_t(out_row) * K;
            constexpr int n_iter = K / blockN;
            constexpr int leftover = K - blockN * n_iter;
            for (int i = 0; i < n_iter; ++i) {
                for (int v = 0; v < V; v++) {
                    for (int tn = 0; tn < TN; tn++) {
                        v_coeff[v][tn] = modelopt_row_exact_vector<T, ACT>(
                            in_vec[v * K + bn + tn], act_multipliers, act_bound);
                    }
                }
                int mat_offset = 0;
                for (int tm = 0; tm < TM; tm++) {
                    for (int tn = 0; tn < TN; tn++) {
                        if constexpr (FP8) {
                            const uint8_t code = rows[mat_offset + bn + tn];
                            const float decoded =
                                (code & 0x7F) == 0x7F ? nan_value : modelopt_e4m3_value(code);
                            inter[tn] = static_cast<T>(decoded * weight_scale);
                        } else {
                            inter[tn] = static_cast<T>(rows[mat_offset + bn + tn]);
                        }
                    }
                    for (int v = 0; v < V; v++) {
                        for (int tn = 0; tn < TN; tn++) {
                            result[v][tm] += inter[tn] * v_coeff[v][tn];
                        }
                    }
                    mat_offset += K;
                }
                bn += blockN;
            }
            if (leftover > 0) {
                for (int v = 0; v < V; v++) {
                    for (int tn = 0; tn < TN; tn++) {
                        v_coeff[v][tn] =
                            bn + tn < K
                            ? modelopt_row_exact_vector<T, ACT>(
                                in_vec[v * K + bn + tn], act_multipliers, act_bound)
                            : 0.0f;
                    }
                }
                for (int tm = 0; tm < TM; tm++) {
                    for (int tn = 0; tn < TN; tn++) {
                        if (bn + tn < K) {
                            if constexpr (FP8) {
                                const uint8_t code = rows[tm * K + bn + tn];
                                const float decoded =
                                    (code & 0x7F) == 0x7F ? nan_value : modelopt_e4m3_value(code);
                                inter[tn] = static_cast<T>(decoded * weight_scale);
                            } else {
                                inter[tn] = static_cast<T>(rows[tm * K + bn + tn]);
                            }
                        } else {
                            inter[tn] = T(0);
                        }
                    }
                    for (int v = 0; v < V; v++) {
                        for (int tn = 0; tn < TN; tn++) {
                            result[v][tm] += inter[tn] * v_coeff[v][tn];
                        }
                    }
                }
            }
            for (int v = 0; v < V; v++) {
                for (int tm = 0; tm < TM; tm++) {
                    for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
                        result[v][tm] += simd_shuffle_down(result[v][tm], sn);
                    }
                }
            }
            if (BN > 1) {
                if (thrN == 0) {
                    for (int v = 0; v < V; v++) {
                        threadgroup float* tgp_results =
                            tgp_memory + v * tgp_size + sgN * (blockM + TM) + bm;
                        for (int tm = 0; tm < TM; tm++) {
                            tgp_results[tm] = result[v][tm];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_none);
                    if (sgN == 0) {
                        for (int v = 0; v < V; v++) {
                            threadgroup float* tgp_results =
                                tgp_memory + v * tgp_size + sgN * (blockM + TM) + bm;
                            for (int sgn = 1; sgn < BN; sgn++) {
                                for (int tm = 0; tm < TM; tm++) {
                                    result[v][tm] += tgp_results[sgn * (blockM + TM) + tm];
                                }
                            }
                        }
                    }
                }
            }
            if (simdN == 0 && thrN == 0) {
                for (int v = 0; v < V; v++) {
                    for (int tm = 0; tm < TM; tm++) {
                        out_vec[v * N + out_row + tm] = static_cast<T>(result[v][tm]);
                    }
                }
            }
            if (BN > 1) {
                threadgroup_clear(simd_gid * 32 + simd_lid, 32 * BN * BM, tgp_memory);
            }
        """

    static let vectorHeader = """

            // A vector element as the product reads it: as is, or (ACT) first
            // through the exact FP8 activation cast of
            // `ModelOptActivationKernels.fp8`, rounded to T as that kernel
            // stores it.
            template <typename T, bool ACT, typename Scalars>
            inline float modelopt_row_exact_vector(T raw, Scalars multipliers, Scalars bound) {
                if (!ACT) {
                    return static_cast<float>(raw);
                }
                const float scaled = static_cast<float>(raw) * multipliers[0];
                const uint8_t bits = modelopt_e4m3_bits(scaled);
                const float nan_value = metal::numeric_limits<float>::quiet_NaN();
                const float decoded = (bits & 0x7F) == 0x7F ? nan_value : modelopt_e4m3_value(bits);
                const bool invalid = metal::isnan(scaled) || metal::abs(scaled) > bound[0];
                return static_cast<float>(
                    static_cast<T>(invalid ? nan_value : decoded * multipliers[1]));
            }
        """

    /// `[V, N]` products of `vectors` (`[V, K]`, dtype T, 1 <= V <= 16, K > 64)
    /// with rows `mat` (`[N, K]`): dtype T, or uint8 E4M3FN with `scale` (`[1]`
    /// float32). `splitsK` is MLX's choice for the one-row call being
    /// reproduced (8 simdgroups across K, as when K >= 16 * outputs); the
    /// other geometry only schedules work.
    /// `activation` (`multipliers`, `overflowBound` of
    /// `ModelOptActivationKernels.fp8`) applies that exact FP8 activation cast
    /// to `vectors` inside the product instead of in a separate pass.
    /// `schedule` changes only how the work is laid out.
    static func product(
        _ mat: MLXArray, scale: MLXArray?, vectors: MLXArray, splitsK: Bool,
        activation: (multipliers: MLXArray, overflowBound: MLXArray)? = nil,
        schedule: Schedule = .standard
    ) -> MLXArray {
        if let activation, !fusedActivation || schedule.separateActivationCast {
            return product(
                mat, scale: scale,
                vectors: ModelOptActivationKernels.fp8(
                    vectors, multipliers: activation.multipliers,
                    overflowBound: activation.overflowBound),
                splitsK: splitsK, schedule: schedule)
        }
        // More than 8 accumulator sets per thread spill registers (measured
        // slower than one-row calls at 16); larger batches run in chunks.
        if vectors.dim(0) > rowsPerDispatch {
            return concatenated(
                stride(from: 0, to: vectors.dim(0), by: rowsPerDispatch).map {
                    product(
                        mat, scale: scale,
                        vectors: vectors[$0 ..< min(vectors.dim(0), $0 + rowsPerDispatch)],
                        splitsK: splitsK, activation: activation, schedule: schedule)
                }, axis: 0)
        }
        let (outputs, inputs) = (mat.dim(0), mat.dim(1))
        let count = vectors.dim(0)
        var bm = splitsK ? 1 : (outputs >= 4096 ? 8 : 4)
        let bn = splitsK ? 8 : 1
        var tm = outputs < 4 ? 1 : 4
        // Rows per thread and simdgroups per threadgroup only schedule work.
        if let (rows, simdgroups) = geometryOverride, outputs >= rows {
            (tm, bm) = (rows, splitsK ? 1 : simdgroups)
        } else if schedule.twoRowsPerThread, outputs >= 2 {
            (tm, bm) = (2, 1)
        }
        let groups = (outputs + bm * tm - 1) / (bm * tm)
        let unit = MLXArray([Float(1)])
        let template: [(String, any KernelTemplateArg)] = [
            ("T", vectors.dtype), ("BM", bm), ("BN", bn), ("TM", tm), ("K", inputs),
            ("N", outputs), ("V", count), ("FP8", mat.dtype == .uint8),
            ("ACT", activation != nil),
        ]
        ModelOptRowExactPipelines.record("modelopt_row_exact_gemv", template)
        return kernel(
            [
                mat, scale ?? unit, vectors, activation?.multipliers ?? unit,
                activation?.overflowBound ?? unit,
            ],
            template: template,
            grid: (groups * 32, bn, bm), threadGroup: (32, bn, bm),
            outputShapes: [[count, outputs]], outputDTypes: [vectors.dtype])[0]
    }

    /// `x . weight^T` for `x` `[R, K]` (R <= 16, K > 64) and `weight` `[N, K]`
    /// of the same float dtype: row r is bit-identical to
    /// `matmul(x[r ..< r + 1], weight.transposed())` (MLX's single-vector
    /// product), with each weight read once per dispatch of up to eight rows.
    public static func matmul(_ x: MLXArray, _ weight: MLXArray) -> MLXArray {
        precondition(
            x.ndim == 2 && weight.ndim == 2 && x.dim(1) == weight.dim(1) && x.dim(1) > 64
                && (1 ... maximumRows).contains(x.dim(0)) && x.dtype == weight.dtype,
            "row-exact matmul needs [1...16, K>64] x [N, K] of one dtype")
        return product(
            weight, scale: nil, vectors: x,
            splitsK: x.dim(1) >= 16 * weight.dim(0))
    }
}
