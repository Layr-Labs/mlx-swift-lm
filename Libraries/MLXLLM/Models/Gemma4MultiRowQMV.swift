import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN
import os

/// A default-off multi-row quantized matrix-vector product for large Gemma 4
/// projections (the tied LM head at 64K or more outputs). Each output row uses
/// the parent single-row qmv arithmetic; one threadgroup tile reads each weight
/// block once for two (4-bit) or four (8-bit) input rows.
enum Gemma4MultiRowQMV {
    static let switchKey = "DARKBLOOM_GEMMA4_MULTIROW_QMV"
    static let enabledByEnvironment = isEnabled(for: ProcessInfo.processInfo.environment[switchKey])
    @TaskLocal static var enabledOverride: Bool?

    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    static func isEnabled(for value: String?) -> Bool { value == "1" }

    /// Smaller outputs stay on the parent route: small weights already serve
    /// from cache and the coarser grid would reduce occupancy.
    static let defaultMinimumOutputRows = 65536
    @TaskLocal static var minimumOutputRowsOverride: Int?
    static var minimumOutputRows: Int { minimumOutputRowsOverride ?? defaultMinimumOutputRows }

    private static let logger = Logger(subsystem: "darkbloom", category: "Gemma4MultiRowQMV")

    struct Geometry: Hashable {
        let bits: Int
        let groupSize: Int
        let dtype: DType
    }

    #if canImport(Metal)
    /// The route's kernels and their per-geometry readiness. Production compiles
    /// each kernel at first eligible use; a test substitutes its own kernels.
    final class Kernels: @unchecked Sendable {
        let bits4: MLXFast.MLXFastKernel
        let bits8: MLXFast.MLXFastKernel
        private let lock = NSLock()
        private var readiness: [Geometry: Bool] = [:]

        init(bits4: MLXFast.MLXFastKernel, bits8: MLXFast.MLXFastKernel) {
            self.bits4 = bits4
            self.bits8 = bits8
        }

        func kernel(bits: Int) -> MLXFast.MLXFastKernel {
            bits == 4 ? bits4 : bits8
        }

        /// Whether this GPU compiled the kernel and wrote the parent qmv bytes
        /// on the probe rows. A failure logs once and keeps the parent route.
        func ready(_ geometry: Geometry) -> Bool {
            lock.withLock {
                if let known = readiness[geometry] { return known }
                let failure = Gemma4MultiRowQMV.probe(geometry: geometry, kernels: self)
                if let failure {
                    Gemma4MultiRowQMV.logger.error(
                        "gemma4_multirow_qmv_unavailable bits=\(geometry.bits, privacy: .public) group=\(geometry.groupSize, privacy: .public) dtype=\(String(describing: geometry.dtype), privacy: .public) fallback=parent error=\(failure, privacy: .public)"
                    )
                }
                readiness[geometry] = failure == nil
                return failure == nil
            }
        }
    }

    @TaskLocal static var kernels: Kernels = Gemma4MultiRowQMV.production

    static let production = Kernels(
        bits4: MLXFast.metalKernel(
            name: "gemma4_multirow_qmv_bits4",
            inputNames: ["x", "w", "scales", "biases", "params"],
            outputNames: ["y"],
            source: source(bits: 4, rowsPerSimdgroup: 4, vectorsPerTile: 2),
            header: header, ensureRowContiguous: true),
        bits8: MLXFast.metalKernel(
            name: "gemma4_multirow_qmv_bits8",
            inputNames: ["x", "w", "scales", "biases", "params"],
            outputNames: ["y"],
            source: source(bits: 8, rowsPerSimdgroup: 2, vectorsPerTile: 4),
            header: header, ensureRowContiguous: true))

    // Input loading and dot products of the parent affine qmv kernels
    // (mlx/backend/metal/kernels/quantized.h: load_vector, qdot), with the
    // weight block loaded once for all input rows of the tile.
    private static let header = """
        #include <metal_simdgroup>
        #include <metal_stdlib>
        using namespace metal;

        template <typename T, int bits>
        inline float gemma4_qmv_load8(const device T* x, thread float* xt) {
          float sum = 0;
          if (bits == 4) {
            for (int i = 0; i < 8; i += 4) {
              sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
              xt[i] = x[i];
              xt[i + 1] = x[i + 1] / 16.0f;
              xt[i + 2] = x[i + 2] / 256.0f;
              xt[i + 3] = x[i + 3] / 4096.0f;
            }
          } else {
            for (int i = 0; i < 8; i++) {
              sum += x[i];
              xt[i] = x[i];
            }
          }
          return sum;
        }

        template <int bits>
        inline float gemma4_qmv_dot(
            const thread float* xt, uint32_t w0, uint32_t w1,
            float scale, float bias, float sum) {
          float accum = 0;
          if (bits == 4) {
            const uint16_t h0 = uint16_t(w0 & 0xffff);
            const uint16_t h1 = uint16_t((w0 >> 16) & 0xffff);
            accum +=
                (xt[0] * (h0 & 0x000f) +
                 xt[1] * (h0 & 0x00f0) +
                 xt[2] * (h0 & 0x0f00) +
                 xt[3] * (h0 & 0xf000));
            accum +=
                (xt[4] * (h1 & 0x000f) +
                 xt[5] * (h1 & 0x00f0) +
                 xt[6] * (h1 & 0x0f00) +
                 xt[7] * (h1 & 0xf000));
          } else {
            accum += xt[0] * float(w0 & 0xff);
            accum += xt[1] * float((w0 >> 8) & 0xff);
            accum += xt[2] * float((w0 >> 16) & 0xff);
            accum += xt[3] * float((w0 >> 24) & 0xff);
            accum += xt[4] * float(w1 & 0xff);
            accum += xt[5] * float((w1 >> 8) & 0xff);
            accum += xt[6] * float((w1 >> 16) & 0xff);
            accum += xt[7] * float((w1 >> 24) & 0xff);
          }
          return scale * accum + sum * bias;
        }
        """

    private static func source(bits: Int, rowsPerSimdgroup: Int, vectorsPerTile: Int) -> String {
        let threadgroupRows = rowsPerSimdgroup * 2
        var lines: [String] = []
        lines.append(
            """
            const int M = params[0];
            const int N = params[1];
            const int K = params[2];
            const int GROUP = params[3];
            const int BITS = \(bits);
            const int tg_y = int(threadgroup_position_in_grid.y);
            const int tg_z = int(threadgroup_position_in_grid.z);
            const int simd_gid = int(simdgroup_index_in_threadgroup);
            const int simd_lid = int(thread_index_in_simdgroup);
            const int out_row = tg_y * \(threadgroupRows) + simd_gid * \(rowsPerSimdgroup);
            const int b_base = tg_z * \(vectorsPerTile);
            if (out_row >= N || b_base >= M) { return; }
            const int in_vec_size_w = K * BITS / 8;
            const int in_vec_size_g = K / GROUP;
            const int scale_step = GROUP / 8;
            const int bytes_per_thread_block = 8 * BITS / 8;
            """)
        for row in 0 ..< rowsPerSimdgroup {
            lines.append(
                """
                const int row\(row) = min(out_row + \(row), N - 1);
                const device uint8_t* wp\(row) = reinterpret_cast<const device uint8_t*>(w) + size_t(row\(row)) * in_vec_size_w + simd_lid * bytes_per_thread_block;
                const device T* sp\(row) = scales + size_t(row\(row)) * in_vec_size_g + (simd_lid / scale_step);
                const device T* bp\(row) = biases + size_t(row\(row)) * in_vec_size_g + (simd_lid / scale_step);
                """)
        }
        for row in 0 ..< rowsPerSimdgroup {
            for vector in 0 ..< vectorsPerTile {
                lines.append("float res\(row)_\(vector) = 0.0f;")
            }
        }
        for vector in 0 ..< vectorsPerTile {
            lines.append(
                "const device T* xp\(vector) = x + size_t(b_base + min(\(vector), max(0, min(\(vectorsPerTile), M - b_base) - 1))) * K + simd_lid * 8;"
            )
        }
        lines.append("const int blocks = K / 256;")
        lines.append("for (int blk = 0; blk < blocks; blk++) {")
        for row in 0 ..< rowsPerSimdgroup {
            lines.append(
                "const uint32_t w\(row)_0 = reinterpret_cast<const device uint32_t*>(wp\(row))[0];")
            if bits == 8 {
                lines.append(
                    "const uint32_t w\(row)_1 = reinterpret_cast<const device uint32_t*>(wp\(row))[1];"
                )
            }
            lines.append("const float s\(row) = sp\(row)[0];")
            lines.append("const float b\(row) = bp\(row)[0];")
        }
        for vector in 0 ..< vectorsPerTile {
            lines.append("float xt\(vector)[8];")
            lines.append(
                "const float sum\(vector) = gemma4_qmv_load8<T, BITS>(xp\(vector), xt\(vector));")
            lines.append("xp\(vector) += 256;")
            for row in 0 ..< rowsPerSimdgroup {
                let high = bits == 4 ? "0u" : "w\(row)_1"
                lines.append(
                    "res\(row)_\(vector) += gemma4_qmv_dot<BITS>(xt\(vector), w\(row)_0, \(high), s\(row), b\(row), sum\(vector));"
                )
            }
        }
        for row in 0 ..< rowsPerSimdgroup {
            lines.append("wp\(row) += 256 * BITS / 8;")
            lines.append("sp\(row) += 256 / GROUP;")
            lines.append("bp\(row) += 256 / GROUP;")
        }
        lines.append("}")
        lines.append("const int b_count = min(\(vectorsPerTile), M - b_base);")
        for row in 0 ..< rowsPerSimdgroup {
            for vector in 0 ..< vectorsPerTile {
                lines.append(
                    """
                    {
                      const float rv = simd_sum(res\(row)_\(vector));
                      if (simd_lid == 0 && out_row + \(row) < N && \(vector) < b_count) {
                        y[size_t(b_base + \(vector)) * N + out_row + \(row)] = static_cast<T>(rv);
                      }
                    }
                    """)
            }
        }
        return lines.joined(separator: "\n")
    }

    /// The parent broadcast route's bytes for probe rows, or nil where the
    /// kernel is ineligible. The switch is checked by callers before this call.
    static func project(
        _ input: MLXArray, weight: MLXArray, scales: MLXArray,
        biases: MLXArray?, groupSize: Int, bits: Int
    ) -> MLXArray? {
        guard isEnabled, let biases else { return nil }
        guard Device.defaultDevice().deviceType == .gpu,
            MLXProcessStreams.isOnDefaultGPUStream,
            bits == 4 || bits == 8,
            groupSize == 64 || groupSize == 32,
            input.ndim == 3, input.dim(1) == 1,
            input.dtype == .bfloat16 || input.dtype == .float16,
            scales.dtype == input.dtype, biases.dtype == input.dtype,
            weight.ndim == 2, weight.dtype == .uint32
        else { return nil }
        let rows = input.dim(0)
        let k = input.dim(2)
        let n = weight.dim(0)
        guard rows >= 2,
            n >= minimumOutputRows, n % 8 == 0,
            k >= 256, k % 256 == 0,
            !(bits == 4 && k % 512 == 0),
            weight.shape == [n, k * bits / 32],
            scales.shape == [n, k / groupSize],
            biases.shape == [n, k / groupSize]
        else { return nil }
        let active = Self.kernels
        let geometry = Geometry(bits: bits, groupSize: groupSize, dtype: input.dtype)
        guard active.ready(geometry) else { return nil }
        return launch(
            input, weight: weight, scales: scales, biases: biases,
            groupSize: groupSize, bits: bits, kernels: active)
    }

    private static func launch(
        _ input: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
        groupSize: Int, bits: Int, kernels: Kernels
    ) -> MLXArray {
        let rows = input.dim(0)
        let k = input.dim(2)
        let n = weight.dim(0)
        let params = MLXArray([Int32(rows), Int32(n), Int32(k), Int32(groupSize)])
        let rowsPerSimdgroup = bits == 4 ? 4 : 2
        let vectorsPerTile = bits == 4 ? 2 : 4
        let threadgroupRows = rowsPerSimdgroup * 2
        let tiles = (rows + vectorsPerTile - 1) / vectorsPerTile
        let x = input.reshaped([rows, k])
        return kernels.kernel(bits: bits)(
            [x, weight, scales, biases, params],
            template: [("T", input.dtype)],
            grid: (32, 2 * (n / threadgroupRows), tiles),
            threadGroup: (32, 2, 1),
            outputShapes: [[rows, 1, n]],
            outputDTypes: [input.dtype])[0]
    }

    /// Compiles the kernel on probe rows and compares its bytes with the parent
    /// broadcast quantizedMM on this GPU. Returns nil when both match.
    private static func probe(geometry: Geometry, kernels: Kernels) -> String? {
        let bits = geometry.bits
        let group = geometry.groupSize
        let dtype = geometry.dtype
        let n = 64
        let k = 256
        let rows = 2
        let packedWidth = k * bits / 32
        let weight = MLXArray(
            (0 ..< n * packedWidth).map {
                UInt32(truncatingIfNeeded: $0 &* 1_664_525 &+ 1_013_904_223)
            },
            [n, packedWidth])
        let scaleCount = n * (k / group)
        let scales = MLXArray(
            (0 ..< scaleCount).map { Float($0 % 19 + 1) / 128 }, [n, k / group]
        ).asType(dtype)
        let biases = MLXArray(
            (0 ..< scaleCount).map { Float($0 % 17 - 8) / 128 }, [n, k / group]
        ).asType(dtype)
        let input = MLXArray(
            (0 ..< rows * k).map { sin(Float($0) * 0.37) + Float($0 % 7 - 3) / 128 },
            [rows, 1, k]
        ).asType(dtype)
        do {
            return try withError { error -> String? in
                let expected = quantizedMM(
                    input, weight.expandedDimensions(axis: 0),
                    scales: scales.expandedDimensions(axis: 0),
                    biases: biases.expandedDimensions(axis: 0),
                    transpose: true, groupSize: group, bits: bits)
                let actual = launch(
                    input, weight: weight, scales: scales, biases: biases,
                    groupSize: group, bits: bits, kernels: kernels)
                eval(expected, actual)
                try error.check()
                guard expected.shape == actual.shape, expected.dtype == actual.dtype else {
                    return "shape or dtype differs"
                }
                guard expected.asData(access: .copy).data == actual.asData(access: .copy).data
                else {
                    return "bytes differ"
                }
                return nil
            }
        } catch {
            return "\(error)"
        }
    }
    #else
    static func project(
        _ input: MLXArray, weight: MLXArray, scales: MLXArray,
        biases: MLXArray?, groupSize: Int, bits: Int
    ) -> MLXArray? {
        nil
    }
    #endif
}
