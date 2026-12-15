import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// The Nemotron Super and ModelOpt kernels zero their threadgroup memory before
    /// they return, and give the bits of the same kernels without the clear.
    @Suite("Threadgroup scratch: Nemotron Super and ModelOpt kernels", .serialized)
    struct ThreadgroupScratchNemotronModelOptTests {
        /// `modelopt_nvfp4_dense_activation`'s row selection; the routed and sorted
        /// kernels share the same body.
        static let nvfp4DenseSelection = """
            const bool expert_valid = true;
            const uint expert = 0;
            const uint source_row = row;
            """

        @Test(arguments: [
            ("nemotron_super_mamba_gated_norm", NemotronSuperMambaStep.gatedNormSource),
            ("nemotron_super_expert_select", NemotronSuperMoEKernels.selectSource),
            ("nemotron_super_residual_rms_norm", NemotronSuperResidualNorm.source),
            (
                "modelopt_nvfp4_{routed,sorted,dense}_activation",
                ModelOptActivationKernels.nvfp4Body(selection: nvfp4DenseSelection)
            ),
            ("modelopt_row_exact_gemv", ModelOptRowExact.source),
            ("modelopt_nvfp4_expert_tiles", ModelOptNVFP4GroupedGEMM.tileSource),
            ("modelopt_nvfp4_grouped_gemm", ModelOptNVFP4GroupedGEMM.gemmSource),
        ])
        func kernelClearsItsScratchAfterItsLastUse(kernel: String, body: String) throws {
            try ThreadgroupScratchSourceCheck.expectClearsEveryArray(body, kernel: kernel)
        }

        private func expectSameBits(
            _ actual: MLXArray, _ expected: MLXArray,
            sourceLocation: SourceLocation = #_sourceLocation
        ) {
            func bits(_ array: MLXArray) -> [UInt32] {
                array.dtype.size == 2
                    ? array.view(dtype: .uint16).asArray(UInt16.self).map(UInt32.init)
                    : array.view(dtype: .uint32).asArray(UInt32.self)
            }
            eval(actual, expected)
            #expect(actual.shape == expected.shape, sourceLocation: sourceLocation)
            #expect(actual.dtype == expected.dtype, sourceLocation: sourceLocation)
            #expect(bits(actual) == bits(expected), sourceLocation: sourceLocation)
        }

        private func normal(_ shape: [Int], seed: UInt64, scale: Float = 1) -> MLXArray {
            MLXRandom.normal(shape, key: MLXRandom.key(seed)) * scale
        }

        @Test(arguments: [DType.bfloat16, .float16, .float32])
        func gatedNormKeepsItsBits(_ dtype: DType) {
            let (rows, groupSize, groups) = (3, 200, 4)
            let width = groupSize * groups
            let y = normal([rows, width], seed: 1, scale: 3).asType(dtype)
            let gate = normal([rows, width], seed: 2).asType(dtype)
            let weight = normal([width], seed: 3).asType(dtype)
            let reference = MLXFast.metalKernel(
                name: "nemotron_super_mamba_gated_norm_uncleared",
                inputNames: ["y", "gate", "weight", "eps"], outputNames: ["out"],
                source: ThreadgroupScratchSourceCheck.uncleared(
                    NemotronSuperMambaStep.gatedNormSource),
                header: NemotronSuperMambaStep.header)
            let threads = ((groupSize + 3) / 4 + 31) / 32 * 32
            let expected = reference(
                [y, gate, weight, MLXArray([Float(1e-5)])],
                template: [("T", dtype), ("GS", groupSize), ("GROUPS", groups)],
                grid: (threads * rows * groups, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows, width]], outputDTypes: [dtype])[0]
            let actual = NemotronSuperMambaStep.gatedNorm(
                y, gate: gate, weight: weight, groupSize: groupSize, eps: 1e-5)
            expectSameBits(actual, expected)
        }

        @Test(arguments: [(512, 22, true), (64, 8, false), (40, 1, true)])
        func expertSelectKeepsItsBits(experts: Int, topK: Int, normalize: Bool) {
            let rows = 5
            let gates = normal([rows, experts], seed: 4, scale: 2).asType(.bfloat16)
            let bias = normal([experts], seed: 5, scale: 0.05)
            let reference = MLXFast.metalKernel(
                name: "nemotron_super_expert_select_uncleared",
                inputNames: ["gates", "bias", "scale_factor"], outputNames: ["indices", "scores"],
                source: ThreadgroupScratchSourceCheck.uncleared(
                    NemotronSuperMoEKernels.selectSource))
            let threads = (experts + 31) / 32 * 32
            let expected = reference(
                [gates, bias, MLXArray([Float(2.5)])],
                template: [("E", experts), ("K", topK), ("NORMALIZE", normalize && topK > 1)],
                grid: (threads * rows, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows, topK], [rows, topK]], outputDTypes: [.uint32, .float32])
            let (indices, scores) = NemotronSuperMoEKernels.select(
                gates: gates, bias: bias, topK: topK, scalingFactor: 2.5, normalize: normalize)
            expectSameBits(indices, expected[0])
            expectSameBits(scores, expected[1])
        }

        @Test(arguments: [(4096, true), (100, false), (64, true)])
        func residualNormKeepsItsBits(width: Int, extra: Bool) {
            let rows = 3
            let x = normal([rows, width], seed: 6, scale: 2).asType(.bfloat16)
            let y = normal([rows, width], seed: 7).asType(.bfloat16)
            let more = normal([rows, width], seed: 8).asType(.bfloat16)
            let weight = normal([width], seed: 9).asType(.bfloat16)
            let reference = MLXFast.metalKernel(
                name: "nemotron_super_residual_rms_norm_uncleared",
                inputNames: ["x", "y", "extra", "w", "eps"], outputNames: ["sum", "normed"],
                source: ThreadgroupScratchSourceCheck.uncleared(NemotronSuperResidualNorm.source))
            let threads = ((width + 3) / 4 + 31) / 32 * 32
            let expected = reference(
                [x, y, extra ? more : y, weight, MLXArray([Float(1e-5)])],
                template: [("T", DType.bfloat16), ("D", width), ("EXTRA", extra)],
                grid: (threads * rows, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows, width], [rows, width]], outputDTypes: [.bfloat16, .bfloat16])
            let actual = NemotronSuperResidualNorm.apply(
                x, y, extra: extra ? more : nil, weight: weight, eps: 1e-5)
            expectSameBits(actual.sum, expected[0])
            expectSameBits(actual.normed, expected[1])
        }

        @Test(arguments: [(1024, DType.float32), (100, .bfloat16), (3000, .float32)])
        func nvfp4DenseActivationKeepsItsBits(inputs: Int, output: DType) {
            // Row 1 overflows the E4M3 boundary and row 2 holds a NaN: both become NaN.
            var x = normal([4, inputs], seed: 10, scale: 3)
            x[1, 0] = MLXArray(Float(1e4))
            x[2, 1] = MLXArray(Float.nan)
            x = x.asType(.bfloat16)
            let globalScale = MLXArray([Float(2688 * 0.004)])
            let overflowDivisor = MLXArray([Float(0.05)])
            let reference = MLXFast.metalKernel(
                name: "modelopt_nvfp4_dense_activation_uncleared",
                inputNames: ["x", "global_scale", "overflow_divisor"], outputNames: ["out"],
                source: ThreadgroupScratchSourceCheck.uncleared(
                    ModelOptActivationKernels.nvfp4Body(selection: Self.nvfp4DenseSelection)),
                header: ModelOptActivationKernels.header)
            let width = min(256, (inputs + 31) / 32 * 32)
            let expected = reference(
                [x, globalScale, overflowDivisor],
                template: [
                    ("T", DType.bfloat16), ("O", output), ("K", inputs), ("E", 1), ("TG", width),
                ],
                grid: (width, 4, 1), threadGroup: (width, 1, 1),
                outputShapes: [[4, inputs]], outputDTypes: [output])[0]
            let actual = ModelOptActivationKernels.nvfp4Dense(
                x, globalScale: globalScale, overflowDivisor: overflowDivisor,
                activationDType: output)
            expectSameBits(actual, expected)
        }

        /// Both work layouts: eight simdgroups across K (the threadgroup sums in
        /// `tgp_memory`) and four across rows (70 rows, so some simdgroups return).
        @Test(arguments: [(true, true), (true, false), (false, true), (false, false)])
        func rowExactProductKeepsItsBits(splitsK: Bool, fp8: Bool) {
            let (outputs, inputs, count) = (70, 1024, 3)
            let raw = MLXRandom.randInt(
                Int32(0) ..< 256, [outputs, inputs], key: MLXRandom.key(11)
            ).asType(.uint8)
            let mat =
                fp8
                ? which((raw & UInt8(0x7F)) .== UInt8(0x7F), raw - UInt8(1), raw)
                : normal([outputs, inputs], seed: 12).asType(.bfloat16)
            let scale = fp8 ? MLXArray([Float(0.0011)]) : nil
            let vectors = normal([count, inputs], seed: 13).asType(.bfloat16)
            let reference = MLXFast.metalKernel(
                name: "modelopt_row_exact_gemv_uncleared",
                inputNames: ["mat", "scale", "in_vec", "act_multipliers", "act_bound"],
                outputNames: ["out_vec"],
                source: ThreadgroupScratchSourceCheck.uncleared(ModelOptRowExact.source),
                header: ModelOptActivationKernels.header + ModelOptRowExact.vectorHeader)
            let (bm, bn, tm) = (splitsK ? 1 : 4, splitsK ? 8 : 1, 4)
            let groups = (outputs + bm * tm - 1) / (bm * tm)
            let unit = MLXArray([Float(1)])
            let expected = reference(
                [mat, scale ?? unit, vectors, unit, unit],
                template: [
                    ("T", DType.bfloat16), ("BM", bm), ("BN", bn), ("TM", tm), ("K", inputs),
                    ("N", outputs), ("V", count), ("FP8", fp8), ("ACT", false),
                ],
                grid: (groups * 32, bn, bm), threadGroup: (32, bn, bm),
                outputShapes: [[count, outputs]], outputDTypes: [.bfloat16])[0]
            let actual = ModelOptRowExact.product(
                mat, scale: scale, vectors: vectors, splitsK: splitsK)
            expectSameBits(actual, expected)
        }

        /// Skewed, partly empty expert groups: empty tiles return before they
        /// stage anything.
        @Test(arguments: [(false, false), (true, false), (false, true)])
        func groupedGEMMKeepsItsBits(squaredReLU: Bool, native: Bool) {
            let counts = [0, 1, 7, 33, 64, 0, 95, 2]
            let ids = MLXArray(
                counts.enumerated().flatMap {
                    Array(repeating: UInt32($0.offset), count: $0.element)
                })
            let (rows, inputs, outputs, experts) = (ids.dim(0), 128, 200, counts.count)
            let x = normal([rows, inputs], seed: 14).asType(.bfloat16)
            let low = MLXRandom.randInt(
                Int32(0) ..< 65_536, [experts, outputs, inputs / 8], key: MLXRandom.key(15))
            let high = MLXRandom.randInt(
                Int32(0) ..< 65_536, [experts, outputs, inputs / 8], key: MLXRandom.key(16))
            let weight = low.asType(.uint32) | (high.asType(.uint32) << UInt32(16))
            let scales = MLXRandom.randInt(
                Int32(40) ..< 64, [experts, outputs, inputs / 16], key: MLXRandom.key(17)
            ).asType(.uint8)
            let expertScale = MLXRandom.uniform(0.5 ..< 1.5, [experts], key: MLXRandom.key(18))

            let capacity = (rows + 31) / 32 + experts
            let tileReference = MLXFast.metalKernel(
                name: "modelopt_nvfp4_expert_tiles_uncleared",
                inputNames: ["ids", "row_count", "tile_capacity"], outputNames: ["tiles"],
                source: ThreadgroupScratchSourceCheck.uncleared(
                    ModelOptNVFP4GroupedGEMM.tileSource),
                header: ModelOptActivationKernels.header)
            let expectedTiles = tileReference(
                [ids, MLXArray(Int32(rows)), MLXArray(Int32(capacity))],
                template: [("E", experts), ("BM", 32), ("TPG", 32)],
                grid: (32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[capacity * 3]], outputDTypes: [.uint32])[0]
            expectSameBits(
                ModelOptNVFP4GroupedGEMM.tileTable(ids, expertCount: experts), expectedTiles)

            let gemmReference = MLXFast.metalKernel(
                name: "modelopt_nvfp4_grouped_gemm_uncleared",
                inputNames: ["x", "w", "scales", "tiles", "expert_scale"], outputNames: ["y"],
                source: ThreadgroupScratchSourceCheck.uncleared(
                    ModelOptNVFP4GroupedGEMM.gemmSource),
                header: ModelOptActivationKernels.header + ModelOptNVFP4GroupedGEMM.lutHeader)
            let expected = gemmReference(
                [x, weight, scales, expectedTiles, expertScale],
                template: [
                    ("T", DType.bfloat16), ("K", inputs), ("N", outputs), ("BM", 32), ("BN", 128),
                    ("BK", 32), ("RELU2", squaredReLU),
                    ("MT", native ? DType.bfloat16 : DType.float32), ("NATIVE", native),
                ],
                grid: ((outputs + 127) / 128 * 32, capacity * 4, 1), threadGroup: (32, 4, 1),
                outputShapes: [[rows, outputs]], outputDTypes: [.bfloat16])[0]
            let actual = ModelOptNVFP4GroupedGEMM.product(
                x, weight: weight, scales: scales, experts: ids, expertScale: expertScale,
                squaredReLU: squaredReLU, nativeMatrices: native)
            expectSameBits(actual, expected)
        }
    }
}
