#if canImport(Metal)
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM

extension KernelTests {
    @Suite("Gemma 4 multi-row quantized projection", .serialized)
    struct Gemma4MultiRowQMVTests {
        private func bytes(_ value: MLXArray) -> Data {
            eval(value)
            return value.asData(access: .copy).data
        }

        private func packed(
            rows: Int, width: Int, bits: Int, group: Int, dtype: DType, seed: UInt32 = 0
        ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
            let packedWidth = width * bits / 32
            let weight = (0 ..< rows * packedWidth).map {
                UInt32(truncatingIfNeeded: UInt64($0) &* 1_664_525 &+ UInt64(seed) &+ 1_013_904_223)
            }
            let groups = rows * (width / group)
            let scales = (0 ..< groups).map { Float(($0 + Int(seed)) % 19 + 1) / 128 }
            let biases = (0 ..< groups).map { Float(($0 + Int(seed)) % 17 - 8) / 128 }
            return (
                MLXArray(weight, [rows, packedWidth]),
                MLXArray(scales, [rows, width / group]).asType(dtype),
                MLXArray(biases, [rows, width / group]).asType(dtype)
            )
        }

        private func input(rows: Int, width: Int, dtype: DType) -> MLXArray {
            MLXArray(
                (0 ..< rows * width).map { sin(Float($0) * 0.37) + Float($0 % 7 - 3) / 128 },
                [rows, 1, width]
            ).asType(dtype)
        }

        private func decode<T>(rows: Int, _ body: () -> T) -> T {
            Gemma4BatchDecodeScope.withDecodeFrame(
                tokens: MLXArray.zeros([rows, 1], dtype: .int32), enabled: true, body)
        }

        @Test func switchRequiresExactOne() {
            #expect(Gemma4MultiRowQMV.switchKey == "DARKBLOOM_GEMMA4_MULTIROW_QMV")
            #expect(Gemma4MultiRowQMV.isEnabled(for: "1"))
            for value in [nil, "", "0", "true", "yes", "on", " 1", "01"] as [String?] {
                #expect(!Gemma4MultiRowQMV.isEnabled(for: value))
            }
        }

        @Test func gateOffAndGuardsKeepParent() throws {
            let p = packed(rows: 64, width: 256, bits: 4, group: 64, dtype: .bfloat16)
            let x = input(rows: 2, width: 256, dtype: .bfloat16)
            Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                #expect(
                    Gemma4MultiRowQMV.project(
                        x, weight: p.weight, scales: p.scales, biases: p.biases,
                        groupSize: 64, bits: 4) == nil)
            }
            guard Device.defaultDevice().deviceType == .gpu else { return }
            Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                // The production threshold keeps outputs below 64K on the parent.
                #expect(
                    Gemma4MultiRowQMV.project(
                        x, weight: p.weight, scales: p.scales, biases: p.biases,
                        groupSize: 64, bits: 4) == nil)
                Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                    #expect(
                        Gemma4MultiRowQMV.project(
                            x, weight: p.weight, scales: p.scales, biases: p.biases,
                            groupSize: 64, bits: 4) != nil)
                    let single = input(rows: 1, width: 256, dtype: .bfloat16)
                    #expect(
                        Gemma4MultiRowQMV.project(
                            single, weight: p.weight, scales: p.scales, biases: p.biases,
                            groupSize: 64, bits: 4) == nil)
                    let k512 = packed(rows: 64, width: 512, bits: 4, group: 64, dtype: .bfloat16)
                    let x512 = input(rows: 2, width: 512, dtype: .bfloat16)
                    #expect(
                        Gemma4MultiRowQMV.project(
                            x512, weight: k512.weight, scales: k512.scales, biases: k512.biases,
                            groupSize: 64, bits: 4) == nil)
                    let k704 = packed(rows: 64, width: 704, bits: 4, group: 64, dtype: .bfloat16)
                    let x704 = input(rows: 2, width: 704, dtype: .bfloat16)
                    #expect(
                        Gemma4MultiRowQMV.project(
                            x704, weight: k704.weight, scales: k704.scales, biases: k704.biases,
                            groupSize: 64, bits: 4) == nil)
                    let group32 = packed(rows: 64, width: 256, bits: 4, group: 32, dtype: .bfloat16)
                    #expect(
                        Gemma4MultiRowQMV.project(
                            x, weight: group32.weight, scales: group32.scales,
                            biases: group32.biases, groupSize: 32, bits: 4) != nil)
                }
            }
        }

        @Test func decodeFrameLinearAndEmbeddingMatchParentBytes() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for (bits, group) in [(4, 64), (4, 32), (8, 64), (8, 32)] {
                for dtype in [DType.bfloat16, .float16] {
                    let rows = 64
                    let width = 2816
                    let values = packed(
                        rows: rows, width: width, bits: bits, group: group, dtype: dtype,
                        seed: UInt32(bits * 100 + group))
                    let bias = MLXArray((0 ..< rows).map { Float($0 % 13 - 6) / 64 }, [rows])
                        .asType(dtype)
                    let linear = QuantizedLinear(
                        weight: values.weight, bias: bias, scales: values.scales,
                        biases: values.biases, groupSize: group, bits: bits)
                    let embedding = QuantizedEmbedding(
                        weight: values.weight, scales: values.scales, biases: values.biases,
                        groupSize: group, bits: bits)
                    for count in [2, 3, 4, 8] {
                        let x = input(rows: count, width: width, dtype: dtype)
                        let expectedLinear = Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                            decode(rows: count) { Gemma4BatchDecodeProjection.linear(linear, x) }
                        }
                        let expectedEmbedding = Gemma4MultiRowQMV.$enabledOverride.withValue(false)
                        {
                            decode(rows: count) {
                                Gemma4BatchDecodeProjection.embedding(embedding, x)
                            }
                        }
                        let actualLinear = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                            Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                                decode(rows: count) {
                                    Gemma4BatchDecodeProjection.linear(linear, x)
                                }
                            }
                        }
                        let actualEmbedding = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                            Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                                decode(rows: count) {
                                    Gemma4BatchDecodeProjection.embedding(embedding, x)
                                }
                            }
                        }
                        #expect(bytes(actualLinear) == bytes(expectedLinear))
                        #expect(bytes(actualEmbedding) == bytes(expectedEmbedding))
                        let directEmbedding = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                            Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                                Gemma4MultiRowQMV.project(
                                    x, weight: values.weight, scales: values.scales,
                                    biases: values.biases, groupSize: group, bits: bits)
                            }
                        }
                        let projected = try #require(directEmbedding)
                        #expect(bytes(projected) == bytes(expectedEmbedding))
                    }
                }
            }
        }

        @Test func prefillProjectionKeepsPerTokenBytes() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for bits in [4, 8] {
                let rows = 64
                let width = 2816
                let values = packed(
                    rows: rows, width: width, bits: bits, group: 64, dtype: .bfloat16,
                    seed: UInt32(bits * 7))
                let linear = QuantizedLinear(
                    weight: values.weight, bias: nil, scales: values.scales,
                    biases: values.biases, groupSize: 64, bits: bits)
                let tokens = MLXArray.zeros([1, 4], dtype: .int32)
                let x = MLXArray(
                    (0 ..< 4 * width).map { sin(Float($0) * 0.37) + Float($0 % 7 - 3) / 128 },
                    [1, 4, width]
                ).asType(.bfloat16)
                let expected = Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                    Gemma4PrefillProjectionScope.withPrefillFrame(tokens: tokens, enabled: true) {
                        linear(x)
                    }
                }
                let actual = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                    Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                        Gemma4PrefillProjectionScope.withPrefillFrame(tokens: tokens, enabled: true)
                        {
                            linear(x)
                        }
                    }
                }
                #expect(bytes(actual) == bytes(expected))
            }
        }

        @Test func readinessRejectsBrokenKernelsAndFallsBack() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let inputs = ["x", "w", "scales", "biases", "params"]
            let invalid = MLXFast.metalKernel(
                name: "gemma4_multirow_qmv_invalid_test", inputNames: inputs,
                outputNames: ["y"], source: "this is not metal {{{", header: "")
            let zeros = MLXFast.metalKernel(
                name: "gemma4_multirow_qmv_zeros_test", inputNames: inputs,
                outputNames: ["y"],
                source: """
                    const int index = int(thread_position_in_grid.y) * 32 +
                        int(thread_position_in_grid.x);
                    if (index < params[0] * params[1]) { y[index] = T(0); }
                    """, header: "")
            let values = packed(rows: 64, width: 256, bits: 4, group: 64, dtype: .bfloat16)
            let x = input(rows: 2, width: 256, dtype: .bfloat16)
            for kernels in [
                Gemma4MultiRowQMV.Kernels(bits4: invalid, bits8: invalid),
                Gemma4MultiRowQMV.Kernels(bits4: zeros, bits8: zeros),
            ] {
                let geometry = Gemma4MultiRowQMV.Geometry(
                    bits: 4, groupSize: 64, dtype: .bfloat16)
                Gemma4MultiRowQMV.$kernels.withValue(kernels) {
                    #expect(!kernels.ready(geometry))
                    let result = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                        Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                            Gemma4MultiRowQMV.project(
                                x, weight: values.weight, scales: values.scales,
                                biases: values.biases, groupSize: 64, bits: 4)
                        }
                    }
                    #expect(result == nil)
                }
            }
        }
    }
}
#endif
