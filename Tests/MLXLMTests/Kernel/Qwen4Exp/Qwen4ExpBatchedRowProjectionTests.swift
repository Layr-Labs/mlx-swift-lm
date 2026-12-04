import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM

extension KernelTests {

    /// `Qwen4ExpBatchedRowProjection` must give every row exactly the bits of
    /// the one-row projection (the M=1 GEMV a verify column used alone), for
    /// the Qwen4 router geometries (35B-A3B 2048→256, Flash-Next 2560→512).
    @Suite(.serialized)
    struct Qwen4ExpBatchedRowProjectionTests {
        @Test(arguments: [(2048, 256), (2560, 512)])
        func everyRowKeepsItsOneRowBits(_ shape: (inputs: Int, outputs: Int)) throws {
            let linear = Linear(shape.inputs, shape.outputs, bias: false)
            let weight = (MLXRandom.normal(
                [shape.outputs, shape.inputs], key: MLXRandom.key(5100))
                * Float(1 / Double(shape.inputs).squareRoot())).asType(.bfloat16)
            try linear.update(
                parameters: ModuleParameters.unflattened(["weight": weight]), verify: [.all])
            let x = MLXRandom.normal([1, 8, shape.inputs], key: MLXRandom.key(5101))
                .asType(.bfloat16)
            eval(linear, x)
            let rows = (0 ..< 8).map { linear(x[0..., $0 ..< $0 + 1, 0...]) }
            for width in 2 ... 8 {
                let window = x[0..., 0 ..< width, 0...]
                let batched = try #require(Qwen4ExpBatchedRowProjection.apply(linear, window))
                eval(batched)
                #expect(batched.shape == [1, width, shape.outputs])
                #expect(batched.dtype == .bfloat16)
                for row in 0 ..< width {
                    #expect(
                        arrayEqual(batched[0..., row ..< row + 1, 0...], rows[row])
                            .item(Bool.self),
                        "\(shape) width \(width) row \(row) differs from its one-row GEMV")
                }
            }
            // Independent rows laid out as a batch ([B, 1, K]) are the same rows.
            let batch = x.reshaped([8, 1, shape.inputs])
            let byBatch = try #require(Qwen4ExpBatchedRowProjection.apply(linear, batch))
            #expect(byBatch.shape == [8, 1, shape.outputs])
            for row in 0 ..< 8 {
                #expect(arrayEqual(byBatch[row ..< row + 1], rows[row]).item(Bool.self))
            }
        }

        @Test func declinesQuantizedAndBiasedProjections() {
            let biased = Linear(64, 8, bias: true)
            #expect(Qwen4ExpBatchedRowProjection.apply(biased, MLXArray.zeros([1, 2, 64])) == nil)
            let quantized = QuantizedLinear(Linear(64, 8, bias: false), groupSize: 64, bits: 4)
            #expect(
                Qwen4ExpBatchedRowProjection.apply(quantized, MLXArray.zeros([1, 2, 64])) == nil)
        }
    }
}
