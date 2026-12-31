// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// `DARKBLOOM_QWEN4_PACKED_HEAD_GROUPS=force`: the served head size with made-up
    /// weights, so about 1 GB of memory and an M5 Ultra.
    @Suite(
        .serialized,
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PACKED_HEAD_GROUPS"]
                == "force"))
    struct Qwen4ExpPackedHeadGroupTests {
        private func head() throws -> QuantizedLinear {
            let n = Qwen4ExpReservedTokenMask.vocabularySize
            let high = MLXRandom.randInt(0 ..< Int32(65536), [n, 384], key: MLXRandom.key(71))
            let low = MLXRandom.randInt(0 ..< Int32(65536), [n, 384], key: MLXRandom.key(72))
            let weight = high.asType(.uint32) * MLXArray(UInt32(65536)) + low.asType(.uint32)
            let scales = (MLXRandom.normal([n, 32], key: MLXRandom.key(73)) * Float(0.004))
                .asType(.bfloat16)
            let biases = (scales.asType(.float32) * Float(-31.5)).asType(.bfloat16)
            try checkedEval([weight, scales, biases])
            return QuantizedLinear(
                weight: weight, bias: nil, scales: scales, biases: biases, groupSize: 64, bits: 6)
        }

        /// Every row of a window of several requests, or of one past four rows, has
        /// the bits of that row scored alone, non-finite inputs included.
        @Test func groupRowsHaveTheBitsOfARowAlone() throws {
            let head = try head()
            let packed = Qwen4ExpPackedHead()
            packed.prepare(head)
            #expect(packed.servedGroups == Qwen4ExpPackedHead.groupWidths)
            let biases = try #require(head.biases)
            for (index, shape) in [
                [2, 2], [3, 2], [2, 3], [1, 6], [4, 2], [1, 8],
            ].enumerated() {
                let rows = shape[0] * shape[1]
                let before = CBv2WayCounts.bySize(.packedHead)[rows] ?? 0
                for scale in [Float(0.02), 1, 90] {
                    var x =
                        MLXRandom.normal(
                            shape + [2048], key: MLXRandom.key(UInt64(800 + index))) * scale
                    if scale == 90 {
                        x[shape[0] - 1, 0, 5] = MLXArray(Float.nan)
                        x[0, shape[1] - 1, 2047] = MLXArray(Float.infinity)
                    }
                    let input = x.asType(.bfloat16)
                    let got = try #require(packed.apply(head, x: input, biases: biases))
                    #expect(got.shape == shape + [248_320] && got.dtype == .bfloat16)
                    let flat = input.reshaped([1, rows, 2048])
                    let alone = try (0 ..< rows).map { row in
                        try #require(
                            Qwen4ExpAffineQMV.tryMatmul(
                                x: flat[0..., row ..< row + 1, 0...], weight: head.weight,
                                scales: head.scales, biases: biases, bits: 6, groupSize: 64))
                    }
                    let wanted = concatenated(alone, axis: 1).reshaped(got.shape)
                    // One NaN is as good as another: compare the numbers, then where they are not.
                    let equal =
                        (got.view(dtype: .uint16) .== wanted.view(dtype: .uint16))
                        .|| (isNaN(got) .&& isNaN(wanted))
                    #expect(all(equal).item(Bool.self), "\(shape) \(scale)")
                }
                #expect(CBv2WayCounts.bySize(.packedHead)[rows] == before + 3)
            }
            // A width without a tile keeps the head's present route.
            for shape in [[1, 5, 2048], [3, 3, 2048], [4, 3, 2048]] {
                let x = MLXArray.zeros(shape, dtype: .bfloat16)
                #expect(packed.apply(head, x: x, biases: biases) == nil, "\(shape)")
            }
        }
    }
}
