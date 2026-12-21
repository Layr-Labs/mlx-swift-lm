import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {
    /// GPU parity and fallback spec for the W26-05 shared-weight K-split
    /// multirow QMV kernel (`DARKBLOOM_QWEN4_QMV_SHARED_KSPLIT`, default OFF).
    /// Every kind (rows 2 ... 6, bfloat16 / float16, group 64 / 128) must match
    /// the row's one-row route bit for bit and record a true self-check verdict;
    /// the forced-failure and off paths must keep the parent route bit for bit.
    @Suite(.serialized)
    struct Qwen4ExpSharedKsplitQMVParityTests {
        typealias Support = Qwen4ExpKernelSupport

        static let key = Qwen4ExpAffineQMV.sharedKsplitKey
        static let rowsRange = 2 ... Qwen4ExpAffineQMV.sharedKsplitMaxRows

        static func kind(rows: Int, groupSize: Int, scales: MLXArray) -> String {
            "r\(rows) k4096 n2048 b8 g\(groupSize) \(scales.dtype)"
        }

        static func parentRow(
            _ row: MLXArray, _ packed: (weight: MLXArray, scales: MLXArray, biases: MLXArray),
            groupSize: Int
        ) throws -> MLXArray {
            try #require(
                Qwen4ExpAffineQMV.tryMatmul(
                    x: row, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    bits: 8, groupSize: groupSize, environment: [Self.key: "0"],
                    tile: false, sharedKsplit: false))
        }

        static func sharedRows(
            _ x: MLXArray, _ packed: (weight: MLXArray, scales: MLXArray, biases: MLXArray),
            groupSize: Int
        ) -> MLXArray? {
            Qwen4ExpAffineQMV.tryMatmul(
                x: x, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                bits: 8, groupSize: groupSize, environment: [Self.key: "0"],
                tile: true, sharedKsplit: true)
        }

        @Test(arguments: [64, 128])
        func sharedKsplitIsBitExactToTheOneRowRoute(groupSize: Int) throws {
            for dtype in [DType.bfloat16, DType.float16] {
                let packed = Support.packed(
                    [2048, 4096], bits: 8, groupSize: groupSize, dtype: dtype,
                    seed: UInt64(20_050 + groupSize))
                for rows in Self.rowsRange {
                    Qwen4ExpAffineQMV.resetSharedKsplitForTesting()
                    let x = Support.input(
                        [rows, 4096], dtype: dtype, seed: UInt64(20_100 + rows + groupSize))
                    var ones: [MLXArray] = []
                    ones.reserveCapacity(rows)
                    for row in 0 ..< rows {
                        ones.append(
                            try Self.parentRow(
                                x[row ..< row + 1], packed, groupSize: groupSize))
                    }
                    let got = try #require(
                        Self.sharedRows(x, packed, groupSize: groupSize),
                        "rows=\(rows) gs=\(groupSize) dtype=\(dtype)")
                    eval(got)
                    let kind = Self.kind(rows: rows, groupSize: groupSize, scales: packed.scales)
                    #expect(
                        Qwen4ExpAffineQMV.sharedKsplitVerdict(kind) == true,
                        "\(kind): the shared kernel must pass its self-check and run")
                    #expect(got.shape == [rows, 2048])
                    #expect(got.dtype == dtype)
                    for row in 0 ..< rows {
                        #expect(
                            Support.isEqual(got[row ..< row + 1], ones[row]),
                            "rows=\(rows) gs=\(groupSize) dtype=\(dtype) row=\(row)")
                    }
                    Memory.clearCache()
                }
            }
        }

        @Test func sharedKsplitPreservesLeadingShapes() throws {
            let groupSize = 64
            let packed = Support.packed([2048, 4096], bits: 8, groupSize: groupSize, seed: 20_300)
            for (rows, leading) in [(2, [1, 2]), (2, [2, 1]), (6, [1, 6]), (6, [2, 3])] {
                Qwen4ExpAffineQMV.resetSharedKsplitForTesting()
                let flat = Support.input([rows, 4096], seed: UInt64(20_310 + rows))
                var ones: [MLXArray] = []
                for row in 0 ..< rows {
                    ones.append(
                        try Self.parentRow(flat[row ..< row + 1], packed, groupSize: groupSize))
                }
                let x = flat.reshaped(leading + [4096])
                let got = try #require(
                    Self.sharedRows(x, packed, groupSize: groupSize),
                    "rows=\(rows) leading=\(leading)")
                eval(got)
                #expect(got.shape == leading + [2048])
                let flatGot = got.reshaped(rows, 2048)
                for row in 0 ..< rows {
                    #expect(
                        Support.isEqual(flatGot[row ..< row + 1], ones[row]),
                        "rows=\(rows) leading=\(leading) row=\(row)")
                }
                Memory.clearCache()
            }
        }

        @Test func forcedSelfCheckFailureAndOffPathKeepTheParentRoute() throws {
            let groupSize = 64
            let rows = 6
            let packed = Support.packed([2048, 4096], bits: 8, groupSize: groupSize, seed: 20_400)
            let x = Support.input([rows, 4096], seed: 20_401)
            let kind = Self.kind(rows: rows, groupSize: groupSize, scales: packed.scales)
            let parent = try #require(
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    bits: 8, groupSize: groupSize, environment: [Self.key: "0"],
                    tile: true, sharedKsplit: false))
            eval(parent)

            Qwen4ExpAffineQMV.resetSharedKsplitForTesting()
            let on = try #require(Self.sharedRows(x, packed, groupSize: groupSize))
            eval(on)
            #expect(Qwen4ExpAffineQMV.sharedKsplitVerdict(kind) == true)

            Qwen4ExpAffineQMV.resetSharedKsplitForTesting()
            let fallback = try Qwen4ExpAffineQMV.$sharedKsplitFailSelfCheck.withValue(true) {
                try #require(Self.sharedRows(x, packed, groupSize: groupSize))
            }
            eval(fallback)
            #expect(Qwen4ExpAffineQMV.sharedKsplitVerdict(kind) == false)
            #expect(Support.isEqual(fallback, parent))

            Qwen4ExpAffineQMV.resetSharedKsplitForTesting()
            let off = try #require(
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    bits: 8, groupSize: groupSize, environment: [Self.key: "0"],
                    tile: true, sharedKsplit: false))
            eval(off)
            #expect(Qwen4ExpAffineQMV.sharedKsplitVerdict(kind) == nil)
            #expect(Support.isEqual(off, parent))
        }

        @Test func outOfRangeRowsSkipTheSharedKernel() throws {
            let groupSize = 64
            let packed = Support.packed([2048, 4096], bits: 8, groupSize: groupSize, seed: 20_500)
            Qwen4ExpAffineQMV.resetSharedKsplitForTesting()
            for rows in [1, 7] {
                let x = Support.input([rows, 4096], seed: UInt64(20_510 + rows))
                let out = try #require(
                    Qwen4ExpAffineQMV.tryMatmul(
                        x: x, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                        bits: 8, groupSize: groupSize, environment: [Self.key: "0"],
                        tile: true, sharedKsplit: true))
                eval(out)
                #expect(out.shape == [rows, 2048])
                #expect(
                    Qwen4ExpAffineQMV.sharedKsplitVerdict(
                        Self.kind(rows: rows, groupSize: groupSize, scales: packed.scales)) == nil,
                    "rows=\(rows) must not record a shared kernel verdict")
            }
        }
    }
}
