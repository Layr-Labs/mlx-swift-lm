import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// `PagedRowsVectorSDPA`: every row's output equals its own mask-free
/// `MLXFast.scaledDotProductAttention` over its key range of a shared gather
/// (the call `decodeExactSharedTransfers` made per row), bit for bit, across
/// key counts on both sides of the vector kernel's simdgroup boundaries and
/// up to its 1,023-key bound, row counts 2...8, head layouts and dtypes.
@Suite(.serialized)
struct PagedRowsVectorSDPATests {
    static func bits(_ a: MLXArray) -> [UInt32] {
        a.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    static func check(
        counts: [Int], queryHeads: Int, kvHeads: Int, headDim: Int, dtype: DType, seed: UInt64,
        magnitude: Float = 1.5
    ) throws {
        let total = counts.reduce(0, +) + 5
        let (queries, keys, values) = withRandomState(MLXRandom.RandomState(seed: seed)) {
            (
                (MLXRandom.normal([counts.count, queryHeads, 1, headDim]) * magnitude).asType(
                    dtype),
                (MLXRandom.normal([1, kvHeads, total, headDim]) * 1.5).asType(dtype),
                MLXRandom.normal([1, kvHeads, total, headDim]).asType(dtype)
            )
        }
        eval(queries, keys, values)
        var rows: [(start: Int, count: Int)] = []
        var start = 3
        for count in counts {
            rows.append((start, count))
            start += count
        }
        let scale = 1 / Float(headDim).squareRoot()
        let batched = try #require(
            PagedRowsVectorSDPA.$enabledOverride.withValue(true) {
                PagedRowsVectorSDPA.attend(
                    queries: queries, keys: keys, values: values, rows: rows, scale: scale)
            })
        eval(batched)
        for (index, row) in rows.enumerated() {
            let columns = row.start ..< row.start + row.count
            let one = MLXFast.scaledDotProductAttention(
                queries: queries[index ..< index + 1],
                keys: keys[0..., 0..., columns, 0...], values: values[0..., 0..., columns, 0...],
                scale: scale, mask: .none)
            eval(one)
            #expect(
                bits(batched[index ..< index + 1]) == bits(one),
                "row \(index) of \(counts) Hq=\(queryHeads) Hkv=\(kvHeads) D=\(headDim) \(dtype)")
        }
    }

    @Test func rowsKeepTheirOwnCallsBits() throws {
        let cases: [[Int]] = [
            [1, 2], [31, 32, 33], [63, 64, 65, 96], [300, 61, 7, 1023],
            [100, 200, 300, 400, 500, 600, 700, 800], [1023, 1023], [5, 512, 1000, 17, 250],
            [1024, 10, 20], [1024, 1024, 5, 6],
        ]
        for (index, counts) in cases.enumerated() {
            try Self.check(
                counts: counts, queryHeads: 16, kvHeads: 2, headDim: 256, dtype: .bfloat16,
                seed: UInt64(11_000 + index))
        }
        // Scores spanning large magnitudes (softmax dominated by a few keys,
        // the normalizing divide on wide sums), where a fast-math exp or
        // divide would round differently from MLX's metallib.
        for (index, magnitude) in [Float(6), 12, 0.05].enumerated() {
            try Self.check(
                counts: [300, 512, 1000, 33], queryHeads: 16, kvHeads: 2, headDim: 256,
                dtype: .bfloat16, seed: UInt64(11_050 + index), magnitude: magnitude)
        }
        try Self.check(
            counts: [9, 40, 77], queryHeads: 2, kvHeads: 1, headDim: 64, dtype: .bfloat16,
            seed: 11_100)
        try Self.check(
            counts: [130, 3], queryHeads: 16, kvHeads: 2, headDim: 256, dtype: .float16,
            seed: 11_101)
        try Self.check(
            counts: [130, 3, 64], queryHeads: 8, kvHeads: 8, headDim: 128, dtype: .float32,
            seed: 11_102)
    }

    @Test func rowsPastTheOnePassKernelAreRefused() {
        // One short row beside a long one cannot fill a vector launch, and a
        // batch of only long rows keeps the caller's per-row calls.
        let queries = MLXArray.zeros([2, 16, 1, 256], dtype: .bfloat16)
        let keys = MLXArray.zeros([1, 2, 2_100, 256], dtype: .bfloat16)
        #expect(
            PagedRowsVectorSDPA.$enabledOverride.withValue(true) {
                PagedRowsVectorSDPA.attend(
                    queries: queries, keys: keys, values: keys,
                    rows: [(0, 1_024), (1_024, 10)], scale: 1)
            } == nil)
        #expect(
            PagedRowsVectorSDPA.$enabledOverride.withValue(false) {
                PagedRowsVectorSDPA.attend(
                    queries: queries, keys: keys, values: keys,
                    rows: [(0, 10), (10, 10)], scale: 1)
            } == nil)
    }
}
