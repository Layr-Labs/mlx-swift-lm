// Copyright © 2026 Eigen Labs Inc.

import MLX
import Testing

@testable import MLXLMCommon

/// Rows appended to two copies in turn read as those of one copy, through rollbacks and growth.
@Suite(.serialized)
struct CBv2FullSequenceKVInTurnTests {
    @Test(arguments: [nil, 32])
    func keepsTheRows(growthStep: Int?) {
        let rows = [false, true].map { inTurn in
            let row = CBv2FullSequenceKV(
                promptLength: 0, maxLength: 2_048, kvHeads: 2, headDim: 16, growthStep: growthStep)
            row.appendsInTurn = inTurn
            return row
        }
        func taken() -> UInt64 { CBv2WayCounts.bySize(.historyInTurn).values.reduce(0, +) }
        let start = taken()
        var generator = SystemRandomNumberGenerator()
        var longest = 0
        for step in 0 ..< 600 {
            let back = min(
                rows[0].absoluteOffset,
                step % 3 == 0 ? Int.random(in: 0 ... 5, using: &generator) : 0)
            let n = step % 50 == 7 ? 70 : Int.random(in: 1 ... 4, using: &generator)
            let shape = [1, 2, n, 16]
            let keys = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(2 * step))).asType(
                .bfloat16)
            let values = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(2 * step + 1)))
                .asType(.bfloat16)
            let views = rows.map { row in
                row.rollback(back)
                return row.update(keys: keys, values: values)
            }
            if step % 4 == 0 {
                asyncEval(views.flatMap { [$0.0, $0.1] })
            } else {
                #expect(views[0].0.shape == views[1].0.shape)
                #expect(all(views[0].0 .== views[1].0).item(Bool.self), "keys, step \(step)")
                #expect(all(views[0].1 .== views[1].1).item(Bool.self), "values, step \(step)")
            }
            longest = max(longest, rows[1].absoluteOffset)
        }
        #expect(longest > 1_000)
        #expect(taken() - start > 400)
    }
}
