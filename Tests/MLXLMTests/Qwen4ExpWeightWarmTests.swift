// Copyright © 2026 Eigen Labs.

import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR_ONLY`: which windows read weights ahead.
@Suite("Qwen4 weight reads ahead at four rows only", .serialized)
struct Qwen4ExpWeightWarmTests {
    typealias Warm = Qwen4ExpWeightWarm

    @Test func onlyFourRowsKeepTheirReads() {
        for rows in 1 ... 3 {
            Warm.$fourRowsOnlyOverride.withValue(false) {
                #expect(Warm.selected(rows: rows) == Warm.windows)
            }
            Warm.$fourRowsOnlyOverride.withValue(true) {
                #expect(Warm.selected(rows: rows).isEmpty)
            }
        }
        for on in [false, true] {
            Warm.$fourRowsOnlyOverride.withValue(on) {
                #expect(Warm.selected(rows: 4) == Warm.fourRowWindows)
            }
        }
    }

    /// A window left out gets its own input back, one that reads a new array of the same bits.
    @Test func leftOutWindowsLaunchNothing() throws {
        try #require(
            Warm.windows.contains(.recurrentOut) && Warm.fourRowWindows.contains(.recurrentOut))
        let bank = MLXArray.ones([2048, 1024], dtype: .uint32)
        eval(bank)
        for rows in 1 ... 4 {
            let x = MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(rows))).asType(
                .bfloat16)
            let anchor = x + 1
            eval(x, anchor)
            for on in [false, true] {
                let out = Warm.$fourRowsOnlyOverride.withValue(on) {
                    Warm.before(x, .recurrentOut, weights: [bank], anchor: anchor)
                }
                #expect((out === x) == (on && rows < 4), "\(rows) rows, switch \(on)")
                #expect(
                    arrayEqual(out.view(dtype: .uint16), x.view(dtype: .uint16)).item(Bool.self))
            }
        }
    }

    /// Only served windows of one to three rows count, and only with the switch on.
    @Test func leftOutWindowsAreCounted() {
        func counts() -> [UInt64] {
            (1 ... 4).map { CBv2WayCounts.bySize(.weightReadsLeftOut)[$0] ?? 0 }
        }
        for on in [false, true] {
            let before = counts()
            Warm.$fourRowsOnlyOverride.withValue(on) {
                (1 ... 4).forEach { Warm.countLeftOut(rows: $0) }
            }
            let grown = zip(counts(), before).map { $0 >= $1 + 1 }
            #expect(grown == (on ? [true, true, true, false] : [false, false, false, false]))
        }
    }
}
