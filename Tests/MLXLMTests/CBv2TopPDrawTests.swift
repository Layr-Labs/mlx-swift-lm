// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// The top-p draw without the sort gives every token that the full sort and the
/// masked draw give, on its own and through the sampler.
@Suite("CBv2 top-p draw", .serialized)
struct CBv2TopPDrawTests {
    static let vocab = CBv2TopPDraw.vocabulary

    private func keys(_ seeds: [UInt64]) -> MLXArray {
        MLXArray(
            seeds.flatMap { seed -> [UInt32] in
                let (a, b) = CBv2TopKFirstDraw.keyWords(seed)
                return [a, b]
            }
        ).reshaped([seeds.count, 2])
    }

    /// Every kind of row, on the normal route and with the replay forced.
    @Test(arguments: [false, true])
    func drawsTodaysTokens(replay: Bool) {
        var replayed = 0
        var drawn = 0
        for round in 0 ..< (replay ? 6 : 30) {
            let x = CBv2TopPDraw.probes(seed: UInt64(20_000 + 100 * round))
            let rows = x.dim(0)
            let p = [Float(0.95), 0.9, 0.95, 0.5, 0.99, 0, 2, 0.999][round % 8]
            let topP = MLXArray([Float](repeating: p, count: rows)).reshaped([rows, 1])
            let greedyRows = (0 ..< rows).map { ($0 + round) % 7 == 0 }
            let greedy = MLXArray(greedyRows)
            let seeds = (0 ..< rows).map { UInt64(round * 131 + $0) &* 0x9E37_79B9_7F4A_7C15 }
            let want = CBv2TopPDraw.today(x, topP: topP, greedy: greedy, seeds: seeds)
            let got = CBv2TopPDraw.$replayForTesting.withValue(replay) {
                CBv2TopPDraw.draw(x: x, topP: topP, greedy: greedy, keys: keys(seeds))
            }
            eval(want, got.tokens, got.route)
            #expect(
                got.tokens.asArray(Int32.self) == want.asArray(Int32.self), "round \(round), p \(p)")
            let route = got.route.asArray(Int32.self)
            for r in 0 ..< rows where !greedyRows[r] {
                drawn += 1
                replayed += route[r] < 0 ? 1 : 0
            }
            if replay {
                // All but the greedy rows and the three without a finite sum.
                #expect(route.filter { $0 < 0 }.count >= rows - 3 - greedyRows.filter { $0 }.count)
            }
        }
        print("cbv2 top-p draw: \(replayed) of \(drawn) rows replayed, forced \(replay)")
        Memory.clearCache()
    }

    /// Whole runs of steps through the sampler, with the settings Gemma gets
    /// live: the same tokens with the switch on and off, and with it on every
    /// step came through the draw.
    @Test func samplerKeepsItsTokens() throws {
        try #require(CBv2TopPDraw.verified())
        let steps = 12
        for (n, temperatures) in [[Float(0.75)], [0.75, 1], [0.3, 0, 0.75], [1, 0.75, 0.1, 0]]
            .enumerated()
        {
            let b = temperatures.count
            let params = temperatures.enumerated().map { row, t in
                var p = CBv2SamplingParams(temperature: t)
                p.topP = [0.95, 0.9, 1, 0.95][row]
                p.seed = UInt64(5 + row + 10 * n)
                if row == 1 {
                    p.presencePenalty = 0.5
                    p.frequencyPenalty = 0.25
                }
                return p
            }
            let ids = (0 ..< b).map { CBv2RequestID(UInt64($0 + 1)) }
            func tokens(_ on: Bool) -> [[Int32]] {
                let sampler = CBv2DefaultSampler(fallbackSeed: 3)
                sampler.enableParallelArgMax()
                if on { sampler.enableTopPDraw() }
                return (0 ..< steps).map { step in
                    let logits =
                        (MLXRandom.normal(
                            [b, Self.vocab], key: MLXRandom.key(UInt64(900 + 50 * n + step)))
                            * Float([2, 4, 6][step % 3])).asType(.bfloat16)
                    return sampler.sample(
                        logits: logits, params: params, requestIDs: ids, stepIndex: step,
                        pendingSampledTokens: nil,
                        rowContext: {
                            zip(ids, params).map {
                                CBv2SamplerRow(id: $0, params: $1, promptTokens: [1], outputTokens: [])
                            }
                        }
                    ).asArray(Int32.self)
                }
            }
            let before = CBv2WayCounts.bySize(.topPDraw)[b] ?? 0
            let on = tokens(true)
            #expect((CBv2WayCounts.bySize(.topPDraw)[b] ?? 0) - before == UInt64(steps))
            #expect(on == tokens(false), "rows \(b)")
            #expect((CBv2WayCounts.bySize(.topPDraw)[b] ?? 0) - before == UInt64(steps))
        }
        Memory.clearCache()
    }

    /// The counter names every replayed row of the finished steps.
    @Test func replaysAreCounted() throws {
        try #require(CBv2TopPDraw.verified())
        var p = CBv2SamplingParams(temperature: 0.75)
        p.topP = 0.95
        let params = [p, p]
        let ids = [CBv2RequestID(1), CBv2RequestID(2)]
        let sampler = CBv2DefaultSampler(fallbackSeed: 3)
        sampler.enableTopPDraw()
        func step(_ index: Int) {
            eval(
                sampler.sample(
                    logits: MLXRandom.normal(
                        [2, Self.vocab], key: MLXRandom.key(UInt64(60 + index))) * 4,
                    params: params, requestIDs: ids, stepIndex: index, pendingSampledTokens: nil,
                    rowContext: {
                        zip(ids, params).map {
                            CBv2SamplerRow(id: $0, params: $1, promptTokens: [1], outputTokens: [])
                        }
                    }))
        }
        let before = CBv2WayCounts.bySize(.topPReplay)[2] ?? 0
        CBv2TopPDraw.$replayForTesting.withValue(true) { for i in 0 ..< 5 { step(i) } }
        step(5)
        #expect((CBv2WayCounts.bySize(.topPReplay)[2] ?? 0) - before == 5)
        Memory.clearCache()
    }

    /// Top-k, min-p and other widths keep today's way.
    @Test func otherRowsKeepTheSort() throws {
        try #require(CBv2TopPDraw.verified())
        for (vocab, change) in [
            (Self.vocab, { (p: inout CBv2SamplingParams) in p.topK = 40 }),
            (Self.vocab, { (p: inout CBv2SamplingParams) in p.minP = 0.05 }),
            (50_000, { (_: inout CBv2SamplingParams) in }),
        ] as [(Int, (inout CBv2SamplingParams) -> Void)] {
            var p = CBv2SamplingParams(temperature: 0.75)
            p.topP = 0.95
            change(&p)
            let params = p
            let sampler = CBv2DefaultSampler(fallbackSeed: 3)
            sampler.enableTopPDraw()
            let before = CBv2WayCounts.bySize(.topPDraw)
            let id = CBv2RequestID(1)
            eval(
                sampler.sample(
                    logits: MLXRandom.normal([1, vocab], key: MLXRandom.key(4)), params: [params],
                    requestIDs: [id], stepIndex: 0, pendingSampledTokens: nil,
                    rowContext: {
                        [CBv2SamplerRow(id: id, params: params, promptTokens: [1], outputTokens: [])]
                    }))
            #expect(CBv2WayCounts.bySize(.topPDraw) == before)
        }
    }
}
