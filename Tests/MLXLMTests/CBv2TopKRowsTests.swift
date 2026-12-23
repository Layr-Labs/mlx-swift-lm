// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// The one-launch top-k gives the tokens and values of MLX's full sort, and the draw built on it
/// the tokens of the draw before it.
@Suite(.serialized)
struct CBv2TopKRowsTests {
    private static func sorted(_ x: MLXArray, _ k: Int) -> (MLXArray, MLXArray) {
        let indices = argSort(-x, axis: -1)[0..., ..<k]
        return (indices, takeAlong(x, indices, axis: -1))
    }

    @Test(arguments: [248_320, 151_936, 4_099, 5_000])
    func givesTheFullSortsTokens(vocab: Int) {
        for seed in 0 ..< 6 {
            let x = CBv2TopKRows.probes(vocab: vocab, seed: UInt64(40 + 100 * seed))
            for k in [1, 2, 20, 40, 63, 64] {
                let got = CBv2TopKRows.launch(x, k: k)
                let (indices, values) = Self.sorted(x, k)
                eval(got.indices, got.values, indices, values)
                for row in 0 ..< x.dim(0) {
                    #expect(
                        got.indices[row].asArray(UInt32.self) == indices[row].asArray(UInt32.self),
                        "row \(row), k \(k), seed \(seed)")
                    #expect(
                        got.values[row].view(dtype: .uint32).asArray(UInt32.self)
                            == values[row].view(dtype: .uint32).asArray(UInt32.self),
                        "row \(row), k \(k), seed \(seed)")
                }
            }
        }
        Memory.clearCache()
    }

    /// Four thousand rows at a model's scale, bf16 values with their many ties.
    @Test func manyModelLikeRows() {
        for seed in 0 ..< 250 {
            let scale = [Float(1), 2.2, 4, 0.3][seed % 4]
            let x =
                (MLXRandom.normal([16, 248_320], key: MLXRandom.key(UInt64(900 + seed))) * scale)
                .asType(.bfloat16).asType(.float32) / [Float(1), 0.7, 1.3][seed % 3]
            let got = CBv2TopKRows.launch(x, k: 20)
            let (indices, values) = Self.sorted(x, 20)
            #expect(
                (all(got.indices .== indices) .&& all(got.values .== values)).item(Bool.self),
                "seed \(seed)")
        }
        Memory.clearCache()
    }

    /// The verify window's draw with temperature, top-k and top-p, with and without the launch.
    @Test func drawsTheSameTokens() throws {
        let vocab = 248_320
        try #require(CBv2TopKRows.verified(vocab: vocab))
        for seed in 0 ..< 40 {
            let (b, w) = [(1, 2), (2, 2), (3, 2), (3, 3)][seed % 4]
            let logits =
                (MLXRandom.normal([b, w, vocab], key: MLXRandom.key(UInt64(70 + seed))) * 2.2)
                .asType(.bfloat16)
            let params = (0 ..< b).map { row in
                var p = CBv2SamplingParams(
                    temperature: seed % 5 == 4 && row == 0 ? 0 : [1, 0.7][seed % 2])
                p.topK = [20, 50][seed % 2]
                p.topP = 0.95
                p.seed = UInt64(1 + row + seed)
                return p
            }
            let ids = (0 ..< b).map { CBv2RequestID(UInt64($0 + 1)) }
            func tokens(_ on: Bool) -> [Int32] {
                let sampler = CBv2DefaultSampler(fallbackSeed: 3)
                sampler.enableParallelArgMax()
                sampler.enableTopKFirstDraw(vocabulary: vocab)
                return CBv2TopKRows.$override.withValue(on) {
                    LogitsPipelineV2.$topKFirstForTesting.withValue(true) {
                        sampler.mtpVerifySample(
                            logits: logits, params: params, requestIDs: ids,
                            stepBases: Array(repeating: 9 + seed, count: b))!.asArray(Int32.self)
                    }
                }
            }
            #expect(tokens(true) == tokens(false), "seed \(seed)")
        }
        Memory.clearCache()
    }
}
