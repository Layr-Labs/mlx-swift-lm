// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// `Qwen4ExpSelectTiles`: the scores and blocks of today's selection kernels, bit for
    /// bit, for one request and several, with many equal scores, and today's two-stage
    /// choice beyond 8,192 blocks.
    @Suite(.serialized)
    struct Qwen4ExpSelectTilesTests {
        private static func rows(_ blocks: [Int], _ queryTokens: Int, coarse: Bool, seed: UInt64)
            -> (queries: [MLXArray], pooled: [MLXArray], offsets: [Int])
        {
            func random(_ shape: [Int], _ key: UInt64) -> MLXArray {
                let normal = MLXRandom.normal(shape, key: MLXRandom.key(seed + key))
                return (coarse ? round(normal) : normal).asType(.bfloat16)
            }
            return (
                blocks.indices.map { random([1, queryTokens, 4, 128], UInt64($0) * 2) },
                blocks.indices.map { random([1, blocks[$0], 128], UInt64($0) * 2 + 1) },
                blocks.indices.map { blocks[$0] * 4 - queryTokens + $0 % 4 }
            )
        }

        @Test func theSelectionKeepsItsScoresAndBlocks() throws {
            Qwen4ExpSelectTiles.resetForTesting()
            #expect(Qwen4ExpSelectTiles.check())
            for (index, blocks) in [
                [512], [513, 8_192], [600, 9_300, 1_025], [2_048, 777, 4_099, 519],
            ].enumerated() {
                for queryTokens in 1 ... 4 {
                    for coarse in [false, true] {
                        let seed = UInt64(41_000 + index * 100 + queryTokens * 10)
                        let input = Self.rows(blocks, queryTokens, coarse: coarse, seed: seed)
                        func select(_ tiles: Bool) -> (scores: [UInt32], blocks: [Int32]) {
                            Qwen4ExpSelectTiles.$override.withValue(tiles) {
                                let result = Qwen4ExpWideSelect.select(
                                    indexQueries: input.queries, pooled: input.pooled,
                                    maskQOffsets: input.offsets, streamEnabled: false)
                                // Past a shorter row's blocks nothing is written.
                                let scores = blocks.indices.flatMap { row in
                                    let from = row * queryTokens
                                    return result.scores[
                                        0, from ..< from + queryTokens, 0 ..< blocks[row]
                                    ].contiguous().asArray(Float.self).map(\.bitPattern)
                                }
                                return (scores, result.selected.asArray(Int32.self))
                            }
                        }
                        let today = select(false)
                        let before = Qwen4ExpSelectTiles.calls
                        let tiles = select(true)
                        let after = Qwen4ExpSelectTiles.calls
                        #expect(tiles.scores == today.scores, "\(blocks), \(queryTokens) rows")
                        #expect(tiles.blocks == today.blocks, "\(blocks), \(queryTokens) rows")
                        #expect(after.scores == before.scores + 1)
                        let counted = blocks.allSatisfy { $0 <= 8_192 }
                        #expect(after.choices == before.choices + (counted ? 1 : 0))
                    }
                }
            }
        }

        /// The app gives three requests the key-major scores (`QSA_B3_K_FIRST=1`): the
        /// tiles come first there too.
        @Test func threeRequestsWithTheKeyMajorBankTakeTheTiles() throws {
            Qwen4ExpSelectTiles.resetForTesting()
            #expect(Qwen4ExpSelectTiles.check())
            for queryTokens in [1, 2] {
                let input = Self.rows(
                    [2_048, 777, 4_099], queryTokens, coarse: false, seed: 44_000)
                let operands = Qwen4ExpBatchedSparseSelect.operands(
                    indexQueries: input.queries, pooled: input.pooled, maskQOffsets: input.offsets)
                #expect(Qwen4ExpWideSelect.keyMajorEligible(operands))
                func chosen(_ tiles: Bool, bank: Int?) -> [Int32] {
                    Qwen4ExpSelectTiles.$override.withValue(tiles) {
                        Qwen4ExpWideSelect.select(
                            operands, keyMajorBank: bank, streamEnabled: tiles ? nil : false
                        ).selected.asArray(Int32.self)
                    }
                }
                let today = chosen(false, bank: nil)
                let before = Qwen4ExpSelectTiles.calls
                #expect(chosen(true, bank: 0) == today, "\(queryTokens) rows")
                #expect(Qwen4ExpSelectTiles.calls.scores == before.scores + 1)
                #expect(Qwen4ExpSelectTiles.calls.choices == before.choices + 1)
            }
        }

        @Test func oneRequestTakesTheTilesThroughItsSelector() throws {
            Qwen4ExpSelectTiles.resetForTesting()
            #expect(Qwen4ExpSelectTiles.check())
            for (blocks, queryTokens) in [(515, 1), (3_001, 3), (8_192, 4)] {
                let input = Self.rows([blocks], queryTokens, coarse: true, seed: 47_000)
                func select(_ tiles: Bool) throws -> ([UInt32], [Int32]) {
                    try Qwen4ExpSelectTiles.$override.withValue(tiles) {
                        let scores = try #require(
                            Qwen4ExpDecodeSelector.scores(
                                queries: input.queries[0], pooledKeys: input.pooled[0],
                                maskQOffset: input.offsets[0], v2: true, streamEnabled: false))
                        let chosen = try #require(
                            Qwen4ExpDecodeSelector.ascendingTopK(scores, v2: true))
                        return (
                            scores.asArray(Float.self).map(\.bitPattern),
                            chosen.asArray(Int32.self)
                        )
                    }
                }
                let today = try select(false)
                let before = Qwen4ExpSelectTiles.calls
                let tiles = try select(true)
                #expect(tiles == today, "\(blocks) blocks, \(queryTokens) rows")
                #expect(Qwen4ExpSelectTiles.calls.scores == before.scores + 1)
                #expect(Qwen4ExpSelectTiles.calls.choices == before.choices + 1)
            }
        }
    }
}
