// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// What two requests in one step take over from the one-request path.
    @Suite(.serialized)
    struct Qwen4ExpTwoRequestTests {
        /// Finer key blocks only split the work: every score keeps its bits.
        @Test(arguments: [8, 16])
        func finerKeyBlocksKeepEveryScore(blocks: Int) {
            for rows in 2 ... 4 {
                for tokens in 1 ... 4 {
                    // Tails of every length within a block of 32.
                    let counts = (0 ..< rows).map { 513 + 37 * tokens + 211 * $0 }
                    let queries = (0 ..< rows).map {
                        MLXRandom.normal([1, tokens, 4, 128], key: MLXRandom.key(UInt64(100 + $0)))
                            .asType(.bfloat16)
                    }
                    let keys = counts.enumerated().map {
                        MLXRandom.normal([1, $1, 128], key: MLXRandom.key(UInt64(200 + $0)))
                            .asType(.bfloat16)
                    }
                    let operands = Qwen4ExpBatchedSparseSelect.operands(
                        indexQueries: queries, pooled: keys, maskQOffsets: counts.map { 4 * $0 - 5 }
                    )
                    let one = Qwen4ExpWideSelect.scores(
                        operands, subtilesPerSimdgroup: 2, blocks: 32)
                    for spread in [1, 2] {
                        let fine = Qwen4ExpWideSelect.scores(
                            operands, subtilesPerSimdgroup: spread, blocks: blocks)
                        var at = 0
                        for count in counts {
                            let part = (0 ..< tokens).map { at + $0 }
                            for row in part {
                                let a = one[0, row, ..<count].view(dtype: .uint32)
                                let b = fine[0, row, ..<count].view(dtype: .uint32)
                                #expect((a .== b).all().item(Bool.self))
                            }
                            at += tokens
                        }
                    }
                }
            }
        }

        /// A request's drafts seed the rows that predict them; its last row has no seed.
        @Test func seedsBelongToTheRowsBefore() {
            let two = MLXArray([10, 11, 20, 21] as [Int32], [2, 2])
            #expect(Qwen4ExpTextModel.cohortSeeds(two).asArray(Int32.self) == [11, -1, 21, -1])
            let one = MLXArray([10, 20, 30] as [Int32], [3, 1])
            #expect(Qwen4ExpTextModel.cohortSeeds(one).asArray(Int32.self) == [-1, -1, -1])
        }

        @Test func onlySmallWindowsOfSeveralRequestsAreOneWindow() {
            let on = Qwen4ExpMultirow.oneWindowEnabled
            #expect(Qwen4ExpMultirow.asOneWindow(rows: 2, width: 2) == on)
            for (rows, width) in [(1, 4), (2, 1), (4, 1), (2, 3), (3, 2)] {
                #expect(!Qwen4ExpMultirow.asOneWindow(rows: rows, width: width))
            }
        }

        #if DEBUG
        /// The rows of several requests, searched as one request's, give the full head's tokens.
        @Test(.enabled(if: Qwen4ExpHCPrefillNax.available))
        func screenedHeadPicksEveryRequestsTokens() throws {
            typealias Head = Qwen4ExpHeadRoundingTests
            let head = Head.madeUpHead()
            let limit = Head.limit
            let labels = [2, 3, 4].flatMap { rows in
                ["", " f16", " fp16", " fp16+f16"].map { "plane head v3\($0) rows=\(rows)" }
            }
            let table = Qwen4ExpKernelTable(
                choices: Dictionary(uniqueKeysWithValues: labels.map { ($0, true) }), complete: true
            )
            let plane = Qwen4ExpPlaneHead()
            Qwen4ExpKernelTable.$override.withValue(table) {
                plane.prepare(head, limit: limit) {
                    Qwen4ExpMultirowHead.logits(head, $0, multiToken: true, tile: true)
                }
            }
            // Inputs along a row of the head, as a trained model's are: one clear winner each.
            for (requests, width) in [(2, 2), (3, 2), (2, 3), (4, 2), (2, 4), (5, 1)] {
                let count = requests * width
                for seed in 0 ..< 4 {
                    let some = MLXArray(
                        (0 ..< count).map { Int32((1009 + 7 * 1033 * ($0 + seed * count)) % limit) }
                    )
                    let rows = dequantized(
                        head.weight[some], scales: head.scales[some],
                        biases: head.biases?[some], groupSize: 64, bits: 6)
                    let noise = MLXRandom.normal([count, 2048], key: MLXRandom.key(UInt64(seed)))
                    let x = (rows.asType(.float32) * 100 + noise)
                        .reshaped([requests, width, 2048]).asType(.bfloat16)
                    let logits = Qwen4ExpMultirowHead.logits(head, x, multiToken: true, tile: true)
                    let right = argMax(logits[.ellipsis, ..<limit], axis: -1).asType(.int32)
                    let wrong = MLXArray.full([requests, width], values: MLXArray(Int32(7)))
                    for drafts in [right, wrong] {
                        let tokens = concatenated(
                            [
                                MLXArray.zeros([requests, 1], dtype: .int32),
                                drafts[0..., ..<(width - 1)],
                            ], axis: 1)
                        let picked = try #require(
                            plane.pickCohort(
                                head, x: x.reshaped([1, -1, 2048]), limit: limit,
                                seedTokens: Qwen4ExpTextModel.cohortSeeds(tokens)))
                        #expect(
                            picked.tokens.asArray(Int32.self)
                                == right.reshaped([-1]).asArray(Int32.self))
                        #expect(!picked.nonFinite.asType(.bool).any().item(Bool.self))
                    }
                }
            }
        }
        #endif
    }
}
