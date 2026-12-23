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
    }
}
