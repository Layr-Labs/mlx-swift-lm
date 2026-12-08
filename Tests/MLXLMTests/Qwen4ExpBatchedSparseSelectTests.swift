import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `Qwen4ExpBatchedSparseSelect` (`DARKBLOOM_QWEN4_SPARSE_ROWS_SELECT_BATCH`):
/// the deferred sparse decode rows select their blocks in one score launch
/// (every row's pooled index keys bound in place) and one top-k launch. Each
/// row's scores and 512 blocks are bit for bit its one-row call's, for 1 to 8
/// rows of mixed block counts (513 to 32K), and for a row whose pooled bank
/// grows past a 2,048-block capacity step between steps. Rows == solo
/// through the engine is `Qwen4MultirowEngineTests
/// .testSparseDecodeRowsAttendInOneBatchWithRowsAloneTokens`.
@Suite("Qwen4 batched sparse select", .serialized)
struct Qwen4ExpBatchedSparseSelectTests {
    typealias Select = Qwen4ExpBatchedSparseSelect

    /// 1, 2, 5 and 8 rows (binding classes 1, 2, 8, 8 and, with three rows,
    /// 4), block counts from the 513 at the budget crossover to 32K, every
    /// tail residue; bf16 and fp16.
    @Test func batchedSelectionKeepsEveryRowsScoresAndBlocks() {
        let cases: [(DType, [Int])] = [
            (.bfloat16, [513]),
            (.bfloat16, [513, 2_048]),
            (.bfloat16, [2_049, 700, 1_537]),
            (.bfloat16, [513, 2_048, 700, 32_768, 1_537]),
            (.bfloat16, [513, 2_049, 4_100, 700, 32_768, 1_024, 2_047, 513]),
            (.float16, [1_537, 513, 4_100]),
        ]
        for (index, c) in cases.enumerated() {
            #expect(
                Select.check(dtype: c.0, blocks: c.1, seed: 600 + UInt64(index) * 17),
                "\(c.0) \(c.1)")
        }
    }

    @Test func switchAndModelGate() {
        let key = Select.environmentKey
        #expect(key == "DARKBLOOM_QWEN4_SPARSE_ROWS_SELECT_BATCH")
        #expect(Select.applies(modelType: "qwen4_moe", environment: [:]))
        #expect(Select.applies(modelType: "qwen4_moe_text", environment: [:]))
        #expect(!Select.applies(modelType: "qwen4_exp", environment: [:]))
        #expect(!Select.applies(modelType: "qwen3_5_moe", environment: [key: "1"]))
        for off in ["0", "false", "no", "off", " OFF "] {
            #expect(!Select.applies(modelType: "qwen4_moe", environment: [key: off]), "\(off)")
        }
        // Never without stage A.
        #expect(
            !Select.applies(
                modelType: "qwen4_moe",
                environment: [Qwen4ExpBatchedSparseQSA.environmentKey: "0", key: "1"]))
        // Flash-Next takes it only where stage A runs too.
        #expect(
            Select.applies(
                modelType: "qwen4_exp",
                environment: [Qwen4ExpBatchedSparseQSA.environmentKey: "1", key: "1"]))
        #expect(!Select.applies(modelType: "qwen4_exp", environment: [key: "1"]))
        Select.$enabledOverride.withValue(false) {
            #expect(!Select.applies(modelType: "qwen4_moe", environment: [:]))
        }
        #expect(Select.bindingClass(rows: 1) == 1 && Select.bindingClass(rows: 3) == 4)
        #expect(Select.bindingClass(rows: 8) == 8 && Select.bindingClass(rows: 9) == nil)
    }

    /// Three rows decoding 21 steps; row 0's pooled bank (`Qwen4ExpPooledIndex
    /// .extend`, as decode extends it) grows from 2,045 to 2,050 blocks and
    /// so moves from its first 2,048-block allocation to a 4,096-block one
    /// mid-test. Every step, every row's batched scores and blocks equal its
    /// one-row selection over its current logical pooled view.
    @Test func rowCrossingThePooledCapacityStepKeepsItsSelection() throws {
        let ratio = 4
        let tokens = [8_200, 2_403, 6_001]
        var raw: [MLXArray] = []
        var positions: [MLXArray] = []
        for (row, count) in tokens.enumerated() {
            raw.append(
                MLXRandom.normal([1, count, Select.headDim], key: MLXRandom.key(700 + UInt64(row)))
                    .asType(.bfloat16))
            positions.append(Qwen4ExpGatheredQSA.int32Range(0, count).reshaped([1, count]))
        }
        let norm: (MLXArray) -> MLXArray = { $0 }
        let rope: (MLXArray, MLXArray) -> MLXArray = { states, _ in states }
        var banks: [(keys: MLXArray?, blocks: Int)] = Array(repeating: (nil, 0), count: 3)
        var capacities: [Int] = []
        for step in 0 ..< 21 {
            // Row 0 decodes 8,180 ... 8,200 tokens; rows 1 and 2 hold theirs.
            let lengths = [8_180 + step, tokens[1] - 20 + step, tokens[2]]
            var pooled: [MLXArray] = []
            var queries: [MLXArray] = []
            for row in 0 ..< 3 {
                let length = lengths[row]
                banks[row] = Qwen4ExpPooledIndex.extend(
                    stored: banks[row].keys, storedBlocks: banks[row].blocks,
                    indexKeys: raw[row][0..., 0 ..< length, 0...],
                    indexPositionIds: positions[row][0..., 0 ..< length],
                    compressRatio: ratio, indexKeyNorm: norm, applyIndexRope: rope)
                pooled.append(
                    try #require(
                        Qwen4ExpPooledIndex.logicalKeys(banks[row].keys, blocks: banks[row].blocks))
                )
                queries.append(
                    MLXRandom.normal(
                        [1, 1, Select.heads, Select.headDim],
                        key: MLXRandom.key(800 + UInt64(step * 3 + row))
                    ).asType(.bfloat16))
            }
            capacities.append(try #require(banks[0].keys).dim(1))
            let offsets = lengths.map { $0 - 1 }
            let batched = Select.select(
                indexQueries: queries, pooled: pooled, maskQOffsets: offsets)
            eval(batched.scores, batched.selected)
            for row in 0 ..< 3 {
                let scores = try #require(
                    Qwen4ExpDecodeSelector.scores(
                        queries: queries[row], pooledKeys: pooled[row], maskQOffset: offsets[row]))
                let selected = try #require(Qwen4ExpDecodeSelector.ascendingTopK(scores))
                eval(scores, selected)
                let blocks = pooled[row].dim(1)
                #expect(blocks == lengths[row] / ratio)
                #expect(
                    batched.scores[0, row, 0 ..< blocks].asArray(Float.self).map(\.bitPattern)
                        == scores.asArray(Float.self).map(\.bitPattern),
                    "step \(step) row \(row) scores")
                #expect(
                    batched.selected[0, row].asArray(Int32.self) == selected.asArray(Int32.self),
                    "step \(step) row \(row) blocks")
            }
        }
        // Row 0's bank moved from its 2,048-block allocation to a larger one.
        #expect(capacities.first == 2_048)
        #expect((capacities.last ?? 0) > 2_048)
    }
}
