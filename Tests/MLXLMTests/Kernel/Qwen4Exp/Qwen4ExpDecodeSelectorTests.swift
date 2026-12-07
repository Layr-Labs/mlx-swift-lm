import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of `Qwen4ExpDecodeSelector`, the `qwen4_moe` sparse-QSA block
    /// selector for windows of at most eight query rows. Its two kernels must
    /// reproduce today's four launches exactly:
    /// - the narrow score kernel, every fp32 score bit of the indexer's JIT
    ///   score kernel (`Qwen4ExpNativeIndexer.scores`);
    /// - the ascending top-k, `sorted(topKIndices(scores), axis: -1)
    ///   .asType(.int32)`, ties and masked sentinels included;
    /// - so the decode and verify selectors return the same blocks with the
    ///   switch on and off.
    @Suite(.serialized)
    struct Qwen4ExpDecodeSelectorTests {
        typealias Support = Qwen4ExpKernelSupport

        @Test
        func appliesToQwen4MoETargetsUnlessSwitchedOff() {
            #expect(Qwen4ExpDecodeSelector.applies(modelType: "qwen4_moe", enabled: true))
            #expect(Qwen4ExpDecodeSelector.applies(modelType: "qwen4_moe_text", enabled: true))
            #expect(!Qwen4ExpDecodeSelector.applies(modelType: "qwen4_moe", enabled: false))
            #expect(!Qwen4ExpDecodeSelector.applies(modelType: "qwen4_exp", enabled: true))
            #expect(!Qwen4ExpDecodeSelector.applies(modelType: "qwen3_5_moe", enabled: true))
            let key = Qwen4ExpDecodeSelector.environmentKey
            #expect(key == "DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR")
            #expect(Qwen4ExpDecodeSelector.enabled(environment: [:]))
            #expect(Qwen4ExpDecodeSelector.enabled(environment: [key: "1"]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!Qwen4ExpDecodeSelector.enabled(environment: [key: off]), "\(off)")
            }
        }

        /// Every score of 1 ... 8 query rows over 513 ... 15,305 pooled
        /// blocks (whole and partial 64-block tiles), with and without masked
        /// columns, contiguous and strided queries, bf16 and fp16.
        @Test
        func narrowScoresKeepTheIndexerKernelBits() throws {
            var mismatches = 0
            for (n, blocks) in [513, 1109, 2061, 15_305].enumerated() {
                for rows in 1 ... 8 {
                    for strided in [false, true] {
                        let seed = UInt64(7100 + 37 * n + 3 * rows + (strided ? 1 : 0))
                        let dtype: DType = rows == 3 ? .float16 : .bfloat16
                        let queries: MLXArray
                        if strided {
                            let wide = Support.input([1, rows, 6, 128], dtype: dtype, seed: seed)
                            queries = wide[0..., 0..., 1 ..< 5, 0...]
                        } else {
                            queries = Support.input([1, rows, 4, 128], dtype: dtype, seed: seed)
                        }
                        let pooled = Support.input([1, blocks, 128], dtype: dtype, seed: seed + 9)
                        // Decode/verify offsets (nothing masked) and an offset
                        // that masks the last blocks of every row.
                        for offset in [4 * blocks + 3 - rows, 4 * blocks - 4 * 40 - rows] {
                            let narrow = try #require(
                                Qwen4ExpDecodeSelector.scores(
                                    queries: queries, pooledKeys: pooled, maskQOffset: offset))
                            let today = try #require(
                                Qwen4ExpNativeIndexer.scores(
                                    queries: queries, pooledKeys: pooled, maskQOffset: offset))
                            #expect(narrow.shape == [1, rows, blocks])
                            if Support.bitPatterns(narrow) != Support.bitPatterns(today) {
                                mismatches += 1
                                Issue.record(
                                    "blocks=\(blocks) rows=\(rows) strided=\(strided) offset=\(offset): max diff \(Support.maxAbsDifference(narrow, today))"
                                )
                            }
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(mismatches == 0)
            #expect(
                Qwen4ExpDecodeSelector.scores(
                    queries: Support.input([1, 9, 4, 128], seed: 7099),
                    pooledKeys: Support.input([1, 600, 128], seed: 7098), maskQOffset: 2400)
                    == nil)
        }

        /// The ascending top-k against today's top-k + sort + cast: random
        /// scores, heavy ties (eight distinct values), signed zeros and the
        /// masked sentinel tail, 1 ... 8 rows, 512 ... 15,305 blocks.
        @Test
        func ascendingTopKIsTheSortedTopK() throws {
            let sentinel = -Float.greatestFiniteMagnitude
            var mismatches = 0
            for (n, blocks) in [512, 513, 1109, 4097, 15_305].enumerated() {
                for rows in [1, 2, 3, 5, 6, 8] {
                    let seed = UInt64(7300 + 31 * n + rows)
                    let random = MLXRandom.normal([1, rows, blocks], key: MLXRandom.key(seed))
                    let ties =
                        MLXRandom.randInt(
                            0 ..< Int32(8), [1, rows, blocks], key: MLXRandom.key(seed + 1)
                        ).asType(.float32) - 4
                    // Signed zeros among random scores: -0 and +0 order the same.
                    let pick = MLXRandom.randInt(
                        0 ..< Int32(3), [1, rows, blocks], key: MLXRandom.key(seed + 2))
                    let zeros = MLX.where(
                        pick .== Int32(0), MLXArray(Float(-0.0)),
                        MLX.where(pick .== Int32(1), MLXArray(Float(0.0)), random))
                    let columns = Qwen4ExpGatheredQSA.int32Range(blocks).reshaped([1, 1, blocks])
                    let masked = MLX.where(
                        columns .>= Int32(blocks - 37), MLXArray(sentinel), random)
                    for (label, scores) in [
                        ("random", random), ("ties", ties), ("zeros", zeros), ("masked", masked),
                    ] {
                        let s = scores.asType(.float32)
                        eval(s)
                        let ascending = try #require(Qwen4ExpDecodeSelector.ascendingTopK(s))
                        let topK = try #require(Qwen4ExpNativeIndexer.topKIndices(s))
                        let today = sorted(topK, axis: -1).asType(.int32)
                        #expect(ascending.dtype == .int32)
                        if !Support.isEqual(ascending, today) {
                            mismatches += 1
                            Issue.record("\(label) blocks=\(blocks) rows=\(rows) differs")
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(mismatches == 0)
            #expect(Qwen4ExpDecodeSelector.ascendingTopK(MLXArray.zeros([1, 1, 511])) == nil)
        }

        /// The decode selector (one query row past the budget) returns the
        /// same blocks with the narrow selector on and off.
        @Test
        func decodeSelectedBlocksAreUnchanged() throws {
            for (n, blocks) in [513, 1109, 15_305].enumerated() {
                for tail in [0, 3] {
                    let seed = UInt64(7500 + 11 * n + tail)
                    let keyTokens = 4 * blocks + tail
                    let queries = Support.input([1, 1, 4, 128], seed: seed)
                    let pooled = Support.input([1, blocks, 128], seed: seed + 5)
                    func select(_ on: Bool) -> MLXArray {
                        Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                            indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                            indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512,
                            decodeSelector: on)
                    }
                    let narrow = select(true)
                    let today = select(false)
                    #expect(narrow.dtype == today.dtype)
                    #expect(
                        Support.isEqual(narrow, today), "blocks=\(blocks) tail=\(tail)")
                }
            }
        }

        /// The verify selector (2 ... 6 query rows) around the budget
        /// crossover, where some rows still keep `0 ..< 512` and the others
        /// their top-k, and well past it.
        @Test
        func verifySelectedBlocksAreUnchanged() throws {
            for width in 2 ... 6 {
                for keyTokens in [2050, 2052, 2055, 2060, 4437, 61_226] {
                    let blocks = keyTokens / 4
                    guard blocks > 512 else { continue }
                    let seed = UInt64(7700 + 13 * width + keyTokens % 97)
                    let queries = Support.input([1, width, 4, 128], seed: seed)
                    let pooled = Support.input([1, blocks, 128], seed: seed + 3)
                    func select(_ on: Bool) -> MLXArray {
                        Qwen4ExpGatheredQSA.verifySelectedBlocks(
                            indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                            indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512, ratio: 4,
                            decodeSelector: on)
                    }
                    let narrow = select(true)
                    let today = select(false)
                    #expect(narrow.dtype == .int32 && today.dtype == .int32)
                    #expect(
                        Support.isEqual(narrow, today), "width=\(width) keyTokens=\(keyTokens)")
                }
                Memory.clearCache()
            }
        }
    }
}
