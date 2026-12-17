import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of the compact path for MTP verify windows past the QSA budget
    /// (`Qwen4ExpCompactQSA.compactVerifyEnvFlag`): a window of W = 2 ... 6
    /// rows must give every row exactly what that token gets when it is
    /// decoded alone (MTP == plain), even where W x 2051 slots reach the
    /// context (W >= 3 at 4.4K keys):
    /// - the window's selected blocks per row == that row's decode selection
    ///   over its own pooled blocks (narrow selector on and off);
    /// - the window's compact attention rows == that row's one-row compact
    ///   attention (pipelined core on and off), byte for byte.
    @Suite(.serialized)
    struct Qwen4ExpCompactVerifyTests {
        typealias Support = Qwen4ExpKernelSupport

        @Test
        func compactVerifySwitchAndModelGate() {
            let key = Qwen4ExpCompactQSA.compactVerifyEnvFlag
            #expect(key == "DARKBLOOM_QWEN4_QSA_COMPACT_VERIFY")
            #expect(Qwen4ExpCompactQSA.compactVerifyEnabled(environment: [:]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!Qwen4ExpCompactQSA.compactVerifyEnabled(environment: [key: off]), "\(off)")
            }
            #expect(Qwen4ExpCompactQSA.compactVerifyApplies(modelType: "qwen4_moe", enabled: true))
            #expect(
                !Qwen4ExpCompactQSA.compactVerifyApplies(modelType: "qwen4_moe", enabled: false))
            #expect(!Qwen4ExpCompactQSA.compactVerifyApplies(modelType: "qwen4_exp", enabled: true))
            // 4.4K keys: a 3-row window is not a sparsity win, but eligible.
            #expect(!Qwen4ExpCompactQSA.isSparsityWin(offset: 4437, width: 3))
            #expect(Qwen4ExpCompactQSA.eligible(offset: 4437, width: 3))
            #expect(Qwen4ExpCompactQSA.eligible(offset: 4437, width: 6))
            #expect(!Qwen4ExpCompactQSA.eligible(offset: 4437, width: 7))
        }

        static func bytes(_ a: MLXArray) -> [UInt8] {
            eval(a)
            return [UInt8](a.asData(access: .copy).data)
        }

        @Test
        func verifyWindowRowsSelectLikeSoloDecode() throws {
            for width in 2 ... 6 {
                for offset in [2049, 4437, 12_000] {
                    let keyTokens = offset + width
                    let blocks = keyTokens / 4
                    let seed = UInt64(9600 + 17 * width + offset % 89)
                    let queries = Support.input([1, width, 4, 128], seed: seed)
                    let pooled = Support.input([1, blocks, 128], seed: seed + 1)
                    for narrow in [false, true] {
                        let window = Qwen4ExpGatheredQSA.verifySelectedBlocks(
                            indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                            indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512, ratio: 4,
                            decodeSelector: narrow)
                        for row in 0 ..< width {
                            let rowKeys = offset + row + 1
                            let rowBlocks = rowKeys / 4
                            let solo = Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                                indexQueries: queries[0..., row ..< row + 1],
                                pooledIndexKeys: pooled[0..., 0 ..< rowBlocks],
                                keyTokens: rowKeys, indexerHeadDim: 128,
                                maxBlocks: rowBlocks, blockBudget: 512, decodeSelector: narrow)
                            #expect(
                                Support.isEqual(window[0..., row ..< row + 1], solo),
                                "width=\(width) offset=\(offset) row=\(row) narrow=\(narrow)")
                        }
                    }
                }
                Memory.clearCache()
            }
        }

        @Test
        func verifyWindowRowsAttendLikeSoloDecode() throws {
            let slots = Qwen4ExpCompactQSA.slotsPerQuery
            var mismatches = 0
            for width in 2 ... 6 {
                for offset in [2049, 4437] {
                    let keyTokens = offset + width
                    let seed = UInt64(9700 + 13 * width + offset % 97)
                    let queries = MLXRandom.normal(
                        [1, 16, width, 256], key: MLXRandom.key(seed)
                    ).asType(.bfloat16)
                    let keys = MLXRandom.normal(
                        [1, 2, width * slots, 256], key: MLXRandom.key(seed + 1)
                    ).asType(.bfloat16)
                    let values = MLXRandom.normal(
                        [1, 2, width * slots, 256], key: MLXRandom.key(seed + 2)
                    ).asType(.bfloat16)
                    let selected = (0 ..< width).flatMap { row -> [Int32] in
                        let complete = (offset + row + 1) / 4
                        return (0 ..< 512).map { Int32($0 * complete / 512) }
                    }
                    let blocks = MLXArray(selected, [1, width, 512])
                    eval(queries, keys, values, blocks)
                    for (core, qk) in [(false, false), (true, true)] {
                        let window = try #require(
                            Qwen4ExpNativeSparseGQA.attend(
                                queries: queries, keys: keys, values: values,
                                selectedBlocks: blocks, qOffset: offset,
                                outputPartitions: Qwen4ExpGatheredQSA.verifyOutputPartitions(
                                    queryTokens: width),
                                compactLogicalKeyTokens: keyTokens,
                                decodeCore: core, decodeQK: qk))
                        for row in 0 ..< width {
                            let range = row * slots ..< (row + 1) * slots
                            let solo = try #require(
                                Qwen4ExpNativeSparseGQA.attend(
                                    queries: queries[0..., 0..., row ..< row + 1],
                                    keys: keys[0..., 0..., range],
                                    values: values[0..., 0..., range],
                                    selectedBlocks: blocks[0..., row ..< row + 1],
                                    qOffset: offset + row,
                                    outputPartitions: Qwen4ExpGatheredQSA.decodeOutputPartitions(),
                                    compactLogicalKeyTokens: offset + row + 1,
                                    decodeCore: core, decodeQK: qk))
                            if Self.bytes(window[0..., row ..< row + 1]) != Self.bytes(solo) {
                                mismatches += 1
                                Issue.record(
                                    "width=\(width) offset=\(offset) row=\(row) core=\(core) differs"
                                )
                            }
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(mismatches == 0)
        }
    }
}
