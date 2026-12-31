import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of `Qwen4ExpDecodePV`, the pipelined sparse-QSA decode core:
    /// with int32 block ids (no cast), the software-pipelined ordered PV
    /// kernel and/or the pipelined QK score kernel, the compact-KV attention
    /// output must be byte-for-byte today's (uint32 ids, the original score
    /// and values kernels) for decode and verify widths,
    /// both query-group sizes, 32 and 4 value partitions, and windows at the
    /// budget crossover where some slots are invalid.
    @Suite(.serialized)
    struct Qwen4ExpDecodePVTests {

        @Test
        func appliesToQwen4MoETargetsUnlessSwitchedOff() {
            #expect(Qwen4ExpDecodePV.applies(modelType: "qwen4_moe", enabled: true))
            #expect(!Qwen4ExpDecodePV.applies(modelType: "qwen4_moe", enabled: false))
            #expect(!Qwen4ExpDecodePV.applies(modelType: "qwen4_exp", enabled: true))
            let key = Qwen4ExpDecodePV.environmentKey
            #expect(key == "DARKBLOOM_QWEN4_QSA_DECODE_CORE")
            #expect(Qwen4ExpDecodePV.enabled(environment: [:]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!Qwen4ExpDecodePV.enabled(environment: [key: off]), "\(off)")
            }
            let qkKey = Qwen4ExpDecodePV.qkEnvironmentKey
            #expect(qkKey == "DARKBLOOM_QWEN4_QSA_DECODE_QK")
            #expect(Qwen4ExpDecodePV.qkEnabled(environment: [:]))
            #expect(!Qwen4ExpDecodePV.qkEnabled(environment: [qkKey: "0"]))
            #expect(Qwen4ExpDecodePV.qkApplies(modelType: "qwen4_moe", enabled: true))
            #expect(!Qwen4ExpDecodePV.qkApplies(modelType: "qwen4_exp", enabled: true))
            // One request's calls only; a batched decode's rows keep the earlier kernels.
            #expect(Qwen4ExpDecodePV.coreApplies(true, batchedRow: false))
            #expect(!Qwen4ExpDecodePV.coreApplies(true, batchedRow: true))
            #expect(!Qwen4ExpDecodePV.coreApplies(false, batchedRow: false))
            #expect(Qwen4ExpDecodePV.covers(valueTile: 8, partitions: 32, compactKV: true))
            #expect(Qwen4ExpDecodePV.covers(valueTile: 64, partitions: 4, compactKV: true))
            #expect(!Qwen4ExpDecodePV.covers(valueTile: 64, partitions: 1, compactKV: true))
            #expect(!Qwen4ExpDecodePV.covers(valueTile: 8, partitions: 32, compactKV: false))
        }

        /// `Qwen4ExpAttentionPlaces` for one request: the load check and the whole
        /// attention call against today's kernels, with the way taken.
        @Test
        func valuePlacesKeepTheCompactAttentionBytes() throws {
            Qwen4ExpAttentionPlaces.resetForTesting()
            #expect(Qwen4ExpAttentionPlaces.checkAlone())
            let slots = Qwen4ExpCompactQSA.slotsPerQuery
            for (count, width) in [(2_053, 1), (2_300, 2), (6_143, 3), (30_002, 4)] {
                let offset = count - width
                let seed = UInt64(8_800 + count)
                let queries = MLXRandom.normal([1, 16, width, 256], key: MLXRandom.key(seed))
                    .asType(.bfloat16)
                let keys = MLXRandom.normal(
                    [1, 2, width * slots, 256], key: MLXRandom.key(seed + 1)
                ).asType(.bfloat16)
                let values = MLXRandom.normal(
                    [1, 2, width * slots, 256], key: MLXRandom.key(seed + 2)
                ).asType(.bfloat16)
                let blocks = (0 ..< width).flatMap { row -> [Int32] in
                    (0 ..< 512).map { Int32($0 * ((offset + row + 1) / 4) / 512) }
                }
                func attend(_ places: Bool) throws -> [UInt8] {
                    try Qwen4ExpAttentionPlaces.$override.withValue(places) {
                        Self.bytes(
                            try #require(
                                Qwen4ExpNativeSparseGQA.attend(
                                    queries: queries, keys: keys, values: values,
                                    selectedBlocks: MLXArray(blocks, [1, width, 512]),
                                    qOffset: offset, compactLogicalKeyTokens: count,
                                    parallelScores: true, parallelValuePartitions: 32,
                                    parallelFullKV: false, decodeCore: true, decodeQK: true)))
                    }
                }
                let before = Qwen4ExpAttentionPlaces.calls.alone
                let today = try attend(false)
                #expect(Qwen4ExpAttentionPlaces.calls.alone == before)
                #expect(try attend(true) == today, "\(count) tokens, \(width) rows")
                #expect(Qwen4ExpAttentionPlaces.calls.alone == before + 1)
            }
        }

        static func bytes(_ a: MLXArray) -> [UInt8] {
            eval(a)
            return [UInt8](a.asData(access: .copy).data)
        }

        @Test(arguments: [8, 12])
        func pipelinedCoreKeepsTheCompactAttentionBytes(_ gqa: Int) throws {
            let slots = Qwen4ExpCompactQSA.slotsPerQuery
            var mismatches = 0
            for count in [2052, 4441, 16_389] {
                for width in [1, 2, 5, 6] where count - width >= 2048 {
                    let offset = count - width
                    let seed = UInt64(8100 + 7 * gqa + width + count % 101)
                    let queries = MLXRandom.normal(
                        [1, 2 * gqa, width, 256], key: MLXRandom.key(seed)
                    ).asType(.bfloat16)
                    let keys = MLXRandom.normal(
                        [1, 2, width * slots, 256], key: MLXRandom.key(seed + 1)
                    ).asType(.bfloat16)
                    let values = MLXRandom.normal(
                        [1, 2, width * slots, 256], key: MLXRandom.key(seed + 2)
                    ).asType(.bfloat16)
                    let selected = (0 ..< width).flatMap { column -> [Int32] in
                        let complete = (offset + column + 1) / 4
                        return (0 ..< 512).map { Int32($0 * max(complete, 1) / 512) }
                    }
                    let blocks = MLXArray(selected, [1, width, 512])
                    eval(queries, keys, values, blocks)
                    for partitions in [32, 4] {
                        func attend(core: Bool, qk: Bool) throws -> MLXArray {
                            try #require(
                                Qwen4ExpNativeSparseGQA.attend(
                                    queries: queries, keys: keys, values: values,
                                    selectedBlocks: blocks, qOffset: offset,
                                    compactLogicalKeyTokens: count,
                                    parallelScores: true, parallelValuePartitions: partitions,
                                    parallelFullKV: false, decodeCore: core, decodeQK: qk))
                        }
                        let today = Self.bytes(try attend(core: false, qk: false))
                        for (core, qk) in [(true, false), (false, true), (true, true)] {
                            let pipelined = try attend(core: core, qk: qk)
                            #expect(pipelined.shape == [1, width, 2 * gqa, 256])
                            if Self.bytes(pipelined) != today {
                                mismatches += 1
                                Issue.record(
                                    "gqa=\(gqa) count=\(count) width=\(width) partitions=\(partitions) core=\(core) qk=\(qk) differs"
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
