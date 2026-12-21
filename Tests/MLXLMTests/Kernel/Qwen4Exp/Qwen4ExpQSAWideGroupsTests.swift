import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// W15-09 decode-selector grid occupancy (`DARKBLOOM_QWEN4_QSA_WIDE_GROUPS`)
    /// and the existing wide-scoring geometry switches (`QSA_WIDE_BN`,
    /// `QSA_PACKED_SCORE`). Changing only the launch grid or subtile width must
    /// keep every fp32 score bit: subtiles write disjoint score columns and the
    /// per-key MMA chain, head-order ReLU sum, mask and scale are unchanged.
    @Suite(.serialized)
    struct Qwen4ExpQSAWideGroupsTests {
        typealias Support = Qwen4ExpKernelSupport
        static let bn = Qwen4ExpDecodeSelector.wideBlocksEnvFlag
        static let groups = Qwen4ExpDecodeSelector.wideGroupsEnvFlag
        static let packed = Qwen4ExpDecodeSelector.packedScoreEnvFlag

        @Test func wideSelectorSwitchesAreDefaultOffAndParseOnlyReviewedValues() {
            #expect(Self.bn == "DARKBLOOM_QWEN4_QSA_WIDE_BN")
            #expect(Self.groups == "DARKBLOOM_QWEN4_QSA_WIDE_GROUPS")
            #expect(Self.packed == "DARKBLOOM_QWEN4_QSA_PACKED_SCORE")
            #expect(Qwen4ExpDecodeSelector.wideBlocks(environment: [:]) == 32)
            for value in ["8", " 8 ", "16", "32"] {
                #expect(
                    Qwen4ExpDecodeSelector.wideBlocks(environment: [Self.bn: value])
                        == Int(value.trimmingCharacters(in: .whitespaces)),
                    "\(value)")
            }
            for value in ["", "0", "1", "24", "64", "bogus"] {
                #expect(
                    Qwen4ExpDecodeSelector.wideBlocks(environment: [Self.bn: value]) == 32,
                    "\(value)")
            }
            #expect(Qwen4ExpDecodeSelector.wideSplit(environment: [:]) == 2)
            for value in ["1", " 1 ", "2", "4", " 4 "] {
                #expect(
                    Qwen4ExpDecodeSelector.wideSplit(environment: [Self.groups: value])
                        == Int(value.trimmingCharacters(in: .whitespaces)),
                    "\(value)")
            }
            for value in ["", "0", "3", "8", "bogus"] {
                #expect(
                    Qwen4ExpDecodeSelector.wideSplit(environment: [Self.groups: value]) == 2,
                    "\(value)")
            }
            #expect(!Qwen4ExpDecodeSelector.packedScoreEnabled(gpu: "Apple M5 Ultra", environment: [:]))
            for value in ["1", "true", "yes", "on", " ON "] {
                #expect(
                    Qwen4ExpDecodeSelector.packedScoreEnabled(
                        gpu: "Apple M5 Ultra", environment: [Self.packed: value]),
                    "\(value)")
            }
            #expect(
                !Qwen4ExpDecodeSelector.packedScoreEnabled(
                    gpu: "Apple M5 Ultra", environment: [Self.packed: "0"]))
            #expect(
                !Qwen4ExpDecodeSelector.packedScoreEnabled(
                    gpu: "Apple M3 Ultra", environment: [Self.packed: "1"]))
            #expect(
                !Qwen4ExpDecodeSelector.packedScoreEnabled(
                    modelType: "qwen4_dense", gpu: "Apple M5 Ultra",
                    environment: [Self.packed: "1"]))
            #expect(
                Qwen4ExpDecodeSelector.packedScoreEnabled(
                    modelType: "qwen4_moe_text", gpu: "Apple M5 Ultra",
                    environment: [Self.packed: "1"]))
            #expect(
                !Qwen4ExpDecodeSelector.packedScoreEnabled(
                    modelType: "qwen4_exp", gpu: "Apple M5 Ultra",
                    environment: [Self.packed: "1"]))
            #expect(
                !Qwen4ExpDecodeSelector.packedScoreEnabled(
                    modelType: "qwen4_moe", gpu: "Apple M4 Max",
                    environment: [Self.packed: "1"]))
            for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"] {
                #expect(
                    Qwen4ExpDecodeSelector.packedScoreEnabled(
                        modelType: "qwen4_moe", gpu: gpu, environment: [Self.packed: "1"]),
                    "\(gpu)")
            }
            for modelType in ["qwen4_moe", "qwen4_moe_text"] {
                #expect(
                    Qwen4ExpDecodeSelector.packedScoreEnabled(
                        modelType: modelType, gpu: "Apple M5 Ultra",
                        environment: [Self.packed: "1"]),
                    "\(modelType)")
            }
        }

        @Test func theV2WidePathIsScopeGatedToQualifiedQwen4MoEOnM5UltraAndMax() {
            let env = [
                Qwen4ExpDecodeSelector.versionKey: "1",
                Qwen4ExpDecodeSelector.environmentKey: "1",
            ]
            for modelType in ["qwen4_moe", "qwen4_moe_text"] {
                #expect(
                    Qwen4ExpDecodeSelector.usesV2(
                        modelType: modelType, gpu: "Apple M5 Ultra", environment: env),
                    "\(modelType)")
                #expect(
                    Qwen4ExpDecodeSelector.applies(modelType: modelType, enabled: true),
                    "\(modelType)")
            }
            for modelType in ["qwen4_dense", "qwen4_exp", "qwen4_exp_text", "qwen3_5_moe", "bogus"] {
                #expect(
                    !Qwen4ExpDecodeSelector.usesV2(
                        modelType: modelType, gpu: "Apple M5 Ultra", environment: env),
                    "\(modelType)")
                #expect(
                    !Qwen4ExpDecodeSelector.applies(modelType: modelType, enabled: true),
                    "\(modelType)")
            }
            // Max requires an explicit V2 opt-in even when the selector is enabled.
            #expect(Qwen4ExpDecodeSelector.usesV2(
                modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: env))
            #expect(!Qwen4ExpDecodeSelector.usesV2(
                modelType: "qwen4_moe", gpu: "Apple M5 Max",
                environment: [Qwen4ExpDecodeSelector.environmentKey: "1"]))
            for gpu in ["Apple M5", "Apple M5 Pro", "Apple M4 Max", "Apple M3 Ultra", ""] {
                #expect(
                    !Qwen4ExpDecodeSelector.usesV2(
                        modelType: "qwen4_moe", gpu: gpu, environment: env),
                    "\(gpu)")
            }
            #expect(
                !Qwen4ExpDecodeSelector.usesV2(
                    modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                    environment: [Qwen4ExpDecodeSelector.environmentKey: "0"]))
            #expect(
                !Qwen4ExpDecodeSelector.usesV2(
                    modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                    environment: [Qwen4ExpDecodeSelector.versionKey: "0"]))
        }

        @Test func wideGroupsKeepsTheParentGridAtSplitTwoAndChangesOnlyOccupancy() {
            // 300K tokens = 75,045 blocks (W13C/W11B geometry).
            let blocks = 75_045
            for (bn, subtiles, expected) in [
                (32, 2_346, [587, 294, 147]),
                (8, 9_381, [2_346, 1_173, 587]),
            ] {
                #expect((blocks + bn - 1) / bn == subtiles, "bn=\(bn)")
                let splits = [1, 2, 4]
                for (split, groups) in zip(splits, expected) {
                    #expect(
                        Qwen4ExpDecodeSelector.wideGroups(subtiles: subtiles, split: split)
                            == groups, "bn=\(bn) split=\(split)")
                }
            }
            // The parent split-2 formula, including the <=128-TG short-context
            // path, is unchanged for every subtile count up to 300K blocks.
            for subtiles in 1 ... 3_000 {
                let groupsOne = (subtiles + 3) / 4
                let parent =
                    groupsOne <= 128
                    ? groupsOne
                    : max(128, (subtiles + 7) / 8)
                #expect(Qwen4ExpDecodeSelector.wideGroups(subtiles: subtiles, split: 2) == parent)
            }
        }

        @Test func wideGroupsAndSubtileWidthKeepEveryScoreBit() throws {
            var mismatches = 0
            let variants: [(String, [String: String], Int)] = [
                ("bn8_split1", [Self.bn: "8"], 1),
                ("bn8_split2", [Self.bn: "8"], 2),
                ("bn8_split4", [Self.bn: "8"], 4),
                ("bn32_split1", [Self.bn: "32"], 1),
                ("bn32_split2", [Self.bn: "32"], 2),
                ("bn32_split4", [Self.bn: "32"], 4),
            ]
            for dtype in [DType.bfloat16, .float16] {
                for (n, blocks) in [513, 4_097, 15_305, 75_001].enumerated() {
                    let seed = UInt64(0x9D00 + 37 * n + (dtype == .float16 ? 1 : 0))
                    let queries = Support.input([1, 1, 4, 128], dtype: dtype, seed: seed)
                    let pooled = Support.input([1, blocks, 128], dtype: dtype, seed: seed + 101)
                    for offset in [4 * blocks - 1, 4 * blocks - 149] {
                        let stock = try #require(
                            Qwen4ExpDecodeSelector.scores(
                                queries: queries, pooledKeys: pooled, maskQOffset: offset,
                                v2: true, environment: [:], headpackVariant: nil,
                                wideSplit: 2))
                        #expect(stock.shape == [1, 1, blocks])
                        let stockBits = Support.bitPatterns(stock)
                        for (label, env, split) in variants {
                            let selected = try #require(
                                Qwen4ExpDecodeSelector.scores(
                                    queries: queries, pooledKeys: pooled, maskQOffset: offset,
                                    v2: true, environment: env, headpackVariant: nil,
                                    wideSplit: split))
                            #expect(selected.shape == [1, 1, blocks])
                            if Support.bitPatterns(selected) != stockBits {
                                mismatches += 1
                                Issue.record(
                                    "\(label) dtype=\(dtype) blocks=\(blocks) offset=\(offset): max abs \(Support.maxAbsDifference(selected, stock))")
                            }
                        }
                    }
                    Memory.clearCache()
                }
            }
            #expect(mismatches == 0)
        }

        @Test func wideGroupsKeepsVerifyRowsBitIdentical() throws {
            var mismatches = 0
            let dtype = DType.bfloat16
            let blocks = 15_305
            let pooled = Support.input([1, blocks, 128], dtype: dtype, seed: 0x9E41)
            for rows in [2, 4, 7, 8] {
                let queries = Support.input(
                    [1, rows, 4, 128], dtype: dtype, seed: UInt64(0x9E50 + rows))
                for offset in [4 * blocks - 1, 4 * blocks - 149] {
                    let stock = try #require(
                        Qwen4ExpDecodeSelector.scores(
                            queries: queries, pooledKeys: pooled, maskQOffset: offset,
                            v2: true, environment: [:], headpackVariant: nil,
                            wideSplit: 2))
                    #expect(stock.shape == [1, rows, blocks])
                    let stockBits = Support.bitPatterns(stock)
                    for split in [1, 2, 4] {
                        for env in [[String: String](), [Self.bn: "8"]] {
                            let selected = try #require(
                                Qwen4ExpDecodeSelector.scores(
                                    queries: queries, pooledKeys: pooled, maskQOffset: offset,
                                    v2: true, environment: env, headpackVariant: nil,
                                    wideSplit: split))
                            if Support.bitPatterns(selected) != stockBits {
                                mismatches += 1
                                Issue.record(
                                    "rows=\(rows) split=\(split) env=\(env) offset=\(offset): max abs \(Support.maxAbsDifference(selected, stock))")
                            }
                        }
                    }
                }
            }
            #expect(mismatches == 0)
        }
    }
}
