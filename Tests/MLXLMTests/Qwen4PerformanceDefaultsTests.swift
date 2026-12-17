import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4PerformanceDefaultsTests: XCTestCase {
    func testCachePolicyAndParentGrowth() {
        typealias Policy = Qwen4CachePolicy
        let flags = [Policy.gatherFlag, Policy.mirrorFlag, Policy.indexFlag]
        func settings(_ model: String, _ gpu: String, _ env: [String: String]) -> [Bool] {
            let p = Policy(modelType: model, gpu: gpu, environment: env)
            return [p.gather, p.mirror, p.index]
        }
        let ultra = "Apple M5 Ultra"
        let forced = Dictionary(uniqueKeysWithValues: flags.map { ($0, "1") })
        for model in ["qwen4_moe", "qwen4_moe_text"] {
            XCTAssertEqual(settings(model, ultra, [:]), [true, true, true])
            for flag in flags {
                XCTAssertEqual(settings(model, ultra, [flag: "0"]), flags.map { $0 != flag })
            }
            let max = "Apple M5 Max"
            XCTAssertEqual(settings(model, max, [:]), [false, false, false])
            XCTAssertEqual(settings(model, max, forced), [true, true, false])
            XCTAssertEqual(settings(model, max, [Policy.gatherFlag: "1"]), [true, false, false])
            XCTAssertEqual(settings(model, max, [Policy.mirrorFlag: "1"]), [false, true, false])
            for gpu in ["Apple M5 Pro", "Apple M5", "Apple M4", ""] {
                XCTAssertEqual(settings(model, gpu, forced), [false, false, false])
            }
        }
        XCTAssertEqual(settings("qwen4_exp", ultra, forced), [false, false, false])
        XCTAssertEqual(settings("qwen4_exp", "Apple M5 Max", forced), [false, false, false])
        XCTAssertEqual(
            PagedLayerCache.mirrorCapacity(needed: 16_385, maximum: 131_072, growth: true), 36_864)
        XCTAssertEqual(
            PagedLayerCache.mirrorCapacity(
                needed: 16_385, maximum: 131_072, growth: true, bounded: true), 32_768)
    }

    func testSelectorV2RequiresQualifiedChipAndBothSwitches() {
        typealias Selector = Qwen4ExpDecodeSelector
        let ultra = "Apple M5 Ultra"
        for model in ["qwen4_moe", "qwen4_moe_text"] {
            XCTAssertTrue(Selector.usesV2(modelType: model, gpu: ultra, environment: [:]))
            for key in [Selector.versionKey, Selector.environmentKey] {
                XCTAssertFalse(
                    Selector.usesV2(modelType: model, gpu: ultra, environment: [key: "0"]))
            }
            let max = "Apple M5 Max"
            XCTAssertFalse(Selector.usesV2(modelType: model, gpu: max, environment: [:]))
            XCTAssertTrue(
                Selector.usesV2(
                    modelType: model, gpu: max, environment: [Selector.versionKey: "1"]))
            XCTAssertFalse(
                Selector.usesV2(
                    modelType: model, gpu: max,
                    environment: [Selector.versionKey: "1", Selector.environmentKey: "0"]))
            for gpu in ["Apple M5 Pro", "Apple M5", "Apple M4 Ultra", ""] {
                XCTAssertFalse(
                    Selector.usesV2(
                        modelType: model, gpu: gpu, environment: [Selector.versionKey: "1"]))
            }
        }
        XCTAssertFalse(Selector.usesV2(modelType: "qwen4_exp", gpu: ultra, environment: [:]))
    }

    func testMaxSparseRowSwitchesRequireProviderOptIn() {
        for flag in [
            Qwen4ExpBatchedSparseQSA.environmentKey, Qwen4ExpBatchedSparseSelect.environmentKey,
        ] {
            func enabled(_ gpu: String, _ value: String?) -> Bool {
                Qwen4CachePolicy.sparseEnabled(
                    flag, modelType: "qwen4_moe", gpu: gpu,
                    environment: value.map { [flag: $0] } ?? [:])
            }
            XCTAssertTrue(enabled("Apple M5 Ultra", nil))
            XCTAssertTrue(enabled("Apple M5 Max", "1"))
            for value in [nil, "0", "off", "", "unknown"] as [String?] {
                XCTAssertFalse(enabled("Apple M5 Max", value))
            }
            for gpu in ["Apple M5 Pro", "Apple M4 Max", ""] {
                XCTAssertFalse(enabled(gpu, "1"))
            }
        }
    }

    func testNaxAttentionRequiresFixedGeometry() {
        XCTAssertTrue(Qwen4ExpQSANax.supports(kvHeads: 2, compressRatio: 4))
        for heads in [0, 1, 4] {
            XCTAssertFalse(Qwen4ExpQSANax.supports(kvHeads: heads, compressRatio: 4))
        }
        for ratio in [1, 2, 8] {
            XCTAssertFalse(Qwen4ExpQSANax.supports(kvHeads: 2, compressRatio: ratio))
        }
    }

    func testAbsentFlagsEnableNativeReadAndLayerProfile() {
        XCTAssertTrue(Qwen4ExpParallelQSA.fullKVEnabled(environment: [:]))
        XCTAssertTrue(Qwen4ExpLayerSubmission.enabled(environment: [:]))
        XCTAssertTrue(Qwen4ExpParallelQSA.enabled(environment: [:]))
        XCTAssertTrue(
            Qwen4ExpParallelQSA.enabled(environment: [Qwen4ExpParallelQSA.fullKVFlag: "1"]))
        XCTAssertTrue(Qwen4ExpParallelQSA.enabled(environment: [Qwen4ExpParallelQSA.flag: "1"]))
        XCTAssertTrue(Qwen4ExpCompactQSA.enabled(environment: [:]))
        XCTAssertTrue(PagedSelectedGather.boundEnabled(environment: [:]))
        XCTAssertFalse(Qwen4ExpCompactQSA.enabled(environment: [Qwen4ExpCompactQSA.envFlag: "0"]))
        XCTAssertFalse(
            PagedSelectedGather.boundEnabled(environment: [PagedSelectedGather.boundEnvFlag: "0"]))

    }

    func testInexactPrefillQualification() {
        for model in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4_moe_x"] {
            for gpu in [
                "Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra", "Apple M4",
                "Apple M3", "",
            ] {
                let allowed = Qwen4ExpInexactOptIn.qualified(modelType: model, gpu: gpu)
                XCTAssertEqual(
                    allowed,
                    ["qwen4_moe", "qwen4_moe_text"].contains(model) && gpu.hasPrefix("Apple M5"))
            }
        }
        XCTAssertTrue(Qwen4ExpQSAIndexerNax.isEnabled(environment: [:]))
        XCTAssertTrue(Qwen4ExpQSANax.isEnabled(environment: [:]))
        XCTAssertTrue(Qwen4ExpGDNPipelined.isEnabled(environment: [:]))
        for off in ["0", "false", "no", "off"] {
            XCTAssertFalse(
                Qwen4ExpQSAIndexerNax.isEnabled(environment: [Qwen4ExpQSAIndexerNax.envFlag: off]))
            XCTAssertFalse(Qwen4ExpQSANax.isEnabled(environment: [Qwen4ExpQSANax.envFlag: off]))
            XCTAssertFalse(
                Qwen4ExpGDNPipelined.isEnabled(environment: [Qwen4ExpGDNPipelined.envFlag: off]))
        }
    }

    func testExplicitOptOutAndExistingStrictFlagParsingRemainAvailable() {
        for value in ["0", "false", "off", "no", "", "true", "yes", "invalid"] {
            XCTAssertFalse(
                Qwen4ExpParallelQSA.fullKVEnabled(
                    environment: [Qwen4ExpParallelQSA.fullKVFlag: value]))
            XCTAssertFalse(
                Qwen4ExpLayerSubmission.enabled(
                    environment: [Qwen4ExpLayerSubmission.flag: value]))
            XCTAssertFalse(
                Qwen4ExpParallelQSA.enabled(
                    environment: [Qwen4ExpParallelQSA.flag: value]))
        }
        XCTAssertTrue(
            Qwen4ExpParallelQSA.fullKVEnabled(
                environment: [Qwen4ExpParallelQSA.fullKVFlag: "1"]))
        XCTAssertTrue(
            Qwen4ExpLayerSubmission.enabled(
                environment: [Qwen4ExpLayerSubmission.flag: "1"]))
        XCTAssertFalse(
            Qwen4ExpParallelQSA.fullKVEnabled(environment: [
                Qwen4ExpParallelQSA.flag: "1", Qwen4ExpParallelQSA.fullKVFlag: "0",
            ]))
    }

    func testAbsentValuePartitionDefaultIs32ForBothNativeReadLayouts() {
        for fallback in [1, 2, 4] {
            XCTAssertEqual(
                Qwen4ExpParallelQSA.valuePartitions(
                    requested: nil, fallback: fallback, compactKV: false, environment: [:]), 32)
            XCTAssertEqual(
                Qwen4ExpParallelQSA.valuePartitions(
                    requested: nil, fallback: fallback, compactKV: true, environment: [:]), 32)
        }
    }

    func testPartitionOverridesAndInvalidFallbackRemainUnchanged() {
        let flag = Qwen4ExpParallelQSA.valuePartitionsFlag
        for compactKV in [false, true] {
            for partitions in [1, 2, 4, 8, 16, 32] {
                XCTAssertEqual(
                    Qwen4ExpParallelQSA.valuePartitions(
                        requested: nil, fallback: 2, compactKV: compactKV,
                        environment: [flag: String(partitions)]), partitions)
                XCTAssertEqual(
                    Qwen4ExpParallelQSA.valuePartitions(
                        requested: partitions, fallback: 2, compactKV: compactKV,
                        environment: [flag: "16"]), partitions)
            }
            for invalid in ["", "0", "3", "64", "invalid"] {
                XCTAssertEqual(
                    Qwen4ExpParallelQSA.valuePartitions(
                        requested: nil, fallback: 2, compactKV: compactKV,
                        environment: [flag: invalid]), 2)
            }
            XCTAssertEqual(
                Qwen4ExpParallelQSA.valuePartitions(
                    requested: 3, fallback: 2, compactKV: compactKV, environment: [flag: "32"]), 2)
        }
    }
}
