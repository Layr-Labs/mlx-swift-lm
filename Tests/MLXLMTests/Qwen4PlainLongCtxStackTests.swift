import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Qwen4 plain long-context stack scope")
struct Qwen4ExpPlainLongCtxStackTests {
    static let master = "DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK"
    static let wide = "DARKBLOOM_QWEN4_QSA_WIDE_BN"
    static let partitions = "DARKBLOOM_QWEN4_QSA_TOPK_PARTITIONS"
    static let ultra = "Apple M5 Ultra"

    @Test func masterParsesDefaultOffAndOnWordsOnly() {
        for raw in [nil, "", " ", "0", "false", "no", "off", "OFF", "2", "enabled"] {
            var environment: [String: String] = [:]
            if let raw { environment[Self.master] = raw }
            #expect(!Qwen4ExpPlainLongCtxStack.requested(environment: environment))
        }
        for raw in ["1", " true ", "YES", "On", "\ton\n"] {
            let environment = [Self.master: raw]
            #expect(Qwen4ExpPlainLongCtxStack.requested(environment: environment))
        }
    }

    @Test func scopeIsQwen4MoEOnAppleM5UltraOnly() {
        #expect(Qwen4ExpPlainLongCtxStack.modelInScope("qwen4_moe"))
        #expect(Qwen4ExpPlainLongCtxStack.modelInScope("qwen4_moe_text"))
        for model in ["qwen4_moe_mtp", "Qwen4_MoE", "qwen3_moe", "llama", ""] {
            #expect(!Qwen4ExpPlainLongCtxStack.modelInScope(model), "\(model)")
        }
        let on = [Self.master: "1"]
        #expect(
            Qwen4ExpPlainLongCtxStack.qualified(
                modelType: "qwen4_moe", gpu: Self.ultra, environment: on))
        #expect(
            Qwen4ExpPlainLongCtxStack.qualified(
                modelType: "qwen4_moe_text", gpu: Self.ultra, environment: on))
        for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "", "unknown"] {
            #expect(
                !Qwen4ExpPlainLongCtxStack.qualified(
                    modelType: "qwen4_moe", gpu: gpu, environment: on), "\(gpu)")
        }
        #expect(
            !Qwen4ExpPlainLongCtxStack.qualified(
                modelType: "qwen3_moe", gpu: Self.ultra, environment: on))
        #expect(
            !Qwen4ExpPlainLongCtxStack.qualified(
                modelType: "qwen4_moe", gpu: Self.ultra, environment: [:]))
        #expect(
            !Qwen4ExpPlainLongCtxStack.qualified(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [Self.master: "off"]))
    }

    @Test func explicitWideBlocksAcceptsOnlyTheParentValues() {
        for (raw, expected) in [
            ("8", 8), (" 16 ", 16), ("32", 32), ("7", nil), ("33", nil), ("8.0", nil),
            ("", nil), ("on", nil),
        ] as [(String, Int?)] {
            let environment = [Self.wide: raw]
            #expect(
                Qwen4ExpPlainLongCtxStack.explicitWideBlocks(environment: environment)
                    == expected, "\(raw)")
        }
        #expect(Qwen4ExpPlainLongCtxStack.explicitWideBlocks(environment: [:]) == nil)
    }

    @Test func wideBlocksExplicitWinsElseStackForPlainWidthOneOnUltra() {
        let on = [Self.master: "1"]
        #expect(
            Qwen4ExpPlainLongCtxStack.wideBlocks(
                modelType: "qwen4_moe", v2: true, queryTokens: 1, gpu: Self.ultra,
                environment: on) == 8)
        #expect(
            Qwen4ExpPlainLongCtxStack.wideBlocks(
                modelType: "qwen4_moe_text", v2: true, queryTokens: 1, gpu: Self.ultra,
                environment: on) == 8)
        for model in ["qwen3_moe", "qwen4_moe_mtp", ""] {
            #expect(
                Qwen4ExpPlainLongCtxStack.wideBlocks(
                    modelType: model, v2: true, queryTokens: 1, gpu: Self.ultra,
                    environment: on) == 32, "\(model)")
        }
        for explicit in [8, 16, 32] {
            let environment = [Self.master: "1", Self.wide: "\(explicit)"]
            #expect(
                Qwen4ExpPlainLongCtxStack.wideBlocks(
                    modelType: "qwen4_moe", v2: true, queryTokens: 1, gpu: Self.ultra,
                    environment: environment) == explicit)
            #expect(
                Qwen4ExpPlainLongCtxStack.wideBlocks(
                    modelType: "qwen4_moe", v2: true, queryTokens: 1, gpu: "Apple M5 Max",
                    environment: environment) == explicit)
        }
        #expect(
            Qwen4ExpPlainLongCtxStack.wideBlocks(
                modelType: "qwen4_moe", v2: true, queryTokens: 1, gpu: Self.ultra,
                environment: [Self.master: "1", Self.wide: "7"]) == 8)
        for queryTokens in 2 ... 8 {
            #expect(
                Qwen4ExpPlainLongCtxStack.wideBlocks(
                    modelType: "qwen4_moe", v2: true, queryTokens: queryTokens, gpu: Self.ultra,
                    environment: on)
                    == 32, "MTP verify width \(queryTokens)")
        }
        #expect(
            Qwen4ExpPlainLongCtxStack.wideBlocks(
                modelType: "qwen4_moe", v2: false, queryTokens: 1, gpu: Self.ultra,
                environment: on) == 32)
        for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", ""] {
            #expect(
                Qwen4ExpPlainLongCtxStack.wideBlocks(
                    modelType: "qwen4_moe", v2: true, queryTokens: 1, gpu: gpu, environment: on)
                    == 32, "\(gpu)")
        }
        #expect(
            Qwen4ExpPlainLongCtxStack.wideBlocks(
                modelType: "qwen4_moe", v2: true, queryTokens: 1, gpu: Self.ultra,
                environment: [:]) == 32)
    }

    @Test func decodeSelectorWideBlocksKeepsExplicitAndDefaultsTo32() {
        #expect(Qwen4ExpDecodeSelector.wideBlocks(environment: [:]) == 32)
        #expect(Qwen4ExpDecodeSelector.wideBlocks(environment: [Self.wide: "16"]) == 16)
        #expect(
            Qwen4ExpDecodeSelector.wideBlocks(
                environment: [Self.master: "1", Self.wide: "16"], plainStack: true,
                modelType: "qwen4_moe") == 16)
        #expect(
            Qwen4ExpDecodeSelector.wideBlocks(
                environment: [Self.master: "1"], plainStack: true,
                modelType: "qwen4_moe_mtp") == 32)
        #expect(Qwen4ExpDecodeSelector.wideBlocks(environment: [Self.master: "1"]) == 32)
    }

    @Test func topKPartitionCapIsScopeAndStackGated() {
        let on = [Self.master: "1"]
        for value in 1 ... 32 {
            let environment = [Self.master: "1", Self.partitions: "\(value)"]
            #expect(
                Qwen4ExpPlainLongCtxStack.topKPartitionCap(
                    modelType: "qwen4_moe", gpu: Self.ultra, environment: environment) == value)
        }
        for model in ["qwen4_moe_text"] {
            #expect(
                Qwen4ExpPlainLongCtxStack.topKPartitionCap(
                    modelType: model, gpu: Self.ultra,
                    environment: [Self.master: "1", Self.partitions: "8"]) == 8)
        }
        for model in ["qwen3_moe", "qwen4_moe_mtp", "Qwen4_MoE", ""] {
            #expect(
                Qwen4ExpPlainLongCtxStack.topKPartitionCap(
                    modelType: model, gpu: Self.ultra,
                    environment: [Self.master: "1", Self.partitions: "8"]) == nil, "\(model)")
        }
        for raw in ["0", "33", "-1", "8.0", "", "on"] {
            let environment = [Self.master: "1", Self.partitions: raw]
            #expect(
                Qwen4ExpPlainLongCtxStack.topKPartitionCap(
                    modelType: "qwen4_moe", gpu: Self.ultra, environment: environment) == nil,
                "\(raw)")
        }
        #expect(
            Qwen4ExpPlainLongCtxStack.topKPartitionCap(
                modelType: "qwen4_moe", gpu: "Apple M5 Max",
                environment: [Self.master: "1", Self.partitions: "8"]) == nil)
        #expect(
            Qwen4ExpPlainLongCtxStack.topKPartitionCap(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [Self.partitions: "8"]) == nil)
        #expect(
            Qwen4ExpPlainLongCtxStack.topKPartitionCap(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [Self.master: "0", Self.partitions: "8"]) == nil)
        #expect(
            Qwen4ExpPlainLongCtxStack.topKPartitionCap(
                modelType: "qwen4_moe", gpu: Self.ultra, environment: on) == nil)
    }

    @Test func topKPartitionsHonoursTheExactCap() {
        #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 8_192) == 1)
        #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 8_193) == 5)
        #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 30_001) == 15)
        #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 30_001, maxPartitions: 8) == 8)
        #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 30_001, maxPartitions: 1) == 1)
        #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 30_001, maxPartitions: 32) == 15)
        #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 30_001, maxPartitions: 0) == 1)
    }

    @Test func pooledInPlaceRequiresExplicitOptInAndExactScope() {
        for raw in ["1", " true ", "YES", "On"] {
            #expect(
                Qwen4ExpPooledIndex.pooledInPlaceEnabled(
                    environment: [Qwen4ExpPooledIndex.pooledInPlaceFlag: raw]))
            #expect(
                Qwen4ExpPooledIndex.pooledInPlaceApplies(
                    modelType: "qwen4_moe", gpu: Self.ultra, enabled: true))
            #expect(
                Qwen4ExpPooledIndex.pooledInPlaceApplies(
                    modelType: "qwen4_moe_text", gpu: Self.ultra, enabled: true))
        }
        for raw in ["", "0", "false", "no", "off", "2"] {
            #expect(
                !Qwen4ExpPooledIndex.pooledInPlaceEnabled(
                    environment: [
                        Self.master: "1", Qwen4ExpPooledIndex.pooledInPlaceFlag: raw,
                    ]), "\(raw)")
        }
        let masterOnly = [Self.master: "1"]
        for model in ["qwen4_moe", "qwen4_moe_text"] {
            #expect(!Qwen4ExpPooledIndex.pooledInPlaceEnabled(environment: masterOnly))
            #expect(
                !Qwen4ExpPooledIndex.pooledInPlaceApplies(
                    modelType: model, gpu: Self.ultra,
                    enabled: Qwen4ExpPooledIndex.pooledInPlaceEnabled(environment: masterOnly)),
                "\(model)")
        }
        for model in ["qwen3_moe", "qwen4_moe_mtp", "Qwen4_MoE", ""] {
            #expect(
                !Qwen4ExpPooledIndex.pooledInPlaceApplies(
                    modelType: model, gpu: Self.ultra, enabled: true), "\(model)")
        }
        for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max"] {
            #expect(
                Qwen4ExpPooledIndex.pooledInPlaceApplies(
                    modelType: "qwen4_moe_text", gpu: gpu, enabled: true), "\(gpu)")
        }
        for gpu in ["Apple M4", ""] {
            #expect(
                !Qwen4ExpPooledIndex.pooledInPlaceApplies(
                    modelType: "qwen4_moe", gpu: gpu, enabled: true), "\(gpu)")
        }
    }

    @Test func decodeCommandBufferOperationsStackQualificationAndExplicitPrecedence() {
        let single = Qwen4ExpDecodeCommandBuffers.plainSingleCBKey
        let decode = Qwen4ExpDecodeCommandBuffers.decodeKey
        #expect(Qwen4ExpDecodeCommandBuffers.decodeOperations(environment: [:]) == 400)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [Self.master: "1"], modelQualified: true) == 100_000)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [Self.master: "1"], modelQualified: false) == 400)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [Self.master: "0"], modelQualified: true) == 400)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [single: "0"], modelQualified: true) == 400)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [Self.master: "1", single: "1"], modelQualified: true) == 100_000)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [Self.master: "1", single: "0"], modelQualified: true) == 400)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [Self.master: "1", single: "off"], modelQualified: true) == 400)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [single: "1", decode: "50"], modelQualified: true) == 50)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [Self.master: "1", decode: "0"], modelQualified: true) == nil)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [Self.master: "1", decode: "50"], modelQualified: true) == 50)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [single: "1"], modelQualified: true) == 100_000)
    }

    @Test func plainSingleCBForModelExplicitWinsElseStackScope() {
        let single = Qwen4ExpLayerSubmission.plainSingleCBFlag
        let on = [Self.master: "1"]
        #expect(
            Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe", gpu: Self.ultra, environment: on))
        #expect(
            Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe_text", gpu: Self.ultra, environment: on))
        #expect(
            !Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen3_moe", gpu: Self.ultra, environment: on))
        #expect(
            !Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe", gpu: "Apple M5 Max", environment: on))
        #expect(
            !Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe", gpu: Self.ultra, environment: [:]))
        #expect(
            Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe", gpu: Self.ultra,
                environment: [Self.master: "1", single: "1"]))
        #expect(
            !Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe", gpu: Self.ultra,
                environment: [Self.master: "1", single: "0"]))
        #expect(
            !Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe", gpu: Self.ultra,
                environment: [Self.master: "1", single: "off"]))
        #expect(
            Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe", gpu: "Apple M5 Max", environment: [single: "on"]))
    }

    @Test func wideSparseSelectExplicitWinsElseStackScope() {
        let wideKey = Qwen4ExpWideSelect.environmentKey
        let selector = Qwen4ExpDecodeSelector.environmentKey
        let on = [Self.master: "1"]
        #expect(
            Qwen4ExpWideSelect.applies(modelType: "qwen4_moe", gpu: Self.ultra, environment: on))
        #expect(
            Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe_text", gpu: Self.ultra, environment: on))
        #expect(
            !Qwen4ExpWideSelect.applies(
                modelType: "qwen3_moe", gpu: Self.ultra, environment: on))
        #expect(
            !Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: on))
        #expect(
            !Qwen4ExpWideSelect.applies(modelType: "qwen4_moe", gpu: Self.ultra, environment: [:]))
        #expect(
            !Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [selector: "0", Self.master: "1"]))
        #expect(
            Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: [wideKey: "on"]))
        #expect(
            !Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [wideKey: "0", Self.master: "1"]))
        #expect(
            !Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [wideKey: "off", Self.master: "1"]))
        #expect(
            !Qwen4ExpWideSelect.applies(
                modelType: nil, gpu: Self.ultra, environment: on))
        #expect(
            Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [wideKey: "", Self.master: "1"]))
        #expect(
            Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe_text", gpu: Self.ultra,
                environment: [wideKey: " ", Self.master: "1"]))
        #expect(
            Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [wideKey: "\t\n", Self.master: "1"]))
        #expect(
            !Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [wideKey: " 0 ", Self.master: "1"]))
        #expect(
            !Qwen4ExpWideSelect.applies(
                modelType: "qwen4_moe", gpu: "Apple M5 Max",
                environment: [wideKey: "", Self.master: "1"]))
    }
}
