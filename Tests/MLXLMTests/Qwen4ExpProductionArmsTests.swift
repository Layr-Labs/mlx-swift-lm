import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// W16-02 production-gated arms: exact reviewed values, qualified
/// `qwen4_moe`/`qwen4_moe_text` on Apple M5 Ultra only, default OFF and parent
/// path for every other model/chip/value.
@Suite("Qwen4 production-gated arms")
struct Qwen4ExpProductionArmsTests {
    typealias Arms = Qwen4ExpProductionArms
    static let ultra = "Apple M5 Ultra"

    @Test func policyKeysAndDefaultOff() {
        #expect(Arms.cohortDepthKey == "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH")
        #expect(Arms.cohortRowsKey == "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS")
        #expect(Arms.sparseVerifyKey == "DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH")
        #expect(Arms.sparseSelectWideKey == "DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE")
        #expect(Arms.headpackScoreKey == "DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE")
        #expect(Arms.pooledOverlayKey == "DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY")
        #expect(Arms.sb20DecodeKey == "DARKBLOOM_QWEN4_DECODE_MOE_SB20")
        #expect(Arms.qsaGQA8DepadKey == "DARKBLOOM_QWEN4_QSA_GQA8_DEPAD")
        #expect(Arms.managedKeys == Set([
            Arms.cohortDepthKey, Arms.sparseVerifyKey, Arms.sparseSelectWideKey,
            Arms.headpackScoreKey, Arms.pooledOverlayKey, Arms.sb20DecodeKey,
            Arms.qsaGQA8DepadKey,
        ]))
        #expect(Arms.managedKeys.count == 7)
        #expect(Arms.qualifiedModelTypes == Set(["qwen4_moe", "qwen4_moe_text"]))
        #expect(Arms.qualifiedGPU == "Apple M5 Ultra")
        #expect(Arms.qualifiedArchitecture == "applegpu_g17d")
        #expect(!Arms.sb20DecodeActive(environment: [:], modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(!Arms.cohortDepthOneActive(environment: [:], modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(!Arms.sparseVerifyBatchActive(environment: [:], modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(!Arms.sparseSelectWideActive(environment: [:], modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(!Arms.w12eOverlayActive(environment: [:], modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(!Arms.qsaGQA8DepadActive(
            environment: [:], modelType: "qwen4_moe", gpu: Self.ultra,
            architecture: "applegpu_g17d"))
        #expect(Arms.headpackVariant(environment: [:], gpu: Self.ultra) == nil)
        #expect(Arms.forwarding(from: [:]).isEmpty)
    }

    @Test func reviewedValuesAreExactAndParentPathForEverythingElse() {
        let depthEnv = [Arms.cohortRowsKey: "5", Arms.cohortDepthKey: "1"]
        #expect(Arms.cohortDepthOneActive(environment: depthEnv, modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(Arms.cohortDepthOneActive(
            environment: [Arms.cohortRowsKey: "5", Arms.cohortDepthKey: " 1 "],
            modelType: "qwen4_moe", gpu: Self.ultra))
        for raw in ["0", "off", "2", "true", "bogus", ""] {
            #expect(
                !Arms.cohortDepthOneActive(
                    environment: [Arms.cohortRowsKey: "5", Arms.cohortDepthKey: raw],
                    modelType: "qwen4_moe", gpu: Self.ultra), "\(raw)")
        }
        for rows in ["4", " 5 ", "05", "0", ""] {
            #expect(
                !Arms.cohortDepthOneActive(
                    environment: [Arms.cohortRowsKey: rows, Arms.cohortDepthKey: "1"],
                    modelType: "qwen4_moe", gpu: Self.ultra), "\(rows)")
        }
        #expect(!Arms.cohortDepthOneActive(
            environment: [Arms.cohortDepthKey: "1"], modelType: "qwen4_moe", gpu: Self.ultra))

        let verifyEnv = [Arms.sparseVerifyKey: "1"]
        #expect(Arms.sparseVerifyBatchActive(environment: verifyEnv, modelType: "qwen4_moe", gpu: Self.ultra))
        for raw in ["0", "off", "2", "true", "on", "bogus", ""] {
            #expect(
                !Arms.sparseVerifyBatchActive(
                    environment: [Arms.sparseVerifyKey: raw],
                    modelType: "qwen4_moe", gpu: Self.ultra), "\(raw)")
        }
        let wideEnv = [Arms.sparseSelectWideKey: "1"]
        #expect(Arms.sparseSelectWideActive(environment: wideEnv, modelType: "qwen4_moe", gpu: Self.ultra))
        for raw in ["0", "off", "2", "true", "on", "bogus", ""] {
            #expect(
                !Arms.sparseSelectWideActive(
                    environment: [Arms.sparseSelectWideKey: raw],
                    modelType: "qwen4_moe", gpu: Self.ultra), "\(raw)")
        }
        let sb20Env = [Arms.sb20DecodeKey: "1"]
        #expect(Arms.sb20DecodeActive(environment: sb20Env, modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(Arms.sb20DecodeActive(
            environment: [Arms.sb20DecodeKey: " 1 "], modelType: "qwen4_moe_text", gpu: Self.ultra))
        for raw in ["0", "off", "2", "true", "on", "race", "force", "bogus", ""] {
            #expect(
                !Arms.sb20DecodeActive(
                    environment: [Arms.sb20DecodeKey: raw],
                    modelType: "qwen4_moe", gpu: Self.ultra), "\(raw)")
            #expect(
                !Arms.sb20DecodeActive(
                    environment: ["DARKBLOOM_QWEN4_MOE_SB20": raw],
                    modelType: "qwen4_moe", gpu: Self.ultra), "legacy \(raw)")
        }
        #expect(Arms.headpackVariant(environment: [Arms.headpackScoreKey: "32"], gpu: Self.ultra) == 32)
        #expect(Arms.headpackVariant(
            environment: [Arms.headpackScoreKey: "32"], modelType: "qwen4_moe", gpu: Self.ultra) == 32)
        #expect(Arms.headpackVariant(
            environment: [Arms.headpackScoreKey: "32"], modelType: "qwen4_moe_text", gpu: Self.ultra) == 32)
        #expect(Arms.headpackVariant(environment: [Arms.headpackScoreKey: " 64 "], gpu: Self.ultra) == 64)
        for raw in ["0", "off", "1", "true", "yes", "on", "16", "128", "bogus", ""] {
            #expect(Arms.headpackVariant(environment: [Arms.headpackScoreKey: raw], gpu: Self.ultra) == nil, "\(raw)")
        }
        let depadEnv = [Arms.qsaGQA8DepadKey: "1"]
        #expect(Arms.qsaGQA8DepadActive(
            environment: depadEnv, modelType: "qwen4_moe", gpu: Self.ultra,
            architecture: "applegpu_g17d"))
        #expect(Arms.qsaGQA8DepadActive(
            environment: [Arms.qsaGQA8DepadKey: " 1 "], modelType: "qwen4_moe_text",
            gpu: Self.ultra, architecture: "applegpu_g17d"))
        for raw in ["0", "off", "true", "yes", "on", "2", "bogus", ""] {
            #expect(!Arms.qsaGQA8DepadActive(
                environment: [Arms.qsaGQA8DepadKey: raw], modelType: "qwen4_moe",
                gpu: Self.ultra, architecture: "applegpu_g17d"), "\(raw)")
        }
        for (gpu, architecture) in [
            ("Apple M5 Max", "applegpu_g17s"), ("Apple M5 Pro", "applegpu_g17s"),
            ("Apple M5 Ultra", "applegpu_g17s"), ("Apple M5 Ultra", ""),
            ("", "applegpu_g17d"),
        ] {
            #expect(!Arms.qsaGQA8DepadActive(
                environment: depadEnv, modelType: "qwen4_moe", gpu: gpu,
                architecture: architecture), "\(gpu)/\(architecture)")
        }
        #expect(Arms.headpackVariant(environment: ["W7F_SCORE_HEADPACK4_64": "1"], gpu: Self.ultra) == nil)

        let overlayPair = [Arms.headpackScoreKey: "32", Arms.pooledOverlayKey: "1"]
        #expect(Arms.w12eOverlayActive(environment: overlayPair, modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(Arms.w12eOverlayActive(environment: overlayPair, modelType: "qwen4_moe_text", gpu: Self.ultra))
        for env in [
            [Arms.headpackScoreKey: "64", Arms.pooledOverlayKey: "1"],
            [Arms.headpackScoreKey: "32"],
            [Arms.pooledOverlayKey: "1"],
            [Arms.headpackScoreKey: "32", Arms.pooledOverlayKey: "0"],
            [Arms.headpackScoreKey: "32", Arms.pooledOverlayKey: "off"],
            [Arms.headpackScoreKey: "32", Arms.pooledOverlayKey: "true"],
            [Arms.headpackScoreKey: "1", Arms.pooledOverlayKey: "1"],
            ["W7F_POOLED_OVERLAY": "1"],
            [Arms.headpackScoreKey: "32", "W7F_POOLED_OVERLAY": "1"],
        ] {
            #expect(!Arms.w12eOverlayActive(environment: env, modelType: "qwen4_moe", gpu: Self.ultra), "\(env)")
        }
    }

    @Test func exactModelAndChipScope() {
        let env: [String: String] = [
            Arms.cohortRowsKey: "5", Arms.cohortDepthKey: "1", Arms.sparseVerifyKey: "1",
            Arms.sparseSelectWideKey: "1", Arms.headpackScoreKey: "32",
            Arms.pooledOverlayKey: "1", Arms.sb20DecodeKey: "1", Arms.qsaGQA8DepadKey: "1",
        ]
        for modelType in ["qwen4_moe_mtp", "qwen4_exp", "qwen4_exp_text", "qwen3_moe", "Qwen4_MoE", ""] {
            #expect(!Arms.cohortDepthOneActive(environment: env, modelType: modelType, gpu: Self.ultra))
            #expect(!Arms.sparseVerifyBatchActive(environment: env, modelType: modelType, gpu: Self.ultra))
            #expect(!Arms.sparseSelectWideActive(environment: env, modelType: modelType, gpu: Self.ultra))
            #expect(!Arms.w12eOverlayActive(environment: env, modelType: modelType, gpu: Self.ultra))
            #expect(!Arms.sb20DecodeActive(environment: env, modelType: modelType, gpu: Self.ultra))
            #expect(!Arms.qsaGQA8DepadActive(
                environment: env, modelType: modelType, gpu: Self.ultra,
                architecture: "applegpu_g17d"))
            #expect(Arms.headpackVariant(
                environment: env, modelType: modelType, gpu: Self.ultra) == nil)
        }
        #expect(!Arms.cohortDepthOneActive(environment: env, modelType: nil, gpu: Self.ultra))
        #expect(!Arms.sparseVerifyBatchActive(environment: env, modelType: nil, gpu: Self.ultra))
        #expect(!Arms.sparseSelectWideActive(environment: env, modelType: nil, gpu: Self.ultra))
        #expect(!Arms.w12eOverlayActive(environment: env, modelType: nil, gpu: Self.ultra))
        #expect(!Arms.sb20DecodeActive(environment: env, modelType: nil, gpu: Self.ultra))
        #expect(!Arms.qsaGQA8DepadActive(
            environment: env, modelType: nil, gpu: Self.ultra, architecture: "applegpu_g17d"))
        for gpu in ["Apple M5 Max", "Apple M5 Pro", "Apple M5", "applegpu_g17d", ""] {
            #expect(!Arms.cohortDepthOneActive(environment: env, modelType: "qwen4_moe", gpu: gpu), "\(gpu)")
            #expect(!Arms.sparseVerifyBatchActive(environment: env, modelType: "qwen4_moe", gpu: gpu), "\(gpu)")
            #expect(!Arms.sparseSelectWideActive(environment: env, modelType: "qwen4_moe", gpu: gpu), "\(gpu)")
            #expect(!Arms.w12eOverlayActive(environment: env, modelType: "qwen4_moe", gpu: gpu), "\(gpu)")
            #expect(!Arms.sb20DecodeActive(environment: env, modelType: "qwen4_moe", gpu: gpu), "\(gpu)")
            #expect(!Arms.qsaGQA8DepadActive(
                environment: env, modelType: "qwen4_moe", gpu: gpu,
                architecture: "applegpu_g17d"), "\(gpu)")
            #expect(Arms.headpackVariant(environment: env, modelType: "qwen4_moe", gpu: gpu) == nil, "\(gpu)")
        }
        #expect(Arms.sb20DecodeActive(
            environment: env, modelType: "qwen4_moe", gpu: Self.ultra))
        #expect(Arms.sb20DecodeActive(
            environment: env, modelType: "qwen4_moe_text", gpu: Self.ultra))
    }

    @Test func forwardingIdentityAndProfilePolicy() {
        let onEnv: [String: String] = [
            Arms.cohortDepthKey: "1", Arms.sparseVerifyKey: "1", Arms.sparseSelectWideKey: "1",
            Arms.headpackScoreKey: "32", Arms.pooledOverlayKey: "1", Arms.sb20DecodeKey: "1",
            Arms.qsaGQA8DepadKey: "1",
        ]
        let forwarded = Arms.forwarding(from: onEnv)
        #expect(forwarded == onEnv)
        let offEnv: [String: String] = [
            Arms.cohortDepthKey: "off", Arms.sparseVerifyKey: " FALSE ",
            Arms.sparseSelectWideKey: "0", Arms.headpackScoreKey: "no",
            Arms.pooledOverlayKey: "OFF", Arms.sb20DecodeKey: " 0 ",
            Arms.qsaGQA8DepadKey: " false ",
        ]
        let offForwarded = Arms.forwarding(from: offEnv)
        for key in Arms.managedKeys {
            #expect(offForwarded[key] == "0", "\(key)")
            #expect(Arms.keepsServingProfile(key: key, raw: offEnv[key]) == true, "\(key)")
            #expect(Arms.cacheIdentityValue(key: key, raw: offEnv[key]) == nil, "\(key)")
        }
        #expect(Arms.keepsServingProfile(key: "DARKBLOOM_QWEN4_FOO", raw: "1") == nil)
        #expect(Arms.cacheIdentityValue(key: "DARKBLOOM_QWEN4_FOO", raw: "1") == "1")
        for key in Arms.managedKeys {
            let raw = key == Arms.headpackScoreKey ? "64" : "1"
            #expect(Arms.keepsServingProfile(key: key, raw: raw) == false, "\(key)")
            #expect(Arms.cacheIdentityValue(key: key, raw: raw) == raw, "\(key)")
            #expect(Arms.forwarding(from: [key: raw])[key] == raw, "\(key)")
        }
        let weird: [String: String] = [
            Arms.cohortDepthKey: "2", Arms.sparseVerifyKey: "true",
            Arms.sparseSelectWideKey: "bogus", Arms.headpackScoreKey: "true",
            Arms.pooledOverlayKey: "on", Arms.sb20DecodeKey: "true",
            Arms.qsaGQA8DepadKey: "true",
        ]
        #expect(Arms.forwarding(from: weird).isEmpty)
        for (key, raw) in weird {
            #expect(Arms.cacheIdentityValue(key: key, raw: raw) == nil, "\(key)")
            #expect(Arms.keepsServingProfile(key: key, raw: raw) == true, "\(key)")
        }
    }

    @Test func productionGatesWireOnlyReviewedScope() {
        let env: [String: String] = [
            Arms.cohortRowsKey: "5", Arms.cohortDepthKey: "1",
            Arms.sparseVerifyKey: "1", Arms.sparseSelectWideKey: "1",
            Arms.sb20DecodeKey: "1",
        ]
        #expect(Qwen4ExpProductionGates.cohortDepthOneActive(
            modelType: "qwen4_moe", environment: env, gpu: Self.ultra))
        #expect(Qwen4ExpProductionGates.sparseVerifyBatchActive(
            modelType: "qwen4_moe", environment: env, gpu: Self.ultra))
        #expect(Qwen4ExpProductionGates.sparseSelectWideActive(
            modelType: "qwen4_moe", environment: env, gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.cohortDepthOneActive(
            modelType: "qwen4_moe", environment: [:], gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.sparseVerifyBatchActive(
            modelType: "qwen4_moe", environment: [:], gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.sparseSelectWideActive(
            modelType: "qwen4_moe", environment: [:], gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.sparseSelectWideActive(
            modelType: "qwen4_moe", environment: [Arms.sparseSelectWideKey: "true"], gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.sparseSelectWideActive(
            modelType: "qwen4_moe", environment: env, gpu: "Apple M5 Max"))
        #expect(!Qwen4ExpProductionGates.sparseSelectWideActive(
            modelType: "qwen4_exp", environment: env, gpu: Self.ultra))
        #expect(Qwen4ExpProductionGates.sb20DecodeActive(
            modelType: "qwen4_moe", environment: env, gpu: Self.ultra))
        #expect(Qwen4ExpProductionGates.sb20DecodeActive(
            modelType: "qwen4_moe_text", environment: env, gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.sb20DecodeActive(
            modelType: "qwen4_moe", environment: [:], gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.sb20DecodeActive(
            modelType: "qwen4_moe", environment: [Arms.sb20DecodeKey: "race"], gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.sb20DecodeActive(
            modelType: "qwen4_moe", environment: env, gpu: "Apple M5 Max"))
        #expect(!Qwen4ExpProductionGates.sb20DecodeActive(
            modelType: "qwen4_exp", environment: env, gpu: Self.ultra))
        #expect(Qwen4ExpSB20Interleaved.decodeKey == Arms.sb20DecodeKey)
        #expect(Qwen4ExpSB20Interleaved.reviewedDecodeActive(
            modelType: "qwen4_moe", environment: env, gpu: Self.ultra))
        #expect(!Qwen4ExpSB20Interleaved.reviewedDecodeActive(
            modelType: "qwen4_moe", environment: [:], gpu: Self.ultra))
        #expect(!Qwen4ExpSB20Interleaved.reviewedDecodeActive(
            modelType: "qwen4_moe", environment: env, gpu: "Apple M5 Max"))
        #expect(!Qwen4ExpSB20Interleaved.reviewedDecodeActive(
            modelType: nil, environment: env, gpu: Self.ultra))
        #expect(Qwen4ExpProductionGates.headpackVariant(
            environment: [Arms.headpackScoreKey: "32"], gpu: Self.ultra) == 32)
        #expect(Qwen4ExpProductionGates.headpackVariant(
            environment: [Arms.headpackScoreKey: "true"], gpu: Self.ultra) == nil)
        #expect(Qwen4ExpProductionGates.headpackVariant(
            environment: [Arms.headpackScoreKey: "32"], gpu: "Apple M5 Max") == nil)
        let overlayPair = [Arms.headpackScoreKey: "32", Arms.pooledOverlayKey: "1"]
        #expect(Qwen4ExpProductionGates.w12eOverlayActive(
            modelType: "qwen4_moe", environment: overlayPair, gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.w12eOverlayActive(
            modelType: nil, environment: overlayPair, gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.w12eOverlayActive(
            modelType: "qwen4_moe", environment: [Arms.headpackScoreKey: "32"], gpu: Self.ultra))
        #expect(!Qwen4ExpProductionGates.w12eOverlayActive(
            modelType: "qwen4_moe", environment: overlayPair, gpu: "Apple M5 Max"))
        let depadEnv = [Arms.qsaGQA8DepadKey: "1"]
        #expect(Qwen4ExpProductionGates.qsaGQA8DepadActive(
            modelType: "qwen4_moe", environment: depadEnv, gpu: Self.ultra,
            architecture: "applegpu_g17d"))
        #expect(Qwen4ExpProductionGates.qsaGQA8DepadActive(
            modelType: "qwen4_moe_text", environment: depadEnv, gpu: Self.ultra,
            architecture: "applegpu_g17d"))
        #expect(!Qwen4ExpProductionGates.qsaGQA8DepadActive(
            modelType: nil, environment: depadEnv, gpu: Self.ultra,
            architecture: "applegpu_g17d"))
        #expect(!Qwen4ExpProductionGates.qsaGQA8DepadActive(
            modelType: "qwen4_exp", environment: depadEnv, gpu: Self.ultra,
            architecture: "applegpu_g17d"))
        #expect(!Qwen4ExpProductionGates.qsaGQA8DepadActive(
            modelType: "qwen4_moe", environment: depadEnv, gpu: "Apple M5 Max",
            architecture: "applegpu_g17s"))
        #expect(!Qwen4ExpProductionGates.qsaGQA8DepadActive(
            modelType: "qwen4_moe", environment: depadEnv, gpu: Self.ultra,
            architecture: "applegpu_g17s"))
        #expect(!Qwen4ExpProductionGates.qsaGQA8DepadActive(
            modelType: "qwen4_moe", environment: [:], gpu: Self.ultra,
            architecture: "applegpu_g17d"))
    }

    @Test func wideProductionAppliesHonoursReviewedGateAndTestOverride() {
        #expect(!Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe", gpu: Self.ultra, environment: [:]))
        #expect(Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe", gpu: Self.ultra,
            environment: [Arms.sparseSelectWideKey: "1"]))
        #expect(Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe_text", gpu: Self.ultra,
            environment: [Arms.sparseSelectWideKey: "1"]))
        #expect(!Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe", gpu: Self.ultra,
            environment: [Arms.sparseSelectWideKey: "true"]))
        #expect(!Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe", gpu: "Apple M5 Max",
            environment: [Arms.sparseSelectWideKey: "1"]))
        #expect(!Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe_mtp", gpu: Self.ultra,
            environment: [Arms.sparseSelectWideKey: "1"]))
        let stack = "DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK"
        for modelType in ["qwen4_moe", "qwen4_moe_text"] {
            #expect(Qwen4ExpWideSelect.productionApplies(
                modelType: modelType, gpu: Self.ultra, environment: [stack: "1"]))
            for raw in ["", " ", "\t\n", "true", "on", "bogus", " 2 "] {
                #expect(Qwen4ExpWideSelect.productionApplies(
                    modelType: modelType, gpu: Self.ultra,
                    environment: [stack: "1", Arms.sparseSelectWideKey: raw]),
                    "\(modelType)=\(raw)")
            }
            for raw in ["0", "off", "false", "no", " OFF "] {
                #expect(!Qwen4ExpWideSelect.productionApplies(
                    modelType: modelType, gpu: Self.ultra,
                    environment: [stack: "1", Arms.sparseSelectWideKey: raw]),
                    "\(modelType)=\(raw)")
            }
            #expect(Qwen4ExpWideSelect.productionApplies(
                modelType: modelType, gpu: Self.ultra,
                environment: [stack: "1", Arms.sparseSelectWideKey: " 1 "]))
        }
        #expect(!Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe", gpu: Self.ultra,
            environment: [stack: "0"]))
        #expect(!Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: [stack: "1"]))
        for modelType in ["qwen4_moe_mtp", "qwen4_exp", "qwen4_exp_text", "qwen3_moe", ""] {
            #expect(!Qwen4ExpWideSelect.productionApplies(
                modelType: modelType, gpu: Self.ultra, environment: [stack: "1"]),
                "\(modelType)")
        }
        #expect(!Qwen4ExpWideSelect.productionApplies(
            modelType: nil, gpu: Self.ultra, environment: [stack: "1"]))
        #expect(Qwen4ExpWideSelect.productionApplies(
            modelType: "qwen4_moe", gpu: Self.ultra,
            environment: [stack: "0", Arms.sparseSelectWideKey: "1"]))
        Qwen4ExpWideSelect.$enabledOverride.withValue(true) {
            #expect(Qwen4ExpWideSelect.productionApplies(
                modelType: "qwen4_moe", gpu: Self.ultra, environment: [:]))
        }
        Qwen4ExpWideSelect.$enabledOverride.withValue(false) {
            #expect(!Qwen4ExpWideSelect.productionApplies(
                modelType: "qwen4_moe", gpu: Self.ultra,
                environment: [Arms.sparseSelectWideKey: "1"]))
        }
    }
}
