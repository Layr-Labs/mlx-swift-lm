import Foundation
import Testing

@testable import MLXLLM

extension UnitTests {
    @Suite
    struct FamilyInferenceTuningTests {
        @Test func sharedParsersKeepParentDefaultsAndRejectOffValues() {
            #expect(FamilyInferenceTuning.commandBufferOperations(nil, parent: 100) == 100)
            #expect(FamilyInferenceTuning.commandBufferOperations(nil, parent: nil) == nil)
            #expect(FamilyInferenceTuning.commandBufferOperations(" 400 ", parent: 100) == 400)
            #expect(FamilyInferenceTuning.commandBufferOperations("7", parent: nil) == 7)
            #expect(FamilyInferenceTuning.commandBufferOperations("0", parent: 100) == 100)
            #expect(FamilyInferenceTuning.commandBufferOperations("-5", parent: 100) == 100)
            #expect(FamilyInferenceTuning.commandBufferOperations("-5", parent: nil) == nil)
            #expect(FamilyInferenceTuning.commandBufferOperations("lots", parent: 100) == 100)
            #expect(FamilyInferenceTuning.commandBufferOperations("lots", parent: nil) == nil)

            #expect(FamilyInferenceTuning.positiveInteger(nil) == nil)
            #expect(FamilyInferenceTuning.positiveInteger("0") == nil)
            #expect(FamilyInferenceTuning.positiveInteger("-1") == nil)
            #expect(FamilyInferenceTuning.positiveInteger("draft") == nil)
            #expect(FamilyInferenceTuning.positiveInteger(" 3 ") == 3)

            for value in [nil, "", "0", "2", "false", "no", "off", "maybe"] as [String?] {
                #expect(!FamilyInferenceTuning.isEnabled(value))
            }
            for value in ["1", "true", "YES", " on "] {
                #expect(FamilyInferenceTuning.isEnabled(value))
            }
        }

        @Test func glm5NextCommandBufferSwitchesDefaultToTheParentLimits() {
            #expect(
                GLM5NextDecodeCommandBuffers.decodeOperationsKey
                    == "DARKBLOOM_GLM5NEXT_DECODE_CB_OPS")
            #expect(
                GLM5NextDecodeCommandBuffers.speculativeOperationsKey
                    == "DARKBLOOM_GLM5NEXT_MTP_CB_OPS")
            #expect(GLM5NextDecodeCommandBuffers.parentOperations == 100)
            #expect(GLM5NextDecodeCommandBuffers.resolvedDecodeOperations(environment: [:]) == 100)
            #expect(
                GLM5NextDecodeCommandBuffers.resolvedSpeculativeOperations(environment: [:]) == 100)
            #expect(
                GLM5NextDecodeCommandBuffers.resolvedDecodeOperations(environment: [
                    GLM5NextDecodeCommandBuffers.decodeOperationsKey: "400"
                ]) == 400)
            #expect(
                GLM5NextDecodeCommandBuffers.resolvedDecodeOperations(environment: [
                    GLM5NextDecodeCommandBuffers.decodeOperationsKey: "0"
                ]) == 100)
            #expect(
                GLM5NextDecodeCommandBuffers.resolvedSpeculativeOperations(environment: [
                    GLM5NextDecodeCommandBuffers.speculativeOperationsKey: "250"
                ]) == 250)
            #expect(
                GLM5NextDecodeCommandBuffers.resolvedSpeculativeOperations(environment: [
                    GLM5NextDecodeCommandBuffers.speculativeOperationsKey: "-1"
                ]) == 100)
        }

        @Test func museGlimmerCommandBufferSwitchesKeepTheParentSpeculativePath() {
            #expect(
                MuseGlimmerDecodeCommandBuffers.decodeOperationsKey
                    == "DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS")
            #expect(
                MuseGlimmerDecodeCommandBuffers.speculativeOperationsKey
                    == "DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS")
            #expect(MuseGlimmerDecodeCommandBuffers.parentOperations == 100)
            #expect(
                MuseGlimmerDecodeCommandBuffers.resolvedDecodeOperations(environment: [:]) == 100)
            #expect(
                MuseGlimmerDecodeCommandBuffers.resolvedSpeculativeOperations(environment: [:])
                    == nil)
            #expect(
                MuseGlimmerDecodeCommandBuffers.resolvedDecodeOperations(environment: [
                    MuseGlimmerDecodeCommandBuffers.decodeOperationsKey: "400"
                ]) == 400)
            #expect(
                MuseGlimmerDecodeCommandBuffers.resolvedDecodeOperations(environment: [
                    MuseGlimmerDecodeCommandBuffers.decodeOperationsKey: "0"
                ]) == 100)
            #expect(
                MuseGlimmerDecodeCommandBuffers.resolvedSpeculativeOperations(environment: [
                    MuseGlimmerDecodeCommandBuffers.speculativeOperationsKey: "400"
                ]) == 400)
            #expect(
                MuseGlimmerDecodeCommandBuffers.resolvedSpeculativeOperations(environment: [
                    MuseGlimmerDecodeCommandBuffers.speculativeOperationsKey: "0"
                ]) == nil)
        }

        @Test func mimoCommandBufferSwitchesAreOffUntilSet() {
            #expect(
                MiMoV26DecodeCommandBuffers.decodeOperationsKey
                    == "DARKBLOOM_MIMO_V26_DECODE_CB_OPS")
            #expect(
                MiMoV26DecodeCommandBuffers.speculativeOperationsKey
                    == "DARKBLOOM_MIMO_V26_MTP_CB_OPS")
            #expect(MiMoV26DecodeCommandBuffers.resolvedDecodeOperations(environment: [:]) == nil)
            #expect(
                MiMoV26DecodeCommandBuffers.resolvedSpeculativeOperations(environment: [:]) == nil)
            #expect(
                MiMoV26DecodeCommandBuffers.resolvedDecodeOperations(environment: [
                    MiMoV26DecodeCommandBuffers.decodeOperationsKey: "400"
                ]) == 400)
            #expect(
                MiMoV26DecodeCommandBuffers.resolvedSpeculativeOperations(environment: [
                    MiMoV26DecodeCommandBuffers.speculativeOperationsKey: "100"
                ]) == 100)
            #expect(
                MiMoV26DecodeCommandBuffers.resolvedDecodeOperations(environment: [
                    MiMoV26DecodeCommandBuffers.decodeOperationsKey: "0"
                ]) == nil)
            #expect(
                MiMoV26DecodeCommandBuffers.resolvedSpeculativeOperations(environment: [
                    MiMoV26DecodeCommandBuffers.speculativeOperationsKey: "off"
                ]) == nil)
        }

        @Test func inkling2DraftCapIsOffUntilSet() {
            #expect(
                Inkling2DSparkDrafter.mtpMaxDraftTokensKey == "DARKBLOOM_INKLING2_MTP_MAX_DRAFT")
            #expect(Inkling2DSparkDrafter.resolvedMTPMaxDraftTokens(environment: [:]) == nil)
            #expect(
                Inkling2DSparkDrafter.resolvedMTPMaxDraftTokens(environment: [
                    Inkling2DSparkDrafter.mtpMaxDraftTokensKey: "3"
                ]) == 3)
            #expect(
                Inkling2DSparkDrafter.resolvedMTPMaxDraftTokens(environment: [
                    Inkling2DSparkDrafter.mtpMaxDraftTokensKey: "0"
                ]) == nil)
            #expect(
                Inkling2DSparkDrafter.resolvedMTPMaxDraftTokens(environment: [
                    Inkling2DSparkDrafter.mtpMaxDraftTokensKey: "many"
                ]) == nil)
        }

        @Test func deepseekSinkFlagCacheKeyIsDefaultOff() {
            #expect(
                DeepseekV4Tuning.attentionSinkFlagCacheKey
                    == "DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE")
        }
    }
}
