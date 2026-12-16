// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {

    /// Production rollback switches, bounded intra-request prompt suffix matching,
    /// `<= 24 KB` non-NAX Metal threadgroup ceilings, shortlist bitmap integrity,
    /// and sibling-model fail-closed dynamic-tree gating for PR 4 (DSpark tree
    /// drafting, sibling verification, and post-verify overlap).
    @Suite
    struct Inkling2DSparkTreeAndOverlapSwitchesTests {

        private final class DummySiblingSteppableModel: CBv2SteppableModel, @unchecked Sendable {
            func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                MLXArray.zeros([1, 1, 1], dtype: .float32)
            }
        }

        private final class DummySiblingLimitsProvider: CBv2DecodeCommandBufferLimitsProviding {
            var decodeCommandBufferLimits: GPU.CommandBufferLimits? { nil }
        }

        private final class EmptyPrepared: CBv2MTPPreparedCapture {}

        private final class DummyMTPTarget: CBv2MTPSteppableModel, @unchecked Sendable {
            let mtpCaptureLayers: CBv2MTPCaptureLayers? = .init(full: 0, sliding: 0)
            var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(self) }
            func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                MLXArray.zeros([1, 1, 1], dtype: .float32)
            }
            func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
                -> (logits: MLXArray, lastHidden: MLXArray)
            {
                (
                    MLXArray.zeros([1, 1, 1], dtype: .float32),
                    MLXArray.zeros([1, 1, 1], dtype: .float32)
                )
            }
        }

        private final class DummyDrafter: CBv2MTPDrafter, @unchecked Sendable {
            let targetIdentity: ObjectIdentifier
            var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
            let maxDraftSteps = 4
            let hiddenCaptureLayerIndex = 0
            init(target: AnyObject) { self.targetIdentity = ObjectIdentifier(target) }
            func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
                EmptyPrepared()
            }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
            ) -> (tokens: MLXArray, hidden: MLXArray) {
                (tokens, hidden)
            }
        }

        @Test func rollbackSwitchesParseAndDefaultCleanly() {
            // 1. DARKBLOOM_INKLING2_SIBLING_VERIFY (default ON)
            #expect(
                Inkling2SiblingVerify.parseBoolEnv(
                    "DARKBLOOM_INKLING2_SIBLING_VERIFY", default: true, environment: [:]))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !Inkling2SiblingVerify.parseBoolEnv(
                        "DARKBLOOM_INKLING2_SIBLING_VERIFY", default: true,
                        environment: ["DARKBLOOM_INKLING2_SIBLING_VERIFY": off]),
                    "DARKBLOOM_INKLING2_SIBLING_VERIFY=\(off)")
            }
            for on in ["1", "true", "TRUE", "on", "yes", " 1 ", "\ttrue\n"] {
                #expect(
                    Inkling2SiblingVerify.parseBoolEnv(
                        "DARKBLOOM_INKLING2_SIBLING_VERIFY", default: true,
                        environment: ["DARKBLOOM_INKLING2_SIBLING_VERIFY": on]),
                    "DARKBLOOM_INKLING2_SIBLING_VERIFY=\(on)")
            }
            Inkling2SiblingVerify.withEnabledOverrideForTesting(false) {
                #expect(!Inkling2SiblingVerify.enabled)
                #expect(!Inkling2SiblingVerify.k3Enabled)
                #expect(!Inkling2SiblingVerify.k3Depth1Enabled)
            }

            // 2. DARKBLOOM_INKLING2_ROW_SKIP (default ON)
            #expect(
                Inkling2RowSkip.parseBoolEnv(
                    "DARKBLOOM_INKLING2_ROW_SKIP", default: true, environment: [:]))
            for off in ["0", "false", "off", "no", " 0 ", "\tno\n"] {
                #expect(
                    !Inkling2RowSkip.parseBoolEnv(
                        "DARKBLOOM_INKLING2_ROW_SKIP", default: true,
                        environment: ["DARKBLOOM_INKLING2_ROW_SKIP": off]),
                    "DARKBLOOM_INKLING2_ROW_SKIP=\(off)")
            }
            Inkling2RowSkip.withEnabledOverrideForTesting(false) {
                #expect(!Inkling2RowSkip.enabled)
            }

            // 3. DARKBLOOM_INKLING2_PROMPT_SAM (default ON)
            #expect(CBv2PromptSAM.parseEnabled(nil))
            #expect(CBv2PromptSAM.parseEnabled(""))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\toff\n"] {
                #expect(!CBv2PromptSAM.parseEnabled(off), "DARKBLOOM_INKLING2_PROMPT_SAM=\(off)")
            }
            for on in ["1", "true", "on", "yes", " 1 "] {
                #expect(CBv2PromptSAM.parseEnabled(on), "DARKBLOOM_INKLING2_PROMPT_SAM=\(on)")
            }
            CBv2PromptSAM.withEnabledOverrideForTesting(false) {
                #expect(!CBv2PromptSAM.enabled)
            }

            // 4. DARKBLOOM_INKLING2_DSPARK_SHORTLIST (default ON)
            #expect(Inkling2DSparkShortlist.parseEnabled(nil))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !Inkling2DSparkShortlist.parseEnabled(off),
                    "DARKBLOOM_INKLING2_DSPARK_SHORTLIST=\(off)")
            }
            #expect(Inkling2DSparkShortlist.parseEnabled(" 1 "))
            Inkling2DSparkShortlist.withEnabledOverrideForTesting(false) {
                #expect(!Inkling2DSparkShortlist.enabled)
            }

            // 5. DARKBLOOM_INKLING2_DSPARK_VQ (default ON, parsed via Inkling2DecodeSwitches.envFlag)
            #expect(
                Inkling2DecodeSwitches.envFlag(
                    "DARKBLOOM_INKLING2_DSPARK_VQ", environment: [:]))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\toff\n"] {
                #expect(
                    !Inkling2DecodeSwitches.envFlag(
                        "DARKBLOOM_INKLING2_DSPARK_VQ",
                        environment: ["DARKBLOOM_INKLING2_DSPARK_VQ": off]),
                    "DARKBLOOM_INKLING2_DSPARK_VQ=\(off)")
            }
            Inkling2CertifiedHead.withDsparkVQOverrideForTesting(false) {
                #expect(!Inkling2CertifiedHead.dsparkVQActive)
            }

            // 6. DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP (default ON)
            #expect(CBv2MTPPostVerifyOverlap.parseEnabled(nil))
            #expect(CBv2MTPPostVerifyOverlap.parseEnabled(""))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !CBv2MTPPostVerifyOverlap.parseEnabled(off),
                    "DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP=\(off)")
            }
            #expect(CBv2MTPPostVerifyOverlap.parseEnabled(" 1 "))
            CBv2MTPPostVerifyOverlap.withEnabledOverrideForTesting(false) {
                #expect(!CBv2MTPPostVerifyOverlap.enabled)
            }

            // 7. DARKBLOOM_INKLING2_PREFILL_CB_OPS (canonical PR 1 Inkling2PrefillSwitches:
            // unset/invalid/<=0 -> nil MLX defaults, >0 -> N)
            let prefillCbKey = Inkling2PrefillSwitches.prefillCommandBufferOperationsKey
            #expect(prefillCbKey == "DARKBLOOM_INKLING2_PREFILL_CB_OPS")
            #expect(Inkling2Model.prefillCommandBufferOperationsKey == prefillCbKey)
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(environment: [:]) == nil
            )
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [prefillCbKey: ""]) == nil)
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [prefillCbKey: "abc"]) == nil)
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [prefillCbKey: "0"]) == nil)
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [prefillCbKey: " -1 "]) == nil)
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [prefillCbKey: "256"]) == 256)
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [prefillCbKey: " 800 "]) == 800)
            #expect(
                Inkling2TextModel.prefillCommandBufferLimits?.operations
                    == Inkling2PrefillSwitches.prefillCommandBufferLimits?.operations)
            #expect(
                Inkling2Model.prefillCommandBufferLimits?.operations
                    == Inkling2PrefillSwitches.prefillCommandBufferLimits?.operations)

            // 8. DARKBLOOM_INKLING2_MTP_CB_OPS (unset -> useDefault, <=0 -> mlxDefaults, >0 -> operations)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps(nil) == .useDefault)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps("abc") == .useDefault)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps("0") == .mlxDefaults)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps("-5") == .mlxDefaults)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps(" 128 ") == .operations(128))

            // 9. Untested M5 NAX DSpark MLP & direct-KV SDPA paths default OFF unless opted in.
            #expect(Inkling2DSparkModel.dsparkNaxMlpKey == "DARKBLOOM_INKLING2_DSPARK_NAX_MLP")
            #expect(
                !Inkling2Env.bool(
                    Inkling2DSparkModel.dsparkNaxMlpKey, default: false, environment: [:]))
            #expect(
                Inkling2Env.bool(
                    Inkling2DSparkModel.dsparkNaxMlpKey, default: false,
                    environment: [Inkling2DSparkModel.dsparkNaxMlpKey: "1"]))
            if !Inkling2Env.isSet(Inkling2DSparkModel.dsparkNaxMlpKey) {
                #expect(!Inkling2DSparkModel.dsparkNaxMlpEnabledFromEnvironment)
                #expect(!Inkling2DSparkModel.dsparkNaxMlpActive)
            }
            #expect(Inkling2DSparkModel.sdpaDirectKVKey == "DARKBLOOM_INKLING2_DSPARK_SDPA_DIRECT")
            if !Inkling2Env.isSet(Inkling2DSparkModel.sdpaDirectKVKey) {
                #expect(!Inkling2DSparkModel.sdpaDirectKVEnabled)
            }
        }

        @Test func promptSuffixIndexMatchesRecencyBoundsAndIsolatesRequests() throws {
            // Bounded capacity invariants.
            #expect(CBv2PromptSuffixIndex.maxIndexedTokens == 32_768)
            #expect(CBv2PromptSuffixIndex.maxHashEntries == 32_768)
            #expect(CBv2PromptSuffixStore.maxActiveRequests == 32)

            // 4-gram recency tie-breaking: later occurrence wins over earlier occurrence.
            let idx = CBv2PromptSuffixIndex()
            let seq4 = [
                10, 11, 12, 13, 100, 101, 102,  // earlier 4-gram -> [100, 101, 102]
                50, 51, 52,
                10, 11, 12, 13, 200, 201, 202,  // more recent 4-gram -> [200, 201, 202]
                60, 61, 10, 11, 12,
            ]
            let hit4 = idx.lookup(
                seq4, carry: 13, minK: 2, maxK: 3, minN: 4, maxN: 16, extendMinN: 8)
            #expect(hit4 == [200, 201])

            // agreeMode rejects ambiguous 4-gram where two occurrences disagree on next tokens.
            let ambig = idx.lookup(
                seq4, carry: 13, minK: 2, maxK: 3, minN: 4, maxN: 16, extendMinN: 8,
                agreeMode: 1, agreeMinUncheckedN: 5)
            #expect(ambig == nil)

            // 8-gram longest exact match extends to maxK when matchLen >= extendMinN.
            let idx8 = CBv2PromptSuffixIndex()
            let seq8 = [
                1, 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 93,
                40, 41, 42,
                1, 2, 3, 4, 5, 6, 7,
            ]
            let hit8 = idx8.lookup(
                seq8, carry: 8, minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
            #expect(hit8 == [90, 91, 92, 93])

            // Strictly intra-request isolation via CBv2PromptSuffixStore.
            let store = CBv2PromptSuffixStore()
            let reqA = CBv2RequestID(1001)
            let reqB = CBv2RequestID(1002)
            let resA = store.lookup(
                requestID: reqA, confirmed: seq8, carry: 8,
                minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
            #expect(resA == [90, 91, 92, 93])
            // Request B only has the trailing suffix without the prior occurrence -> MUST NOT match A!
            let resB = store.lookup(
                requestID: reqB, confirmed: [1, 2, 3, 4, 5, 6, 7], carry: 8,
                minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
            #expect(resB == nil)
            #expect(store.count == 2)

            // Rollback switch DARKBLOOM_INKLING2_PROMPT_SAM=0 disables lookup completely.
            CBv2PromptSAM.withEnabledOverrideForTesting(false) {
                let disabled = store.lookup(
                    requestID: reqA, confirmed: seq8, carry: 8,
                    minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
                #expect(disabled == nil)
            }

            // Bounded active-request cap (32) evicts oldest entries.
            for raw in 1 ... 40 {
                _ = store.lookup(
                    requestID: CBv2RequestID(UInt64(2000 + raw)), confirmed: seq8, carry: 8,
                    minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
            }
            #expect(store.count <= CBv2PromptSuffixStore.maxActiveRequests)
            store.removeAll()
            #expect(store.count == 0)

            // CBv2MTPRoundDriver owns its promptSuffixStore and tears it down cleanly.
            let target = DummyMTPTarget()
            let driver = try #require(
                CBv2MTPRoundDriver.build(
                    model: target, drafter: DummyDrafter(target: target),
                    config: CBv2MTPConfig(enabled: true, maxDraftTokens: 3, fixedDraftTokens: 3)))
            let r1 = CBv2RequestID(7001)
            let r2 = CBv2RequestID(7002)
            _ = driver.promptSuffixStore.lookup(
                requestID: r1, confirmed: seq8, carry: 8,
                minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
            _ = driver.promptSuffixStore.lookup(
                requestID: r2, confirmed: seq8, carry: 8,
                minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
            #expect(driver.promptSuffixStore.count == 2)
            driver.invalidateCarry(r1)
            #expect(driver.promptSuffixStore.count == 1)
            driver.requestDidFinish(r2)
            #expect(driver.promptSuffixStore.count == 0)
            #expect(driver.requestStateCountForTesting == 0)

            _ = driver.promptSuffixStore.lookup(
                requestID: r1, confirmed: seq8, carry: 8,
                minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
            driver.removeAllRequestState()
            #expect(driver.promptSuffixStore.count == 0)
            #expect(driver.requestStateCountForTesting == 0)
        }

        @Test func nonNAXMetalKernelsRespect24KBThreadgroupCeiling() {
            let limit = Inkling2DecodeSwitches.nonNAXThreadgroupLimit
            #expect(limit == 24_576)

            let certifiedKernels = Inkling2CertifiedHead.nonNAXKernelThreadgroupBytes()
            #expect(certifiedKernels.count == 14)
            for (name, bytes) in certifiedKernels {
                #expect(
                    bytes <= limit,
                    "Inkling2CertifiedHead non-NAX kernel \(name) uses \(bytes) B > \(limit) B")
            }

            let dsparkCertifiedKernels = Inkling2CertifiedHead.dsparkNonNAXKernelThreadgroupBytes()
            #expect(dsparkCertifiedKernels.count == 7)
            for required in [
                "inkling2_dspark_base_gemv", "inkling2_dspark_pack_shortlist_q3",
                "inkling2_dspark_prep_shortlist_fwht", "inkling2_dspark_pack_shortlist_vq",
                "inkling2_dspark_shortlist_vq_gemv", "inkling2_dspark_base_q3_gemv",
                "inkling2_dspark_base",
            ] {
                #expect(
                    dsparkCertifiedKernels[required] != nil,
                    "Missing PR 4 certified kernel TG audit entry: \(required)")
            }
            for (name, bytes) in dsparkCertifiedKernels {
                #expect(
                    bytes <= limit,
                    "Inkling2CertifiedHead DSpark non-NAX kernel \(name) uses \(bytes) B > \(limit) B"
                )
            }

            let dsparkKernels = Inkling2DSparkModel.nonNAXKernelThreadgroupBytes()
            #expect(!dsparkKernels.isEmpty)
            #expect(dsparkKernels["addNormPrepAffQ4"] == nil)
            for required in [
                "addNormPrepareAffQ4", "initBlockNorm", "addNorm", "sdpaDirect", "markovStep",
                "shortlistFoldArgmax",
            ] {
                #expect(
                    dsparkKernels[required] != nil,
                    "Missing PR 4 DSpark kernel TG audit entry: \(required)")
            }
            // Worst-case admitted `gqa = 16` in `canUseFusedContiguousSDPA` is 22,016 B <= 24,576 B.
            #expect((dsparkKernels["sdpaDirect"] ?? 0) >= 22_016)
            for (name, bytes) in dsparkKernels {
                #expect(
                    bytes <= limit,
                    "Inkling2DSparkModel non-NAX kernel \(name) uses \(bytes) B > \(limit) B")
            }
        }

        @Test func siblingModelsFailClosedForDynamicTreeAndPrefillLimits() {
            let sibling = DummySiblingSteppableModel()
            // Sibling models do not conform to CBv2MTPDynamicTreeVerifying.
            #expect((sibling as? any CBv2MTPDynamicTreeVerifying) == nil)

            // Default protocol implementation returns false for every row width.
            struct DefaultConforming: CBv2MTPDynamicTreeVerifying {}
            let defaultTarget = DefaultConforming()
            for rows in [0, 1, 2, 3, 4, 5, 8] {
                #expect(!defaultTarget.supportsDynamicTreeVerify(rows: rows))
            }

            // Default CBv2DecodeCommandBufferLimitsProviding leaves prefillCommandBufferLimits nil.
            let limitsProvider = DummySiblingLimitsProvider()
            #expect(limitsProvider.speculativeCommandBufferLimits == nil)
            #expect(limitsProvider.prefillCommandBufferLimits == nil)
        }

        @Test func dsparkShortlistBitmapDecodesExact60274AscendingIds() {
            #expect(Inkling2DSparkShortlist.vocabularySize == 200_058)
            let ids = Inkling2DSparkShortlist.listedTokens(
                below: Inkling2DSparkShortlist.vocabularySize)
            #expect(ids.count == 60_274)
            #expect(ids.first == 0)
            #expect((ids.last ?? 0) < UInt32(Inkling2DSparkShortlist.vocabularySize))
            for i in 1 ..< ids.count {
                #expect(ids[i] > ids[i - 1], "shortlist ids must be strictly ascending")
            }
            let prefix = Inkling2DSparkShortlist.listedTokens(below: 128)
            #expect(!prefix.isEmpty)
            #expect(prefix.allSatisfy { $0 < 128 })
        }
    }
}
