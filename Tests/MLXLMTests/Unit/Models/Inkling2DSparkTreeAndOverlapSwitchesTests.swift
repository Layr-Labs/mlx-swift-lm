// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {

    /// Production default-OFF SDK safety switches, bounded intra-request prompt suffix matching,
    /// `<= 24 KB` non-NAX Metal threadgroup ceilings parsed from live MSL, shortlist bitmap
    /// integrity, and sibling-model fail-closed gating for PR 4 (DSpark tree drafting, sibling
    /// verification, and post-verify overlap; 100% pure Swift — zero MLX/Metal runtime calls so
    /// UnitTests runs without `mlx.metallib` staged).
    @Suite(.serialized)
    struct Inkling2DSparkTreeAndOverlapSwitchesTests {

        private final class DummySiblingSteppableModel: CBv2SteppableModel, @unchecked Sendable {
            func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                fatalError("unused in unit test")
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
                fatalError("unused in unit test")
            }
            func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
                -> (logits: MLXArray, lastHidden: MLXArray)
            {
                fatalError("unused in unit test")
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

        @Test func rollbackSwitchesParseAndDefaultOffCleanly() {
            // 1. DARKBLOOM_INKLING2_SIBLING_VERIFY (default OFF for SDK safety)
            #expect(
                !Inkling2SiblingVerify.parseBoolEnv(
                    "DARKBLOOM_INKLING2_SIBLING_VERIFY", default: false, environment: [:]))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !Inkling2SiblingVerify.parseBoolEnv(
                        "DARKBLOOM_INKLING2_SIBLING_VERIFY", default: false,
                        environment: ["DARKBLOOM_INKLING2_SIBLING_VERIFY": off]),
                    "DARKBLOOM_INKLING2_SIBLING_VERIFY=\(off)")
            }
            for on in ["1", "true", "TRUE", "on", "yes", " 1 ", "\ttrue\n"] {
                #expect(
                    Inkling2SiblingVerify.parseBoolEnv(
                        "DARKBLOOM_INKLING2_SIBLING_VERIFY", default: false,
                        environment: ["DARKBLOOM_INKLING2_SIBLING_VERIFY": on]),
                    "DARKBLOOM_INKLING2_SIBLING_VERIFY=\(on)")
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_SIBLING_VERIFY") {
                #expect(!Inkling2SiblingVerify.enabled)
                #expect(!Inkling2SiblingVerify.k3Enabled)
                #expect(!Inkling2SiblingVerify.k3Depth1Enabled)
            }
            Inkling2SiblingVerify.$enabledOverride.withValue(true) {
                #expect(Inkling2SiblingVerify.enabled)
                #expect(Inkling2SiblingVerify.k3Enabled)
                #expect(Inkling2SiblingVerify.k3Depth1Enabled)
            }
            Inkling2SiblingVerify.$enabledOverride.withValue(false) {
                #expect(!Inkling2SiblingVerify.enabled)
                #expect(!Inkling2SiblingVerify.k3Enabled)
                #expect(!Inkling2SiblingVerify.k3Depth1Enabled)
            }

            // 2. DARKBLOOM_INKLING2_ROW_SKIP (default OFF; liveRows nil outside MTP scope)
            #expect(
                !Inkling2RowSkip.parseBoolEnv(
                    "DARKBLOOM_INKLING2_ROW_SKIP", default: false, environment: [:]))
            for on in ["1", "true", "on", "yes", " 1 ", "\tyes\n"] {
                #expect(
                    Inkling2RowSkip.parseBoolEnv(
                        "DARKBLOOM_INKLING2_ROW_SKIP", default: false,
                        environment: ["DARKBLOOM_INKLING2_ROW_SKIP": on]),
                    "DARKBLOOM_INKLING2_ROW_SKIP=\(on)")
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_ROW_SKIP") {
                #expect(!Inkling2RowSkip.enabled)
            }
            #expect(Inkling2RowSkip.current == nil)
            Inkling2RowSkip.$enabledOverride.withValue(true) {
                #expect(Inkling2RowSkip.enabled)
                #expect(Inkling2RowSkip.current == nil)
            }
            Inkling2RowSkip.$enabledOverride.withValue(false) {
                #expect(!Inkling2RowSkip.enabled)
                #expect(Inkling2RowSkip.current == nil)
            }

            // 3. DARKBLOOM_INKLING2_PROMPT_SAM (default OFF)
            #expect(!CBv2PromptSAM.parseEnabled(nil))
            #expect(!CBv2PromptSAM.parseEnabled(""))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\toff\n"] {
                #expect(!CBv2PromptSAM.parseEnabled(off), "DARKBLOOM_INKLING2_PROMPT_SAM=\(off)")
            }
            for on in ["1", "true", "on", "yes", " 1 "] {
                #expect(CBv2PromptSAM.parseEnabled(on), "DARKBLOOM_INKLING2_PROMPT_SAM=\(on)")
            }
            CBv2PromptSAM.$enabledOverride.withValue(true) {
                #expect(CBv2PromptSAM.enabled)
            }
            CBv2PromptSAM.$enabledOverride.withValue(false) {
                #expect(!CBv2PromptSAM.enabled)
            }

            // 4. DARKBLOOM_INKLING2_DSPARK_SHORTLIST (default OFF)
            #expect(!Inkling2DSparkShortlist.parseEnabled(nil))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !Inkling2DSparkShortlist.parseEnabled(off),
                    "DARKBLOOM_INKLING2_DSPARK_SHORTLIST=\(off)")
            }
            #expect(Inkling2DSparkShortlist.parseEnabled(" 1 "))
            Inkling2DSparkShortlist.$enabledOverride.withValue(true) {
                #expect(Inkling2DSparkShortlist.enabled)
            }
            Inkling2DSparkShortlist.$enabledOverride.withValue(false) {
                #expect(!Inkling2DSparkShortlist.enabled)
            }

            // 5. DARKBLOOM_INKLING2_DSPARK_VQ (default OFF)
            #expect(
                !Inkling2Env.bool(
                    "DARKBLOOM_INKLING2_DSPARK_VQ", default: false, environment: [:]))
            #expect(
                Inkling2Env.bool(
                    "DARKBLOOM_INKLING2_DSPARK_VQ", default: false,
                    environment: ["DARKBLOOM_INKLING2_DSPARK_VQ": "1"]))
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_VQ") {
                #expect(!Inkling2CertifiedHead.dsparkVQActive)
            }
            Inkling2CertifiedHead.$dsparkVQOverride.withValue(true) {
                #expect(Inkling2CertifiedHead.dsparkVQActive)
            }
            Inkling2CertifiedHead.$dsparkVQOverride.withValue(false) {
                #expect(!Inkling2CertifiedHead.dsparkVQActive)
            }

            // 6. DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP (default OFF)
            #expect(!CBv2MTPPostVerifyOverlap.parseEnabled(nil))
            #expect(!CBv2MTPPostVerifyOverlap.parseEnabled(""))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !CBv2MTPPostVerifyOverlap.parseEnabled(off),
                    "DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP=\(off)")
            }
            #expect(CBv2MTPPostVerifyOverlap.parseEnabled(" 1 "))
            CBv2MTPPostVerifyOverlap.$enabledOverride.withValue(true) {
                #expect(CBv2MTPPostVerifyOverlap.enabled)
            }
            CBv2MTPPostVerifyOverlap.$enabledOverride.withValue(false) {
                #expect(!CBv2MTPPostVerifyOverlap.enabled)
            }

            // 7. DARKBLOOM_INKLING2_PREFILL_CB_OPS (canonical PR 1 Inkling2PrefillSwitches:
            // unset/invalid/<=0 -> nil, >0 -> N; long-prefill defaults to baseline (0, 0)).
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

            // 8. DARKBLOOM_INKLING2_MTP_CB_OPS & DARKBLOOM_INKLING2_MTP_CB_MB (bounded 1024 MiB default)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps(nil) == .useDefault)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps("abc") == .useDefault)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps("0") == .mlxDefaults)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps("-5") == .mlxDefaults)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferOps(" 128 ") == .operations(128))
            #expect(EngineLoopV2.parseSpeculativeCommandBufferMegabytes(nil) == 1024)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferMegabytes("0") == 1024)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferMegabytes(" -8 ") == 1024)
            #expect(EngineLoopV2.parseSpeculativeCommandBufferMegabytes(" 512 ") == 512)

            // 9. Remaining PR 4 compute, quantization, memory, overlap, and tree switches default OFF.
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_BITS") {
                #expect(Inkling2DSparkModel.dsparkBits == 16)
                #expect(Inkling2DSparkModel.dsparkDeepMlpBits == 16)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_GU4") {
                #expect(Inkling2DSparkModel.dsparkGateUpBits == nil)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_ATTN_BITS") {
                #expect(Inkling2DSparkModel.dsparkAttnBits == 16)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_FOLD_BITS") {
                #expect(Inkling2DSparkModel.dsparkFoldBits == 16)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_APPROX_BASE") {
                #expect(Inkling2DSparkModel.dsparkBaseBits == 16)
                #expect(!Inkling2DSparkModel.approxBaseEnabled)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_FUSED_KERNELS") {
                #expect(!Inkling2DSparkModel.fusedKernelsEnabled)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_CONTIGUOUS_KV") {
                #expect(!Inkling2DSparkDrafter.contiguousKVEnabled)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_POST_VERIFY_SPEC") {
                #expect(!Inkling2DSparkDrafter.postVerifySpeculationEnabled)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DEFER_RECURRENT_DROP") {
                #expect(!EngineLoopV2.deferRecurrentDropEnabled)
            }
            if !Inkling2Env.isSet("DARKBLOOM_CBV2_MTP_PRELAUNCH") {
                #expect(!CBv2MTPPrelaunchedDraft.enabled)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_SIB_PROMOTE_BATCH") {
                #expect(!PagedSequenceKV.siblingPromotionBatched)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_DRAFT_SEED_NAX") {
                #expect(Inkling2CertifiedHead.draftSeedNaxMode == 0)
            }
            #expect(Inkling2DSparkModel.dsparkNaxMlpKey == "DARKBLOOM_INKLING2_DSPARK_NAX_MLP")
            if !Inkling2Env.isSet(Inkling2DSparkModel.dsparkNaxMlpKey) {
                #expect(!Inkling2DSparkModel.dsparkNaxMlpEnabledFromEnvironment)
            }
            #expect(Inkling2DSparkModel.sdpaDirectKVKey == "DARKBLOOM_INKLING2_DSPARK_SDPA_DIRECT")
            if !Inkling2Env.isSet(Inkling2DSparkModel.sdpaDirectKVKey) {
                #expect(!Inkling2DSparkModel.sdpaDirectKVEnabled)
            }
            if !Inkling2Env.isSet("DARKBLOOM_INKLING2_BURST_STREAK") {
                let target = DummyMTPTarget()
                let burstConfig = CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 3, maxSpeculativeBatch: 1,
                    fixedDraftTokens: 3, verificationMode: .rectangularExact,
                    acceptance: .exact)
                let driver = CBv2MTPRoundDriver.build(
                    model: target, drafter: DummyDrafter(target: target), config: burstConfig)
                #expect(driver?.usesBurstDepth == false)
            }
            #expect(
                EngineLoopV2.mtpCertifiedVerifyKey == "DARKBLOOM_CBV2_MTP_CERTIFIED_VERIFY")
            if !Inkling2Env.isSet(EngineLoopV2.mtpCertifiedVerifyKey) {
                #expect(!EngineLoopV2.mtpCertifiedVerifyEnabled)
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

            // Default-OFF disables store lookup completely until opted in.
            let store = CBv2PromptSuffixStore()
            let reqA = CBv2RequestID(1001)
            let reqB = CBv2RequestID(1002)
            CBv2PromptSAM.$enabledOverride.withValue(false) {
                let disabled = store.lookup(
                    requestID: reqA, confirmed: seq8, carry: 8,
                    minK: 2, maxK: 4, minN: 8, maxN: 16, extendMinN: 8)
                #expect(disabled == nil)
                #expect(store.count == 0)
            }

            // Strictly intra-request isolation via CBv2PromptSuffixStore when opted in.
            try CBv2PromptSAM.$enabledOverride.withValue(true) {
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
                        config: CBv2MTPConfig(
                            enabled: true, maxDraftTokens: 3, fixedDraftTokens: 3)))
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
        }

        @Test func nonNAXMetalKernelsRespect24KBThreadgroupCeiling() {
            let limit = Inkling2DecodeSwitches.nonNAXThreadgroupLimit
            #expect(limit == 24_576)

            let certifiedKernels = Inkling2CertifiedHead.nonNAXKernelThreadgroupBytes()
            #expect(certifiedKernels.count == 23)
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

            // Parsed directly from live registered MSL sources of EVERY non-NAX DSpark kernel.
            let dsparkKernels = Inkling2DSparkModel.nonNAXKernelThreadgroupBytes()
            #expect(dsparkKernels.count >= 25)
            #expect(dsparkKernels["addNormPrepAffQ4"] == nil)
            for required in [
                "affQ4Gemm", "affQ4GemmPrepared", "symQ8Gemm", "symQ6Gemm", "symQ5Gemm",
                "addNormPrepareAffQ4", "initBlockNorm", "addNorm", "sdpaDirectGqa16",
                "sdpaDirectGqa3Sep", "markovGruSymQ8", "markovGru", "foldArgmax1TPR",
                "exactTopKArgmax",
            ] {
                #expect(
                    dsparkKernels[required] != nil,
                    "Missing PR 4 DSpark kernel TG audit entry: \(required)")
            }
            // Worst-case admitted `gqa = 16` in `sdpaPartKernel` is >= 22,016 B and <= 24,576 B.
            #expect((dsparkKernels["sdpaDirectGqa16"] ?? 0) >= 22_016)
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

        @Test func fastAdaptiveObserveLeavesUnobservedPositionsUnchanged() {
            let priorStrength = 2.0
            var state = CBv2MTPFastAdaptiveRequestState()

            // Repeated full-acceptance depth-2 rounds must update observed positions 0 and 1
            // without fabricating successes for unobserved position 2 (draft position k + 1)
            // or deeper positions.
            for _ in 0 ..< 20 {
                state.observe(drafted: 2, accepted: 2, endedByTruncation: false)
            }

            #expect(
                state.probability(at: 0, priorStrength: priorStrength)
                    > CBv2MTPFastAdaptiveRequestState.priorMeans[0])
            #expect(
                state.probability(at: 1, priorStrength: priorStrength)
                    > CBv2MTPFastAdaptiveRequestState.priorMeans[1])
            for pos in 2 ..< CBv2MTPFastAdaptiveRequestState.maximumDepth {
                #expect(
                    state.probability(at: pos, priorStrength: priorStrength)
                        == CBv2MTPFastAdaptiveRequestState.priorMeans[pos],
                    "Unobserved draft position \(pos + 1) must stay at its prior")
            }

            // High observed prefix acceptance still lets selectDepth advance naturally from
            // depth 2 to depth 3 via higher reach, without over-inflating position 3.
            let selected = state.selectDepthSingleRow(
                offeredDepth: 4, minDepth: 2, remainingTokens: 64, verificationLimit: 4,
                priorStrength: priorStrength)
            #expect(selected == 3)

            // Truncation at a < k does not record a rejection at position a or touch tail positions.
            var truncated = CBv2MTPFastAdaptiveRequestState()
            truncated.observe(drafted: 3, accepted: 1, endedByTruncation: true)
            #expect(
                truncated.probability(at: 0, priorStrength: priorStrength)
                    > CBv2MTPFastAdaptiveRequestState.priorMeans[0])
            #expect(
                truncated.probability(at: 1, priorStrength: priorStrength)
                    == CBv2MTPFastAdaptiveRequestState.priorMeans[1])
            #expect(
                truncated.probability(at: 2, priorStrength: priorStrength)
                    == CBv2MTPFastAdaptiveRequestState.priorMeans[2])

            // An observed rejection at position a < k reduces position a below its prior.
            var rejected = CBv2MTPFastAdaptiveRequestState()
            rejected.observe(drafted: 3, accepted: 1, endedByTruncation: false)
            #expect(
                rejected.probability(at: 1, priorStrength: priorStrength)
                    < CBv2MTPFastAdaptiveRequestState.priorMeans[1])
        }
    }
}
