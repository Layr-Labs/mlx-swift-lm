// Copyright © 2026 Eigen Labs.

import Darwin
import Foundation
import MLX
import MLXNN
import Metal
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Spy wrapper around `MuseGlimmerDFlashTinyTarget` conforming to
/// `CBv2FusedVerifyReadoutForwarding` so tests can verify when the engine
/// enters vs. bypasses the fused top-two verify readout fast path and that
/// dynamic-tree verification stays off whenever `supportsDynamicTreeVerify`
/// returns `false`.
private final class FusedReadoutSpyTarget: CBv2MTPPrefillSteppableModel,
    CBv2MTPPolicyTopTwoProviding, CBv2FusedVerifyReadoutForwarding,
    CBv2HistoricalAttentionCheckpointProviding
{
    let base: MuseGlimmerDFlashTinyTarget
    private(set) var fusedTopTwoCalls = 0
    private(set) var fullLogitsVerifyCalls = 0
    private(set) var plainForwardCalls = 0
    private(set) var observedDynamicTreeKValues: [Int] = []

    init(_ base: MuseGlimmerDFlashTinyTarget) { self.base = base }

    var cbv2SupportsHistoricalAttentionCheckpoint: Bool {
        base.cbv2SupportsHistoricalAttentionCheckpoint
    }
    var mtpCaptureLayers: CBv2MTPCaptureLayers? { base.mtpCaptureLayers }
    var supportsRequestStatefulMTP: Bool { base.supportsRequestStatefulMTP }
    var mtpTargetIdentity: ObjectIdentifier? { base.mtpTargetIdentity }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        plainForwardCalls += 1
        return base.forward(tokens: tokens, caches: caches)
    }

    func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
        -> (logits: MLXArray, lastHidden: MLXArray)
    {
        fullLogitsVerifyCalls += 1
        observedDynamicTreeKValues.append(CBv2DraftRegime.activeDynamicTreeK)
        return base.forwardWithHidden(tokens: tokens, caches: caches)
    }

    func forwardWithHiddenForPrefill(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache], requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        base.forwardWithHiddenForPrefill(tokens: tokens, caches: caches, requirement: requirement)
    }

    func cbv2MTPTopTwo(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray) {
        base.cbv2MTPTopTwo(logits)
    }

    func fusedVerifyForwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
        -> (logits: MLXArray, lastHidden: MLXArray)?
    {
        fullLogitsVerifyCalls += 1
        observedDynamicTreeKValues.append(CBv2DraftRegime.activeDynamicTreeK)
        return base.forwardWithHidden(tokens: tokens, caches: caches)
    }

    func fusedVerifyForwardScoredWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
        -> (
            topTwoIDs: MLXArray, topTwoValues: MLXArray, nonFinite: MLXArray, lastHidden: MLXArray
        )?
    {
        fusedTopTwoCalls += 1
        observedDynamicTreeKValues.append(CBv2DraftRegime.activeDynamicTreeK)
        let (logits, hidden) = base.forwardWithHidden(tokens: tokens, caches: caches)
        let batch = logits.dim(0)
        let width = logits.dim(1)
        let vocabulary = logits.dim(2)
        let (ids, vals) = cbv2TopTwoRows(logits.reshaped([1, batch * width, vocabulary]))
        let nonFinite = CBv2NonFiniteLogits.flags(logits, keptAxes: 2)
        return (
            ids.reshaped([batch, width, 2]).asType(.int32),
            vals.reshaped([batch, width, 2]).asType(.float32),
            nonFinite,
            hidden
        )
    }
}

/// Wrapper exposing `CBv2ResidentParametersProviding` over a steppable target
/// backed by page-aligned MLX tensors so tests exercise real `EngineV2`
/// residency lease acquisition and `shutdown()` / `deinit` teardown.
private final class ResidentEngineTarget: CBv2SteppableModel, CBv2ResidentParametersProviding {
    let base: MuseGlimmerDFlashTinyTarget
    let tensors: [MLXArray]

    init(base: MuseGlimmerDFlashTinyTarget, count: Int = 4, elementsPerTensor: Int = 16_384) {
        self.base = base
        self.tensors = (0 ..< count).map { idx in
            let a = MLXArray.ones([elementsPerTensor], dtype: .float32) * Float(idx + 1)
            eval(a)
            return a
        }
    }

    var residentParameterKey: ObjectIdentifier { ObjectIdentifier(self) }
    func residentParameterArrays() -> [MLXArray] { tensors }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        base.forward(tokens: tokens, caches: caches)
    }
}

/// Minimal `CBv2ResidentParametersProviding` provider backed by page-aligned
/// MLX arrays for residency lifecycle tests.
private final class SyntheticResidentProvider: CBv2ResidentParametersProviding {
    let tensors: [MLXArray]
    init(count: Int = 4, elementsPerTensor: Int = 16_384) {
        self.tensors = (0 ..< count).map { idx in
            let a = MLXArray.ones([elementsPerTensor], dtype: .float32) * Float(idx + 1)
            eval(a)
            return a
        }
    }
    var residentParameterKey: ObjectIdentifier { ObjectIdentifier(self) }
    func residentParameterArrays() -> [MLXArray] { tensors }
}

private struct CollectedWithLogprobs {
    var tokens: [Int] = []
    var logprobs: [CBv2TokenLogprob] = []
    var finishReason: CBv2FinishReason?
}

private func collectWithLogprobs(_ stream: AsyncStream<CBv2Event>) async -> CollectedWithLogprobs {
    var out = CollectedWithLogprobs()
    for await event in stream {
        switch event {
        case .delta(_, let tokens, let lps):
            out.tokens.append(contentsOf: tokens)
            if let lps { out.logprobs.append(contentsOf: lps) }
        case .finished(let reason, _):
            out.finishReason = reason
            return out
        }
    }
    return out
}

/// Production-safety tests for the Muse Glimmer challenge optimization port:
/// - Dynamic-tree verify capability gating (`VerifyFusedNorms` + `VerifyFusedQK` + exact numerics).
/// - Thread-local per-round `CBv2DraftRegime.RoundContext` isolation across concurrent engines.
/// - Opt-in default, hard byte cap, and `EngineV2.shutdown()` / `deinit` residency teardown.
/// - `B > 1` batched speculative fallbacks proving multi-row verify rounds actually execute.
/// - Full-logits fallback whenever `temperature > 0`, `logitBias`, penalties, or `topLogprobs > 0`.
/// - `PagedOnePassAttention` A/B parity against 2-pass `PagedSegmentAttention` reference decode.
/// - Direct `PagedSegmentTransfers.copySlotsInPlace` same- and cross-segment KV bit parity.
/// - Acceptance-state depth selection without contest 5x ceiling throttling.
@Suite(.serialized, .tags(.integration))
struct MuseGlimmerChallengeOptimizationsTests {
    typealias Fixture = MuseGlimmerDFlashEngineFixture

    @Test
    func dynamicTreeVerifyRequiresFusedNormsFusedQKAndExactNumerics() throws {
        defer {
            VerifyFusedNorms.enabledOverrideForTesting = nil
            VerifyFusedQK.enabledOverrideForTesting = nil
        }
        // Build a real MuseGlimmerTextModel matching VerifyFusedNorms (>1024 width, bf16)
        // and VerifyFusedQK (headDim == 128, bf16).
        let text = MuseGlimmerFixture.pagedText(
            window: 16, layers: 2, hidden: 1088, intermediate: 1088)
        let bf16Model = try MuseGlimmerFixture.model(text, dtype: .bfloat16, seed: 42)
        bf16Model.mtpHiddenLayerIDs = [0]
        try bf16Model.setRowExactWindows(true)
        let adapter = MuseGlimmerCBv2Adapter(bf16Model)

        // Both VerifyFusedNorms and VerifyFusedQK enabled + exact bf16 -> eligible for 1...31 rows.
        VerifyFusedNorms.enabledOverrideForTesting = true
        VerifyFusedQK.enabledOverrideForTesting = true
        #expect(adapter.supportsDynamicTreeVerify(rows: 8))

        // Escape hatch DARKBLOOM_VERIFY_FUSED_NORMS=0 MUST disable dynamic tree eligibility.
        VerifyFusedNorms.enabledOverrideForTesting = false
        #expect(!adapter.supportsDynamicTreeVerify(rows: 8))
        VerifyFusedNorms.enabledOverrideForTesting = true

        // Escape hatch DARKBLOOM_VERIFY_FUSED_QK=0 MUST disable dynamic tree eligibility.
        VerifyFusedQK.enabledOverrideForTesting = false
        #expect(!adapter.supportsDynamicTreeVerify(rows: 8))
        VerifyFusedQK.enabledOverrideForTesting = true

        // Rows >= 32 (outside VerifyFusedNorms.supports) MUST disable dynamic tree eligibility.
        #expect(!adapter.supportsDynamicTreeVerify(rows: 32))

        // Non-exact numerics MUST disable dynamic tree eligibility.
        try bf16Model.setRowExactWindows(false)
        #expect(!adapter.supportsDynamicTreeVerify(rows: 8))
        try bf16Model.setRowExactWindows(true)

        // Float32 model MUST NOT enable dynamic tree (VerifyFusedNorms & VerifyFusedQK are bf16).
        let f32Model = try MuseGlimmerFixture.model(text, dtype: .float32, seed: 43)
        f32Model.mtpHiddenLayerIDs = [0]
        try f32Model.setRowExactWindows(true)
        #expect(!MuseGlimmerCBv2Adapter(f32Model).supportsDynamicTreeVerify(rows: 8))
    }

    @Test
    func draftRegimeRoundContextIsThreadIsolatedAcrossConcurrentEngines() {
        #expect(CBv2DraftRegime.current == nil)
        #expect(!CBv2DraftRegime.lowAcceptance)
        #expect(CBv2DraftRegime.activeDynamicTreeK == 0)
        #expect(CBv2DraftRegime.activeDynamicTreeMeta == nil)

        final class FailureCounter: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 0
            func increment() { lock.withLock { value += 1 } }
            var count: Int { lock.withLock { value } }
        }
        let iterations = 64
        let failures = FailureCounter()

        DispatchQueue.concurrentPerform(iterations: 2) { worker in
            let isTreeWorker = worker == 0
            let expectedK = isTreeWorker ? 6 : 0
            let meta = isTreeWorker ? MLXArray((0 ..< 18).map { Int32($0) }) : nil
            if let meta { eval(meta) }

            for _ in 0 ..< iterations {
                let ctx = CBv2DraftRegime.RoundContext(
                    lowAcceptance: isTreeWorker,
                    xnorDraftHeadEligible: isTreeWorker,
                    activeDynamicTreeK: expectedK,
                    activeDynamicTreeMeta: meta)
                CBv2DraftRegime.withRoundContext(ctx) {
                    // Yield to encourage thread interleaving.
                    Thread.sleep(forTimeInterval: 0.0002)
                    let ok =
                        CBv2DraftRegime.lowAcceptance == isTreeWorker
                        && CBv2DraftRegime.xnorDraftHeadEligible == isTreeWorker
                        && CBv2DraftRegime.activeDynamicTreeK == expectedK
                        && ((CBv2DraftRegime.activeDynamicTreeMeta != nil) == isTreeWorker)
                    if !ok {
                        failures.increment()
                    }
                }
                if CBv2DraftRegime.current != nil || CBv2DraftRegime.activeDynamicTreeK != 0 {
                    failures.increment()
                }
            }
        }
        #expect(failures.count == 0)
        #expect(CBv2DraftRegime.current == nil)
    }

    @Test
    func supportsFusedTopTwoReadoutGuardChecksAllSamplingParameters() {
        let greedy = CBv2SamplingParams(temperature: 0, topP: 1, topK: 0, minP: 0)
        #expect(EngineLoopV2.supportsFusedTopTwoReadout(greedy))

        // temperature > 0 must fall back to full logits.
        let sampled = CBv2SamplingParams(temperature: 0.7, topP: 0.9, topK: 0, minP: 0)
        #expect(!EngineLoopV2.supportsFusedTopTwoReadout(sampled))

        // logitBias must fall back to full logits.
        var biased = greedy
        biased.logitBias = [5: -2.0]
        #expect(!EngineLoopV2.supportsFusedTopTwoReadout(biased))

        // Repetition / presence / frequency penalties must fall back to full logits.
        var rep = greedy
        rep.repetitionPenalty = 1.1
        #expect(!EngineLoopV2.supportsFusedTopTwoReadout(rep))

        var pres = greedy
        pres.presencePenalty = 0.25
        #expect(!EngineLoopV2.supportsFusedTopTwoReadout(pres))

        var freq = greedy
        freq.frequencyPenalty = 0.25
        #expect(!EngineLoopV2.supportsFusedTopTwoReadout(freq))

        // Any logprobs request (including topLogprobs > 2) must fall back to full logits.
        for k in [1, 2, 5] {
            var withLogprobs = greedy
            withLogprobs.topLogprobs = k
            #expect(!EngineLoopV2.supportsFusedTopTwoReadout(withLogprobs))
        }
    }

    @Test(.timeLimit(.minutes(3)))
    func fusedReadoutBypassesTopTwoForTemperatureBiasAndLogprobsAboveTwo() async throws {
        let baseTarget = MuseGlimmerDFlashTinyTarget(seed: 0xC4A1)
        let prompt = Fixture.prompt(40, salt: 11)
        let maxTokens = 20

        func runBaseline(_ sampling: CBv2SamplingParams, id: UInt64) async throws
            -> CollectedWithLogprobs
        {
            let (engine, backend) = try Fixture.engine(target: baseTarget, drafter: nil)
            let result = await collectWithLogprobs(
                try engine.submit(
                    Fixture.request(id, prompt: prompt, maxTokens: maxTokens, sampling: sampling)))
            await engine.shutdown()
            #expect(backend.bytesReserved == 0 && backend.bytesWired == 0)
            return result
        }

        func runSpeculative(_ sampling: CBv2SamplingParams, id: UInt64, depth: Int = 5)
            async throws -> (result: CollectedWithLogprobs, spy: FusedReadoutSpyTarget)
        {
            let spy = FusedReadoutSpyTarget(baseTarget)
            let drafter = try Fixture.drafter(target: baseTarget)
            let kinds = baseTarget.layerKinds
            let backend = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 256 << 20, maxPrefillChunk: Fixture.chunk,
                    segmentSizeBytes: 64 << 10,
                    layerDTypes: Array(repeating: .float32, count: kinds.count)))
            let engine = EngineV2(
                model: spy, layerKinds: kinds, backend: backend,
                cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
                schedulerConfig: .init(
                    maxConcurrentRequests: 2, maxBatchedTokensPerStep: 2 * Fixture.chunk,
                    prefillChunkSize: Fixture.chunk, maxWaiting: 4, enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: drafter,
                mtpConfig: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: depth, maxSpeculativeBatch: 2,
                    fixedDraftTokens: depth, verificationMode: .rectangular,
                    maxAutomaticRectangularTokens: 16, acceptance: .exact))
            let result = await collectWithLogprobs(
                try engine.submit(
                    Fixture.request(id, prompt: prompt, maxTokens: maxTokens, sampling: sampling)))
            await engine.shutdown()
            #expect(backend.bytesReserved == 0 && backend.bytesWired == 0)
            return (result, spy)
        }

        // 1. Greedy without bias/penalties/logprobs MUST use the fused top-two fast path,
        //    and MUST keep activeDynamicTreeK == 0 because the spy does not support tree verify.
        let greedyBase = try await runBaseline(Fixture.greedy, id: 101)
        let (greedySpec, greedySpy) = try await runSpeculative(Fixture.greedy, id: 101)
        #expect(greedySpec.tokens == greedyBase.tokens)
        #expect(greedySpy.fusedTopTwoCalls > 0)
        #expect(greedySpy.observedDynamicTreeKValues.allSatisfy { $0 == 0 })

        // 2. temperature > 0 MUST bypass fused top-two and match baseline tokens exactly.
        let sampledBase = try await runBaseline(Fixture.sampled, id: 102)
        let (sampledSpec, sampledSpy) = try await runSpeculative(Fixture.sampled, id: 102)
        #expect(sampledSpec.tokens == sampledBase.tokens)
        #expect(sampledSpy.fusedTopTwoCalls == 0)
        #expect(sampledSpy.fullLogitsVerifyCalls > 0)

        // 3. logitBias MUST bypass fused top-two and match baseline tokens exactly.
        var biasedSampling = Fixture.greedy
        biasedSampling.logitBias = [greedyBase.tokens[0]: -20.0]
        let biasedBase = try await runBaseline(biasedSampling, id: 103)
        let (biasedSpec, biasedSpy) = try await runSpeculative(biasedSampling, id: 103)
        #expect(biasedSpec.tokens == biasedBase.tokens)
        #expect(biasedSpy.fusedTopTwoCalls == 0)
        #expect(biasedSpy.fullLogitsVerifyCalls + biasedSpy.plainForwardCalls > 0)

        // 4. topLogprobs = 5 (> 2) MUST bypass fused top-two, return 5 logprobs per token,
        //    and match baseline tokens and top-logprob token IDs.
        var logprobsSampling = Fixture.greedy
        logprobsSampling.topLogprobs = 5
        let lpBase = try await runBaseline(logprobsSampling, id: 104)
        let (lpSpec, lpSpy) = try await runSpeculative(logprobsSampling, id: 104)
        #expect(lpSpec.tokens == lpBase.tokens)
        #expect(lpSpy.fusedTopTwoCalls == 0)
        #expect(lpSpy.fullLogitsVerifyCalls + lpSpy.plainForwardCalls > 0)
        #expect(lpSpec.logprobs.count == maxTokens)
        #expect(lpBase.logprobs.count == maxTokens)
        for (specLP, baseLP) in zip(lpSpec.logprobs, lpBase.logprobs) {
            #expect(specLP.topLogprobs.count == 5)
            #expect(specLP.topLogprobs.map(\.token) == baseLP.topLogprobs.map(\.token))
        }
    }

    @Test(.timeLimit(.minutes(3)))
    func batchedSpeculativeDecodeWithB3RunsBatchedRoundsAndMatchesSoloRuns() async throws {
        let target = MuseGlimmerDFlashTinyTarget(seed: 0xB2B3)
        let prompts = [
            Fixture.prompt(38, salt: 21),
            Fixture.prompt(44, salt: 22),
            Fixture.prompt(35, salt: 23),
        ]
        let maxTokens = 24

        // Collect solo B = 1 baselines without drafter.
        var soloExpected: [[Int]] = []
        for (i, prompt) in prompts.enumerated() {
            let (engine, backend) = try Fixture.engine(target: target, drafter: nil)
            let res = await cbv2SchedCollect(
                try engine.submit(
                    Fixture.request(
                        UInt64(i + 1), prompt: prompt, maxTokens: maxTokens,
                        sampling: Fixture.greedy)))
            await engine.shutdown()
            #expect(backend.bytesReserved == 0 && backend.bytesWired == 0)
            soloExpected.append(res.tokens)
        }

        // Run B = 3 concurrently with depth = 5 (B * (depth + 1) = 18 > 8, exercising
        // both B > 1 batched fallbacks and > 8 total-token verify overflow).
        let batchedTarget = MuseGlimmerDFlashTinyTarget(seed: 0xB2B3)
        let kinds = batchedTarget.layerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 256 << 20, maxPrefillChunk: Fixture.chunk,
                segmentSizeBytes: 64 << 10,
                layerDTypes: Array(repeating: .float32, count: kinds.count)))
        let drafter = try Fixture.drafter(
            target: batchedTarget,
            settings: .init(maximumSpeculativeRows: 3))
        let engine = EngineV2(
            model: batchedTarget, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            schedulerConfig: .init(
                maxConcurrentRequests: 3, maxBatchedTokensPerStep: 3 * Fixture.chunk,
                prefillChunkSize: Fixture.chunk, maxWaiting: 6, enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: drafter,
            mtpConfig: CBv2MTPConfig(
                enabled: true, maxDraftTokens: 5, maxSpeculativeBatch: 3,
                fixedDraftTokens: 5, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 24, acceptance: .exact))

        let streams = try prompts.enumerated().map { idx, prompt in
            try engine.submit(
                Fixture.request(
                    UInt64(idx + 1), prompt: prompt, maxTokens: maxTokens,
                    sampling: Fixture.greedy))
        }
        var results: [CBv2SchedCollected] = []
        for stream in streams {
            results.append(await cbv2SchedCollect(stream))
        }
        for (idx, res) in results.enumerated() {
            #expect(res.finishReason == .length)
            #expect(res.tokens == soloExpected[idx], "batch row \(idx) diverged from solo B=1")
        }
        let metrics = try #require(engine.mtpMetricsSnapshot())
        #expect(metrics.rounds > 0)
        // Prove at least one true B > 1 batched speculative verify forward executed.
        let sawBatchedSpecVerify = batchedTarget.forwardShapes.contains {
            $0.count == 2 && $0[0] > 1 && $0[1] > 1
        }
        #expect(sawBatchedSpecVerify, "expected a B > 1 speculative verify forward")
        await engine.shutdown()
        #expect(backend.bytesReserved == 0 && backend.bytesWired == 0)
    }

    private static var isParavirtualGPU: Bool {
        let name = MTLCreateSystemDefaultDevice()?.name ?? ""
        if name.contains("Paravirtual") || name.contains("(Virtual)") { return true }
        var size = 0
        guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 0 else { return false }
        var model = [CChar](repeating: 0, count: size)
        guard sysctlbyname("hw.model", &model, &size, nil, 0) == 0 else { return false }
        let end = model.firstIndex(of: 0) ?? model.count
        return String(
            decoding: model[..<end].map { UInt8(bitPattern: $0) }, as: UTF8.self
        ).hasPrefix("VirtualMac")
    }

    @Test
    func parameterResidencyIsOptInCappedAndTeardownCleanAcrossEngineLifecycle() async throws {
        defer {
            CBv2ParameterResidency.enabledOverrideForTesting = nil
            CBv2ParameterResidency.maxBytesOverrideForTesting = nil
        }

        // 1. Default policy MUST be opt-in (off unless CBV2_PARAMETER_RESIDENCY=1).
        if ProcessInfo.processInfo.environment["CBV2_PARAMETER_RESIDENCY"] != "1" {
            #expect(!CBv2ParameterResidency.enabled)
            let p = SyntheticResidentProvider(count: 2, elementsPerTensor: 16_384)
            let keys = CBv2ParameterResidency.acquire([p])
            #expect(keys.isEmpty)
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
        }

        // Physical Apple Silicon GPUs on macOS 15+ MUST support MTLResidencySet so
        // real hardware never skips residency verification silently. Paravirtualized
        // macOS VMs (e.g., CI runners using Apple Paravirtual device) do not support
        // MTLResidencySet and must fail closed with zero pinned bytes or leaked sets.
        if !Self.isParavirtualGPU {
            #expect(CBv2ParameterResidency.supportsMetalResidencySets)
        }
        let supportsResidency = CBv2ParameterResidency.supportsMetalResidencySets

        // 2. Enable via test override: direct prepare/release MUST register and cleanly tear down
        //    on physical GPUs, or fail closed cleanly on paravirtual VMs.
        CBv2ParameterResidency.enabledOverrideForTesting = true
        let initialReleases = CBv2ParameterResidency.releaseCount
        for cycle in 1 ... 3 {
            let provider = SyntheticResidentProvider(count: 4, elementsPerTensor: 16_384)
            let key = provider.residentParameterKey
            CBv2ParameterResidency.prepare([provider])
            if supportsResidency {
                #expect(CBv2ParameterResidency.activeRegistrationCount == 1)
                #expect(CBv2ParameterResidency.activeResidencySetCount >= 1)
            } else {
                #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
                #expect(CBv2ParameterResidency.activeResidencySetCount == 0)
                #expect(CBv2ParameterResidency.lockedByteCount == 0)
            }
            CBv2ParameterResidency.release(key: key)
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
            #expect(CBv2ParameterResidency.activeResidencySetCount == 0)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
            if supportsResidency {
                #expect(CBv2ParameterResidency.releaseCount == initialReleases + cycle)
            }
        }

        // 3. Hard byte cap MUST reject allocations exceeding the configured cap.
        CBv2ParameterResidency.maxBytesOverrideForTesting = 4096
        do {
            let oversized = SyntheticResidentProvider(count: 2, elementsPerTensor: 16_384)
            let keys = CBv2ParameterResidency.acquire([oversized])
            #expect(keys.isEmpty)
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
        }
        CBv2ParameterResidency.maxBytesOverrideForTesting = nil

        // 4. Real EngineV2 multi-engine ref-counted lease & shutdown() teardown.
        do {
            let base = MuseGlimmerDFlashTinyTarget(seed: 0xE1E2)
            let sharedTarget = ResidentEngineTarget(base: base, count: 4, elementsPerTensor: 16_384)
            let kinds = base.layerKinds
            let backend1 = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 64 << 20, maxPrefillChunk: Fixture.chunk,
                    segmentSizeBytes: 64 << 10,
                    layerDTypes: Array(repeating: .float32, count: kinds.count)))
            let backend2 = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 64 << 20, maxPrefillChunk: Fixture.chunk,
                    segmentSizeBytes: 64 << 10,
                    layerDTypes: Array(repeating: .float32, count: kinds.count)))
            let engine1 = EngineV2(
                model: sharedTarget, layerKinds: kinds, backend: backend1,
                cacheProvider: CBv2LayerCacheBank(caches: backend1.makeLayerCaches()),
                schedulerConfig: .init(
                    maxConcurrentRequests: 1, maxBatchedTokensPerStep: Fixture.chunk,
                    prefillChunkSize: Fixture.chunk, maxWaiting: 2, enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0))
            let expectedActive = supportsResidency ? 1 : 0
            #expect(CBv2ParameterResidency.activeRegistrationCount == expectedActive)

            let engine2 = EngineV2(
                model: sharedTarget, layerKinds: kinds, backend: backend2,
                cacheProvider: CBv2LayerCacheBank(caches: backend2.makeLayerCaches()),
                schedulerConfig: .init(
                    maxConcurrentRequests: 1, maxBatchedTokensPerStep: Fixture.chunk,
                    prefillChunkSize: Fixture.chunk, maxWaiting: 2, enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0))
            #expect(CBv2ParameterResidency.activeRegistrationCount == expectedActive)

            // Shutting down engine1 leaves engine2's lease active (on supported devices).
            await engine1.shutdown()
            #expect(CBv2ParameterResidency.activeRegistrationCount == expectedActive)

            // Shutting down engine2 drops the final lease and tears down residency + mlock.
            await engine2.shutdown()
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
            #expect(CBv2ParameterResidency.activeResidencySetCount == 0)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
        }

        // 5. MuseGlimmerDFlashDraftModel deinit releases any residency bound to it.
        do {
            let cfg = try Fixture.drafterConfiguration()
            var draftModel: MuseGlimmerDFlashDraftModel? = try MuseGlimmerDFlashFixture.model(
                cfg, seed: 77, dtype: .float32)
            if let m = draftModel {
                let target = MuseGlimmerDFlashTinyTarget(seed: 0xD3F1)
                let drafter = try MuseGlimmerDFlashDrafter(target: target, model: m)
                CBv2ParameterResidency.prepare([drafter])
                #expect(
                    CBv2ParameterResidency.activeRegistrationCount == (supportsResidency ? 1 : 0))
            }
            draftModel = nil
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
            #expect(CBv2ParameterResidency.activeResidencySetCount == 0)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
        }
    }

    @Test
    func onePassPagedAttentionMatchesTwoPassReferenceDecode() throws {
        defer { PagedOnePassAttention.enabledOverrideForTesting = nil }
        let kvHeads = 2
        let queryHeads = 32
        let headDim = 128
        let kind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 64 << 20, maxPrefillChunk: 64,
                segmentSizeBytes: 512 << 10, layerDTypes: [.bfloat16]))
        let states = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 0, maxLength: 128)
        defer { backend.release(states) }
        let row = try #require(states[0] as? PagedSequenceKV)
        let group = backend.pool.group(row.groupKey)

        // Populate 48 context tokens across 3 pages.
        let ctxLen = 48
        let kCtx = MuseGlimmerFixture.hostTensor([kvHeads, ctxLen, headDim], seed: 1001)
            .asType(.bfloat16)
        let vCtx = MuseGlimmerFixture.hostTensor([kvHeads, ctxLen, headDim], seed: 1002)
            .asType(.bfloat16)
        eval(kCtx, vCtx)
        row.write(keys: kCtx, values: vCtx)
        eval(group.writeFence)

        let q = MuseGlimmerFixture.hostTensor([1, queryHeads, headDim], seed: 1003)
            .asType(.bfloat16)
        eval(q)
        let scale = 1.0 / Float(headDim).squareRoot()
        let params = MLXArray([Float(0), scale, 0, 0, 0, 0, 0, 0])
        let desc = PagedSegmentDispatchPlan.Row(
            pages: row.table,
            info: row.seqInfoRow(attending: (start: 0, length: ctxLen)),
            identity: .init(serial: row.serial, tableVersion: row.tableVersion))
        let dispatchCache = PagedSegmentDispatchCache()

        // Confirm one-pass eligibility for Muse Glimmer's GQA=16, D=128 shape.
        let gqa = queryHeads / kvHeads
        let nsg = try #require(
            PagedAttentionKernel.simdgroupsPerThreadgroup(headDim: headDim, gqa: gqa))
        #expect(
            PagedOnePassAttention.eligible(
                headDim: headDim, gqa: gqa, simdgroups: nsg, partitions: 1, rows: 1,
                dynTree: false) != nil)

        PagedOnePassAttention.enabledOverrideForTesting = true
        let onePass = PagedSegmentAttention.decode(
            queries: q, newKeys: nil, newValues: nil, group: group, rows: [desc],
            sinks: nil, params: params, softcap: false, source: backend.pool.kernelSource,
            dispatchCache: dispatchCache)
        PagedOnePassAttention.enabledOverrideForTesting = false
        let twoPass = PagedSegmentAttention.decode(
            queries: q, newKeys: nil, newValues: nil, group: group, rows: [desc],
            sinks: nil, params: params, softcap: false, source: backend.pool.kernelSource,
            dispatchCache: dispatchCache)
        eval(onePass, twoPass)

        let a = onePass.asType(.float32).asArray(Float.self)
        let b = twoPass.asType(.float32).asArray(Float.self)
        #expect(a.count == b.count && !a.isEmpty)
        let differingBits = zip(a, b).reduce(0) {
            $0 + ($1.0.bitPattern == $1.1.bitPattern ? 0 : 1)
        }
        #expect(differingBits == 0, "one-pass vs 2-pass differed in \(differingBits) elements")
    }

    @Test
    func copySlotsInPlaceCompactsSameAndCrossSegmentSlotsBitForBit() throws {
        let pageSize = 16
        let kvHeads = 2
        let headDim = 64
        let kind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: 4)
        // Small segmentSizeBytes forces multiple segments so we test both same-segment
        // and cross-segment slot compaction in one pool.
        let bytesPerPage = 2 * kvHeads * pageSize * headDim * MemoryLayout<Float>.size
        let pagesPerSegment = 2
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 64 << 20, maxPrefillChunk: 64,
                segmentSizeBytes: bytesPerPage * pagesPerSegment,
                layerDTypes: [.float32]))
        let states = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 0, maxLength: 64)
        defer { backend.release(states) }
        let row = try #require(states[0] as? PagedSequenceKV)
        let group = backend.pool.group(row.groupKey)

        // Write 64 distinct deterministic K/V tokens across 4 pages (2 segments).
        let totalTokens = 64
        let keys = MLXArray(
            (0 ..< (kvHeads * totalTokens * headDim)).map { Float($0 + 1) },
            [kvHeads, totalTokens, headDim])
        let values = MLXArray(
            (0 ..< (kvHeads * totalTokens * headDim)).map { Float(-($0 + 1)) },
            [kvHeads, totalTokens, headDim])
        eval(keys, values)
        row.write(keys: keys, values: values)
        eval(group.writeFence)
        #expect(row.table.count >= 4)

        // Pick one same-segment copy (page 0 slot 3 -> page 0 slot 1) and one
        // cross-segment copy (page 3 slot 2 -> page 0 slot 2).
        let slotA = Int32(row.table[0]) * Int32(pageSize) + 3
        let dstA = Int32(row.table[0]) * Int32(pageSize) + 1
        let slotB = Int32(row.table[3]) * Int32(pageSize) + 2
        let dstB = Int32(row.table[0]) * Int32(pageSize) + 2

        PagedSegmentTransfers.copySlotsInPlace(group: group, pairs: [(slotA, dstA), (slotB, dstB)])
        eval(group.writeFence)

        // Read back the full logical sequence via snapshot() and verify bit-for-bit parity.
        let snap = row.snapshot()
        eval(snap.keys, snap.values)

        let outK = snap.keys.squeezed(axis: 0)
        let outV = snap.values.squeezed(axis: 0)

        // Logical slot 1 must equal original slot 3 (same-segment copy).
        #expect(
            allClose(outK[0..., 1, 0...], keys[0..., 3, 0...], rtol: 0, atol: 0).item(Bool.self))
        #expect(
            allClose(outV[0..., 1, 0...], values[0..., 3, 0...], rtol: 0, atol: 0).item(Bool.self))

        // Logical slot 2 must equal original slot 3*16 + 2 = 50 (cross-segment copy).
        #expect(
            allClose(outK[0..., 2, 0...], keys[0..., 50, 0...], rtol: 0, atol: 0).item(Bool.self))
        #expect(
            allClose(outV[0..., 2, 0...], values[0..., 50, 0...], rtol: 0, atol: 0).item(Bool.self))

        // Untouched slot 0 must remain identical.
        #expect(
            allClose(outK[0..., 0, 0...], keys[0..., 0, 0...], rtol: 0, atol: 0).item(Bool.self))
        #expect(
            allClose(outV[0..., 0, 0...], values[0..., 0, 0...], rtol: 0, atol: 0).item(Bool.self))
    }

    @Test
    func acceptanceStateKeepsFullDepthWithoutContestCeilingThrottle() {
        // Drive CBv2MTPRequestAcceptanceState through 12 consecutive 100%-accepted rounds
        // (8 committed tokens/round, well above the removed contest 5x acceptanceCeiling cap)
        // and verify it stays out of low-acceptance regime and keeps the full declared depth.
        let maxDraft = CBv2MTPConfig.testedMaxDraftTokens
        var state = CBv2MTPRequestAcceptanceState(flatPrior: 1.0)
        for _ in 0 ..< 12 {
            state.observe(
                draftedDepth: maxDraft, acceptedDepth: maxDraft, rejectionObserved: false)
            state.observeCommitted(draftedDepth: maxDraft, committedTokens: maxDraft + 1)
        }
        #expect(!state.inLowAcceptanceRegime)
        let selected = CBv2MTPMarginalDepthPolicy.fixedWindowDepth(
            offeredDepth: maxDraft,
            remainingTokens: 256,
            verificationLimit: maxDraft,
            acceptanceProbabilities: state.probabilities)
        #expect(selected == maxDraft)
    }
}
