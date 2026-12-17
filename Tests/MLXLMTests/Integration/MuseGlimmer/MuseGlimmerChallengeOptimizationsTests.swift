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
            #expect(CBv2ParameterResidency.residentByteCount == 0)
        }
    }

    @Test
    func parameterResidencyCapEnforcedWhenMlockFails() throws {
        defer {
            CBv2ParameterResidency.enabledOverrideForTesting = nil
            CBv2ParameterResidency.maxBytesOverrideForTesting = nil
            CBv2ParameterResidency.simulateMlockFailureForTesting = false
        }

        let supportsResidency = CBv2ParameterResidency.supportsMetalResidencySets
        if !Self.isParavirtualGPU {
            #expect(supportsResidency)
        }

        // Each provider holds 2 * 16_384 Float32 elements = 131_072 bytes (page-aligned).
        // Set the cumulative residency cap so exactly one provider fits, then simulate
        // `mlock` failure so `lockedByteCount` stays 0 while Metal residency sets remain active.
        let oneProviderBytes = 2 * 16_384 * MemoryLayout<Float>.stride
        CBv2ParameterResidency.enabledOverrideForTesting = true
        CBv2ParameterResidency.simulateMlockFailureForTesting = true
        CBv2ParameterResidency.maxBytesOverrideForTesting = oneProviderBytes

        let provider1 = SyntheticResidentProvider(count: 2, elementsPerTensor: 16_384)
        let provider2 = SyntheticResidentProvider(count: 2, elementsPerTensor: 16_384)

        let keys1 = CBv2ParameterResidency.acquire([provider1])
        defer { CBv2ParameterResidency.releaseLeases(keys1) }

        if supportsResidency {
            #expect(keys1.count == 1)
            #expect(CBv2ParameterResidency.activeRegistrationCount == 1)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
            #expect(CBv2ParameterResidency.residentByteCount == oneProviderBytes)

            // Second provider MUST be rejected by the cap even though `lockedByteCount == 0`.
            let keys2 = CBv2ParameterResidency.acquire([provider2])
            defer { CBv2ParameterResidency.releaseLeases(keys2) }
            #expect(keys2.isEmpty)
            #expect(CBv2ParameterResidency.activeRegistrationCount == 1)
            #expect(CBv2ParameterResidency.residentByteCount == oneProviderBytes)

            // Releasing provider1 frees the budget so provider2 can now register.
            CBv2ParameterResidency.releaseLeases(keys1)
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
            #expect(CBv2ParameterResidency.residentByteCount == 0)

            let keys2AfterRelease = CBv2ParameterResidency.acquire([provider2])
            defer { CBv2ParameterResidency.releaseLeases(keys2AfterRelease) }
            #expect(keys2AfterRelease.count == 1)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
            #expect(CBv2ParameterResidency.residentByteCount == oneProviderBytes)
        } else {
            #expect(keys1.isEmpty)
            #expect(CBv2ParameterResidency.residentByteCount == 0)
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
                segmentSizeBytes: 2 << 20, layerDTypes: [.bfloat16]))
        // Unwarmed geometries MUST NOT qualify for one-pass attention without explicit warm().
        PagedOnePassAttention.enabledOverrideForTesting = nil
        #expect(
            !PagedOnePassAttention.isQualified(
                dtype: .bfloat16, queryHeads: 16, kvHeads: 4, headDim: 256, pageSize: 16,
                softcap: false))

        let scale = 1.0 / Float(headDim).squareRoot()
        let params = MLXArray([Float(0), scale, 0, 0, 0, 0, 0, 0])
        let gqa = queryHeads / kvHeads
        let nsg = try #require(
            PagedAttentionKernel.simdgroupsPerThreadgroup(headDim: headDim, gqa: gqa))

        // Verify bit-for-bit parity across 1-partition (48), 2-partition (300), and
        // 3-partition (600) contexts.
        for ctxLen in [48, 300, 600] {
            let states = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 0, maxLength: ctxLen + 64)
            defer { backend.release(states) }
            let row = try #require(states[0] as? PagedSequenceKV)
            let group = backend.pool.group(row.groupKey)

            let kCtx = MuseGlimmerFixture.hostTensor(
                [kvHeads, ctxLen, headDim], seed: UInt64(1000 + ctxLen)
            ).asType(.bfloat16)
            let vCtx = MuseGlimmerFixture.hostTensor(
                [kvHeads, ctxLen, headDim], seed: UInt64(2000 + ctxLen)
            ).asType(.bfloat16)
            eval(kCtx, vCtx)
            row.write(keys: kCtx, values: vCtx)
            eval(group.writeFence)

            let q = MuseGlimmerFixture.hostTensor(
                [1, queryHeads, headDim], seed: UInt64(3000 + ctxLen)
            ).asType(.bfloat16)
            eval(q)
            let desc = PagedSegmentDispatchPlan.Row(
                pages: row.table,
                info: row.seqInfoRow(attending: (start: 0, length: ctxLen)),
                identity: .init(serial: row.serial, tableVersion: row.tableVersion))
            let dispatchCache = PagedSegmentDispatchCache()
            let parts = (ctxLen + 255) / 256
            #expect(
                PagedOnePassAttention.eligible(
                    headDim: headDim, gqa: gqa, simdgroups: nsg, partitions: parts, rows: 1,
                    dynTree: false) != nil)

            PagedOnePassAttention.enabledOverrideForTesting = true
            let onePass = PagedSegmentAttention.decode(
                queries: q, newKeys: nil, newValues: nil, group: group, rows: [desc],
                sinks: nil, params: params, softcap: false, source: backend.pool.kernelSource,
                dispatchCache: dispatchCache, allowOnePass: true)
            PagedOnePassAttention.enabledOverrideForTesting = false
            let twoPass = PagedSegmentAttention.decode(
                queries: q, newKeys: nil, newValues: nil, group: group, rows: [desc],
                sinks: nil, params: params, softcap: false, source: backend.pool.kernelSource,
                dispatchCache: dispatchCache, allowOnePass: false)
            eval(onePass, twoPass)

            let a = onePass.asType(.float32).asArray(Float.self)
            let b = twoPass.asType(.float32).asArray(Float.self)
            #expect(a.count == b.count && !a.isEmpty)
            let differingBits = zip(a, b).reduce(0) {
                $0 + ($1.0.bitPattern == $1.1.bitPattern ? 0 : 1)
            }
            #expect(
                differingBits == 0,
                "one-pass vs 2-pass differed in \(differingBits) elements at ctxLen=\(ctxLen)")
        }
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

    /// Full-width (`hiddenSize = 1536 > 1024`, `headDim = 128`, `layers = 20 > midTrunkFlushLayer`)
    /// mixed FP8/NVFP4/Dense + NVFP4 `lmHead` greedy DFlash parity reproducer.
    @Test
    func fullWidthFusedVerifyMatchesTargetGreedyParity() async throws {
        let layers = 20
        let hidden = 1536
        let intermediate = 2048
        let window = 64
        let taps = [1, 5, 9, 13, 17]
        let checkpoint = try MuseGlimmerTinyCheckpoint(
            layers: layers, hidden: hidden, intermediate: intermediate, window: window,
            order: [.fp8, .nvfp4, .dense], head: .nvfp4, dtype: .bfloat16)
        let written = try checkpoint.write()
        defer { try? FileManager.default.removeItem(at: written.directory) }
        let model = try MuseGlimmerInstallation.stage(
            configuration: checkpoint.configuration, source: try written.source(),
            dtype: .bfloat16, activationOverflow: .museGlimmer
        ).model
        model.mtpHiddenLayerIDs = taps
        try model.setRowExactWindows(true)
        model.prefillChunkAlignment = 32

        let dflashConfig = try MuseGlimmerDFlashConfiguration(
            hiddenSize: hidden, intermediateSize: 512,
            hiddenLayers: 5, attentionHeads: 12, kvHeads: 4, headDimensions: 128, blockSize: 16,
            maskTokenID: 95, targetLayerIDs: taps, slidingWindow: 544, rmsNormEps: 1e-5,
            ropeTheta: 500_000)
        let draftModel = try MuseGlimmerDFlashFixture.model(
            dflashConfig, seed: 11, dtype: .bfloat16)
        let drafter = try MuseGlimmerDFlashDrafter(
            target: model, model: draftModel,
            settings: .verifying(
                model, maximumSpeculativeRows: 1, batchesVerifyColumnsAsDecodeRows: true))

        func makeEngine(_ withDrafter: MuseGlimmerDFlashDrafter?) throws -> EngineV2 {
            let backend = try PagedKVBackend(
                layerKinds: model.cbv2LayerKinds,
                config: .init(
                    capacityBytes: 256 << 20, dtype: model.activationDType, maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 512, segmentSizeBytes: 1 << 20,
                    layerDTypes: model.kvStorageDTypes))
            let caches = backend.makeLayerCaches()
            return EngineV2(
                model: MuseGlimmerCBv2Adapter(model), layerKinds: model.cbv2LayerKinds,
                backend: backend, cacheProvider: CBv2LayerCacheBank(caches: caches),
                schedulerConfig: .init(
                    maxConcurrentRequests: 1, maxBatchedTokensPerStep: 32,
                    prefillChunkSize: 32, soloPrefillStripeTokens: 32, maxWaiting: 2,
                    enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: withDrafter,
                mtpConfig: CBv2MTPConfig(
                    enabled: withDrafter != nil, maxDraftTokens: 7, maxSpeculativeBatch: 1,
                    fixedDraftTokens: nil, verificationMode: .rectangularExact,
                    maxAutomaticRectangularTokens: 16))
        }

        let prompt = MuseGlimmerFixture.tokens(48, vocabulary: 96, salt: 7).map(Int.init)
        let sampling = CBv2SamplingParams(temperature: 0)

        let targetEngine = try makeEngine(nil)
        let targetResult = await cbv2SchedCollect(
            try targetEngine.submit(
                CBv2Request(id: .init(1), promptTokens: prompt, sampling: sampling, maxTokens: 160))
        )
        await targetEngine.shutdown()

        let dflashEngine = try makeEngine(drafter)
        let dflashResult = await cbv2SchedCollect(
            try dflashEngine.submit(
                CBv2Request(id: .init(2), promptTokens: prompt, sampling: sampling, maxTokens: 160))
        )
        await dflashEngine.shutdown()

        #expect(targetResult.tokens.count == 160)
        #expect(dflashResult.tokens == targetResult.tokens)
    }

    @Test
    func verifyFusedQKBitExactness() throws {
        let heads = 32
        let kvHeads = 2
        let headDim = 128
        let eps: Float = 1e-5
        let theta: Float = 500_000.0
        let qkNorm = MuseGlimmerUnitRMSNorm(eps: eps)
        let rope = RoPE(dimensions: headDim, traditional: false, base: theta, scale: 1.0)
        for qkScaleFactor: Float in [1.0, 0.75, 3.87] {
            for length in [1, 2, 4, 8] {
                for off in [0, 48, 63, 64, 70, 512, 1025] {
                    let qRaw =
                        (MLXRandom.normal(
                            [1, length, heads * headDim],
                            key: MLXRandom.key(UInt64(1000 + off * 17 + length))) * 4.0)
                        .asType(.bfloat16)
                    let kRaw =
                        (MLXRandom.normal(
                            [1, length, kvHeads * headDim],
                            key: MLXRandom.key(UInt64(2000 + off * 17 + length))) * 4.0)
                        .asType(.bfloat16)
                    let offsets = MLXArray([Int32(off)])
                    eval(qRaw, kRaw, offsets)

                    var refQ = qkNorm(qRaw.reshaped(1, length, heads, headDim))
                    refQ = (refQ.asType(.float32) * qkScaleFactor).asType(.bfloat16)
                        .transposed(0, 2, 1, 3)
                    var refK = qkNorm(kRaw.reshaped(1, length, kvHeads, headDim))
                        .transposed(0, 2, 1, 3)
                    refQ = rope(refQ, offset: offsets)
                    refK = rope(refK, offset: offsets)

                    let fusedNoRope = VerifyFusedQK.apply(
                        queries: qRaw, keys: kRaw, heads: heads, kvHeads: kvHeads, headDim: headDim,
                        eps: eps, queryScale: qkScaleFactor, ropeBase: nil, offsets: nil)
                    var refQNoRope = qkNorm(qRaw.reshaped(1, length, heads, headDim))
                    refQNoRope = (refQNoRope.asType(.float32) * qkScaleFactor).asType(.bfloat16)
                        .transposed(0, 2, 1, 3)
                    eval(refQNoRope, fusedNoRope.queries)
                    let qDiffNoRope = sum(
                        fusedNoRope.queries.view(dtype: .uint16) .!= refQNoRope.view(dtype: .uint16)
                    ).item(Int.self)
                    #expect(
                        qDiffNoRope == 0,
                        "NO-ROPE qDiff=\(qDiffNoRope) scale=\(qkScaleFactor) length=\(length) off=\(off)"
                    )

                    let fused = VerifyFusedQK.apply(
                        queries: qRaw, keys: kRaw, heads: heads, kvHeads: kvHeads, headDim: headDim,
                        eps: eps, queryScale: qkScaleFactor, ropeBase: theta, offsets: offsets)

                    eval(refQ, refK, fused.queries, fused.keys)
                    let qDiff = sum(
                        fused.queries.view(dtype: .uint16) .!= refQ.view(dtype: .uint16)
                    ).item(Int.self)
                    let kDiff = sum(
                        fused.keys.view(dtype: .uint16) .!= refK.view(dtype: .uint16)
                    ).item(Int.self)
                    #expect(
                        qDiff == 0,
                        "qDiff=\(qDiff) scale=\(qkScaleFactor) length=\(length) off=\(off)")
                    #expect(
                        kDiff == 0,
                        "kDiff=\(kDiff) scale=\(qkScaleFactor) length=\(length) off=\(off)")
                }
            }
        }

        // Also verify `VerifyFusedQK.applyAndWrite` (the direct-to-paged-pool write kernel)
        // matches reference Q, K, and V bit-for-bit across both RoPE and non-RoPE layers.
        let pageSize = 16
        let kind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: heads)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 16 << 20, dtype: .bfloat16, maxPrefillChunk: 32,
                nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20,
                layerDTypes: [.bfloat16]))
        for ropeBase: Float? in [theta, nil] {
            let states = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 0, maxLength: 64)
            let caches = backend.makeLayerCaches()
            defer {
                eval(caches.flatMap { $0.innerState() })
                for cache in caches { cache.setRows([]) }
                backend.release(states)
            }
            let row = try #require(states[0] as? PagedSequenceKV)
            caches[0].setRows([row])
            let length = 8
            let qRaw =
                (MuseGlimmerFixture.hostTensor(
                    [1, length, heads * headDim], seed: 301) * 2.5).asType(.bfloat16)
            let kRaw =
                (MuseGlimmerFixture.hostTensor(
                    [1, length, kvHeads * headDim], seed: 302) * 2.5).asType(.bfloat16)
            let vRaw =
                (MuseGlimmerFixture.hostTensor(
                    [1, length, kvHeads * headDim], seed: 303) * 2.5).asType(.bfloat16)
            let offsets = MLXArray([Int32(0)])
            eval(qRaw, kRaw, vRaw, offsets)

            let bank = CBv2LayerCacheBank(caches: caches)
            let direct = try #require(
                bank.withMTPRectangularVerification(columnsAsRows: true) {
                    caches[0].prepareSingleRowDirectVerifyWrite(count: length, dtype: .bfloat16)
                })
            let writtenQ = VerifyFusedQK.applyAndWrite(
                queries: qRaw, keys: kRaw, values: vRaw,
                heads: heads, kvHeads: kvHeads, headDim: headDim,
                eps: eps, queryScale: 0.75, ropeBase: ropeBase, offsets: offsets,
                target: direct
            ).transposed(0, 2, 1, 3)
            eval([writtenQ] + caches[0].innerState())
            let snap = row.snapshot()
            eval(snap.keys, snap.values)

            var refQ = qkNorm(qRaw.reshaped(1, length, heads, headDim))
            refQ = (refQ.asType(.float32) * Float(0.75)).asType(.bfloat16).transposed(0, 2, 1, 3)
            var refK = qkNorm(kRaw.reshaped(1, length, kvHeads, headDim)).transposed(0, 2, 1, 3)
            let refV = vRaw.reshaped(1, length, kvHeads, headDim).transposed(0, 2, 1, 3)
            if ropeBase != nil {
                refQ = rope(refQ, offset: offsets)
                refK = rope(refK, offset: offsets)
            }
            eval(refQ, refK, refV)

            let qDiff = sum(writtenQ.view(dtype: .uint16) .!= refQ.view(dtype: .uint16))
                .item(Int.self)
            let kDiff = sum(snap.keys.view(dtype: .uint16) .!= refK.view(dtype: .uint16))
                .item(Int.self)
            let vDiff = sum(snap.values.view(dtype: .uint16) .!= refV.view(dtype: .uint16))
                .item(Int.self)
            #expect(qDiff == 0, "applyAndWrite qDiff=\(qDiff) rope=\(ropeBase != nil)")
            #expect(kDiff == 0, "applyAndWrite kDiff=\(kDiff) rope=\(ropeBase != nil)")
            #expect(vDiff == 0, "applyAndWrite vDiff=\(vDiff) rope=\(ropeBase != nil)")
        }
    }

    @Test
    func fusedVerifyScoredNilFallbackDoesNotMutateKVCache() throws {
        let taps = [1, 3]
        let checkpoint = try MuseGlimmerTinyCheckpoint(
            layers: 4, hidden: 1536, intermediate: 2048, window: 64,
            order: [.fp8, .nvfp4], head: .nvfp4, dtype: .bfloat16)
        let written = try checkpoint.write()
        defer { try? FileManager.default.removeItem(at: written.directory) }
        let model = try MuseGlimmerInstallation.stage(
            configuration: checkpoint.configuration, source: try written.source(),
            dtype: .bfloat16, activationOverflow: .museGlimmer
        ).model
        model.mtpHiddenLayerIDs = taps

        let backend = try PagedKVBackend(
            layerKinds: model.cbv2LayerKinds,
            config: .init(
                capacityBytes: 64 << 20, dtype: model.activationDType, maxPrefillChunk: 32,
                nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20,
                layerDTypes: model.kvStorageDTypes))
        let states = try backend.makeSequenceState(
            layerKinds: model.cbv2LayerKinds, promptLength: 0, maxLength: 64)
        let caches = backend.makeLayerCaches()
        defer {
            eval(caches.flatMap { $0.innerState() })
            for cache in caches { cache.setRows([]) }
            backend.release(states)
        }
        for (layer, cache) in caches.enumerated() {
            cache.setRows([try #require(states[layer])])
        }
        let adapter = MuseGlimmerCBv2Adapter(model)
        let bank = CBv2LayerCacheBank(caches: caches)

        func lengths() -> [Int] {
            caches.map(\.offset)
        }

        // 1. With row-exact windows disabled (`exactWindows == false`), the scored fast path
        //    MUST return `nil` without mutating any layer cache offset.
        try model.setRowExactWindows(false)
        let tokens8 = MLXArray(Array(Int32(0) ..< Int32(8)), [1, 8])
        let nilResult = bank.withMTPRectangularVerification(columnsAsRows: true) {
            adapter.fusedVerifyForwardScoredWithHidden(tokens: tokens8, caches: caches)
        }
        #expect(nilResult == nil)
        #expect(lengths().allSatisfy { $0 == 0 })

        // 2. With row-exact windows enabled and > maximumRows (9 > 8), it MUST also return
        //    `nil` without mutating any layer cache offset.
        try model.setRowExactWindows(true)
        let tokens9 = MLXArray(Array(Int32(0) ..< Int32(9)), [1, 9])
        let overWidthResult = bank.withMTPRectangularVerification(columnsAsRows: true) {
            adapter.fusedVerifyForwardScoredWithHidden(tokens: tokens9, caches: caches)
        }
        #expect(overWidthResult == nil)
        #expect(lengths().allSatisfy { $0 == 0 })

        // 3. When preconditions hold (or VERIFY_PROJ=0 returns nil cleanly before trunk),
        //    length must be either 0 (returned nil) or 8 (returned scored result),
        //    never mutated on a nil return.
        let liveResult = bank.withMTPRectangularVerification(columnsAsRows: true) {
            adapter.fusedVerifyForwardScoredWithHidden(tokens: tokens8, caches: caches)
        }
        if let scored = liveResult {
            eval(
                [scored.topTwoIDs, scored.topTwoValues, scored.nonFinite, scored.lastHidden]
                    + caches.flatMap { $0.innerState() })
            #expect(lengths().allSatisfy { $0 == 8 })
        } else {
            #expect(lengths().allSatisfy { $0 == 0 })
        }
    }

    @Test
    func memoryHygieneDefaultsAndVerifyCacheEviction() throws {
        let checkpoint = try MuseGlimmerTinyCheckpoint(
            layers: 2, hidden: 1536, intermediate: 2048, window: 64,
            order: [.fp8, .nvfp4], head: .nvfp4, dtype: .bfloat16)
        let written = try checkpoint.write()
        defer { try? FileManager.default.removeItem(at: written.directory) }
        var model: MuseGlimmerTextModel? = try MuseGlimmerInstallation.stage(
            configuration: checkpoint.configuration, source: try written.source(),
            dtype: .bfloat16, activationOverflow: .museGlimmer
        ).model
        let adapter = MuseGlimmerCBv2Adapter(try #require(model))

        // Target prefill must use MLX's default command-buffer limits (`nil`) rather than
        // inflating prefill memory with an unbounded megabytes cap.
        #expect(adapter.prefillCommandBufferLimits == nil)

        // 4-bit drafter requantization is opt-in so default 8-bit acceptance is preserved.
        if ProcessInfo.processInfo.environment["DARKBLOOM_DFLASH_REQUANT_4BIT"] != "1" {
            #expect(!MuseGlimmerDFlashDrafter.requantize8BitEnabled)
        }

        // Calling `cbv2Capabilities` on a target-only adapter should not crash or require
        // verify warmup, and `deinit` must cleanly evict static verify plan caches.
        let caps = adapter.cbv2Capabilities
        #expect(caps.supportsMTP)
        try model?.setRowExactWindows(true)
        model?.warmVerifyFastPaths()
        model = nil
        _ = adapter
    }

    /// Compares dynamic-tree verify rounds directly against serial greedy target decode,
    /// verifies the `CBV2_TREE_LOW=0` kill-switch cleanly disables tree verify rounds,
    /// and verifies `DARKBLOOM_CBV2_PAGED_PTOK_TARGET > 0` disables tree verify rather than
    /// falling back to linear column decode attention with tree metadata active.
    @Test
    func dynamicTreeVerifyMatchesSerialGreedyAndHonorsKillSwitch() async throws {
        defer {
            CBv2DraftRegime.verifyTreeModeOverrideForTesting = nil
            CBv2DraftRegime.dynamicTreeEnabledOverrideForTesting = nil
            PagedAttentionKernel.partitionTargetOverrideForTesting = nil
        }

        let layers = 6
        let hidden = 1536
        let intermediate = 2048
        let window = 64
        let vocab = 256
        let taps = [1, 2, 3, 4, 5]
        var textConfig = MuseGlimmerFixture.pagedText(
            window: window, layers: layers, hidden: hidden, intermediate: intermediate)
        textConfig["vocab_size"] = vocab
        let model = try MuseGlimmerFixture.model(textConfig, dtype: .bfloat16)
        model.mtpHiddenLayerIDs = taps
        try model.setRowExactWindows(true)
        model.prefillChunkAlignment = 32

        let dflashConfig = try MuseGlimmerDFlashConfiguration(
            hiddenSize: hidden, intermediateSize: 512,
            hiddenLayers: 5, attentionHeads: 12, kvHeads: 4, headDimensions: 128, blockSize: 16,
            maskTokenID: vocab - 1, targetLayerIDs: taps, slidingWindow: 544, rmsNormEps: 1e-5,
            ropeTheta: 500_000)
        let draftModel = try MuseGlimmerDFlashFixture.model(
            dflashConfig, seed: 29, dtype: .bfloat16)
        let drafter = try MuseGlimmerDFlashDrafter(
            target: model, model: draftModel,
            settings: .verifying(
                model, maximumSpeculativeRows: 1, batchesVerifyColumnsAsDecodeRows: true))

        func run(
            drafter: MuseGlimmerDFlashDrafter?, id: UInt64
        ) async throws -> (tokens: [Int], dynTreeCalls: Int, treeRounds: Int, branchHits: Int) {
            let backend = try PagedKVBackend(
                layerKinds: model.cbv2LayerKinds,
                config: .init(
                    capacityBytes: 256 << 20, dtype: model.activationDType, maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 512, segmentSizeBytes: 1 << 20,
                    layerDTypes: model.kvStorageDTypes))
            let caches = backend.makeLayerCaches()
            let engine = EngineV2(
                model: MuseGlimmerCBv2Adapter(model), layerKinds: model.cbv2LayerKinds,
                backend: backend, cacheProvider: CBv2LayerCacheBank(caches: caches),
                schedulerConfig: .init(
                    maxConcurrentRequests: 1, maxBatchedTokensPerStep: 32,
                    prefillChunkSize: 32, soloPrefillStripeTokens: 32, maxWaiting: 2,
                    enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: drafter,
                mtpConfig: CBv2MTPConfig(
                    enabled: drafter != nil, maxDraftTokens: 7, maxSpeculativeBatch: 1,
                    fixedDraftTokens: 7, verificationMode: .rectangularExact,
                    maxAutomaticRectangularTokens: 16))
            let prompt = MuseGlimmerFixture.tokens(48, vocabulary: vocab, salt: 19).map(Int.init)
            let result = await cbv2SchedCollect(
                try engine.submit(
                    CBv2Request(
                        id: .init(id), promptTokens: prompt,
                        sampling: CBv2SamplingParams(temperature: 0), maxTokens: 48)))
            let dynCalls = caches.map(\.mtpDynamicTreeAttentionCallsForTesting).reduce(0, +)
            let metrics = engine.mtpMetricsSnapshot()
            await engine.shutdown()
            return (
                result.tokens,
                dynCalls,
                metrics?.dynamicTreeVerificationRounds ?? 0,
                metrics?.dynamicTreeBranchHits ?? 0
            )
        }

        // 1. Serial greedy baseline (no drafter).
        let serial = try await run(drafter: nil, id: 1)
        #expect(serial.tokens.count == 48)
        #expect(serial.dynTreeCalls == 0)

        // 2. Dynamic tree verify enabled: random drafter enters low-acceptance regime,
        //    must execute dynamic-tree verify rounds, and must match serial greedy exactly.
        PagedAttentionKernel.partitionTargetOverrideForTesting = 0
        CBv2DraftRegime.verifyTreeModeOverrideForTesting = 1
        CBv2DraftRegime.dynamicTreeEnabledOverrideForTesting = true
        let withTree = try await run(drafter: drafter, id: 2)
        #expect(withTree.dynTreeCalls > 0, "expected dynamic tree verify rounds to execute")
        #expect(withTree.treeRounds > 0, "expected dynamicTreeVerificationRounds > 0")
        #expect(withTree.tokens == serial.tokens)

        // 3. Kill-switch (`CBV2_TREE_LOW=0`): must execute zero dynamic-tree verify rounds
        //    and still match serial greedy exactly.
        CBv2DraftRegime.verifyTreeModeOverrideForTesting = 0
        let treeKilled = try await run(drafter: drafter, id: 3)
        #expect(treeKilled.dynTreeCalls == 0, "CBV2_TREE_LOW=0 must disable dynamic tree verify")
        #expect(treeKilled.treeRounds == 0)
        #expect(treeKilled.tokens == serial.tokens)

        // 4. Adaptive PTOK (`DARKBLOOM_CBV2_PAGED_PTOK_TARGET > 0`): columns-as-rows and
        //    direct-verify attention return nil when adaptive PTOK is active, so dynamic
        //    tree verification MUST be disabled (0 tree rounds) while preserving greedy parity.
        CBv2DraftRegime.verifyTreeModeOverrideForTesting = 1
        CBv2DraftRegime.dynamicTreeEnabledOverrideForTesting = true
        PagedAttentionKernel.partitionTargetOverrideForTesting = 64
        let withAdaptivePTOK = try await run(drafter: drafter, id: 4)
        #expect(
            withAdaptivePTOK.dynTreeCalls == 0,
            "DARKBLOOM_CBV2_PAGED_PTOK_TARGET > 0 must disable dynamic tree verify")
        #expect(withAdaptivePTOK.treeRounds == 0)
        #expect(withAdaptivePTOK.tokens == serial.tokens)
    }

    /// Exercises a real non-chain tree branch acceptance (`dynamicTreeBranchHits > 0`)
    /// including paged KV slot compaction, verifying exact greedy token parity against
    /// serial target decode.
    @Test
    func dynamicTreeVerifyAcceptsNonChainBranchAndMatchesSerialGreedy() async throws {
        defer {
            CBv2DraftRegime.verifyTreeModeOverrideForTesting = nil
            CBv2DraftRegime.dynamicTreeEnabledOverrideForTesting = nil
            PagedAttentionKernel.partitionTargetOverrideForTesting = nil
        }

        let layers = 6
        let hidden = 1536
        let intermediate = 2048
        let window = 64
        let vocab = 256
        let taps = [1, 2, 3, 4, 5]
        var textConfig = MuseGlimmerFixture.pagedText(
            window: window, layers: layers, hidden: hidden, intermediate: intermediate)
        textConfig["vocab_size"] = vocab
        let model = try MuseGlimmerFixture.model(textConfig, dtype: .bfloat16)
        // Concentrate both target and drafter top-k proposals onto an 8-token active
        // subset of the 256-token vocabulary so secondary tree leaves deterministically
        // match the target's greedy argmax while keeping acceptance in the low regime.
        if let head = model.lmHead as? Linear {
            let active = head.weight[0 ..< 8, 0...] * Float(8.0)
            let inactive = head.weight[8 ..< vocab, 0...] * Float(0.01)
            let concentrated = concatenated([active, inactive], axis: 0).asType(.bfloat16)
            eval(concentrated)
            model.update(parameters: .unflattened(["lm_head.weight": concentrated]))
        }
        model.mtpHiddenLayerIDs = taps
        try model.setRowExactWindows(true)
        model.prefillChunkAlignment = 32

        let dflashConfig = try MuseGlimmerDFlashConfiguration(
            hiddenSize: hidden, intermediateSize: 512,
            hiddenLayers: 5, attentionHeads: 12, kvHeads: 4, headDimensions: 128, blockSize: 16,
            maskTokenID: vocab - 1, targetLayerIDs: taps, slidingWindow: 544, rmsNormEps: 1e-5,
            ropeTheta: 500_000)
        let draftModel = try MuseGlimmerDFlashFixture.model(
            dflashConfig, seed: 41, dtype: .bfloat16)
        let drafter = try MuseGlimmerDFlashDrafter(
            target: model, model: draftModel,
            settings: .verifying(
                model, maximumSpeculativeRows: 1, batchesVerifyColumnsAsDecodeRows: true))

        func run(
            drafter: MuseGlimmerDFlashDrafter?, id: UInt64
        ) async throws -> (tokens: [Int], treeRounds: Int, branchHits: Int) {
            let backend = try PagedKVBackend(
                layerKinds: model.cbv2LayerKinds,
                config: .init(
                    capacityBytes: 256 << 20, dtype: model.activationDType, maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 512, segmentSizeBytes: 1 << 20,
                    layerDTypes: model.kvStorageDTypes))
            let caches = backend.makeLayerCaches()
            let engine = EngineV2(
                model: MuseGlimmerCBv2Adapter(model), layerKinds: model.cbv2LayerKinds,
                backend: backend, cacheProvider: CBv2LayerCacheBank(caches: caches),
                schedulerConfig: .init(
                    maxConcurrentRequests: 1, maxBatchedTokensPerStep: 32,
                    prefillChunkSize: 32, soloPrefillStripeTokens: 32, maxWaiting: 2,
                    enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: drafter,
                mtpConfig: CBv2MTPConfig(
                    enabled: drafter != nil, maxDraftTokens: 7, maxSpeculativeBatch: 1,
                    fixedDraftTokens: 7, verificationMode: .rectangularExact,
                    maxAutomaticRectangularTokens: 16))
            let prompt = MuseGlimmerFixture.tokens(48, vocabulary: vocab, salt: 23).map(Int.init)
            let result = await cbv2SchedCollect(
                try engine.submit(
                    CBv2Request(
                        id: .init(id), promptTokens: prompt,
                        sampling: CBv2SamplingParams(temperature: 0), maxTokens: 96)))
            let metrics = engine.mtpMetricsSnapshot()
            await engine.shutdown()
            return (
                result.tokens,
                metrics?.dynamicTreeVerificationRounds ?? 0,
                metrics?.dynamicTreeBranchHits ?? 0
            )
        }

        let serial = try await run(drafter: nil, id: 1)
        #expect(serial.tokens.count == 96)

        PagedAttentionKernel.partitionTargetOverrideForTesting = 0
        CBv2DraftRegime.verifyTreeModeOverrideForTesting = 1
        CBv2DraftRegime.dynamicTreeEnabledOverrideForTesting = true
        let withTree = try await run(drafter: drafter, id: 2)
        #expect(withTree.treeRounds > 0, "expected dynamic tree verify rounds to execute")
        #expect(
            withTree.branchHits > 0,
            "expected at least one non-chain tree branch to be accepted and compacted")
        #expect(withTree.tokens == serial.tokens)
    }

    @Test("VerifyFusedNorms bit-exactness at 30B width=6656 against MuseGlimmerFusion")
    func verifyFusedNormsWidth6656BitExactness() throws {
        let width = 6656
        let eps1: Float = 1e-8
        let eps2: Float = 1e-5
        let key = MLXRandom.key(777)
        let keys = MLXRandom.split(key: key, into: 6)
        let w1 = (MLXRandom.normal([width], key: keys[0]) * 0.25).asType(.bfloat16)
        let w2 = (MLXRandom.normal([width], key: keys[1]) * 0.25).asType(.bfloat16)
        let eps1Arr = MLXArray(eps1)
        let eps2Arr = MLXArray(eps2)
        eval(w1, w2, eps1Arr, eps2Arr)

        for scale in [Float(1e-4), 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0] {
            for rows in [1, 4, 8] {
                let residual = (MLXRandom.normal([1, rows, width], key: keys[2]) * scale).asType(
                    .bfloat16)
                let x = (MLXRandom.normal([1, rows, width], key: keys[3]) * scale).asType(.bfloat16)
                eval(residual, x)

                let refH = MuseGlimmerFusion.addCenteredRMSNorm([residual, x, w1, eps1Arr])[0]
                let refY = MuseGlimmerFusion.centeredRMSNorm([refH, w2, eps2Arr])[0]
                let (fastH, fastY) = VerifyFusedNorms.fusedAddNormNorm(
                    residual: residual, x: x, w1: w1, eps1: eps1, w2: w2, eps2: eps2, fastVec: true)
                let (slowH, slowY) = VerifyFusedNorms.fusedAddNormNorm(
                    residual: residual, x: x, w1: w1, eps1: eps1, w2: w2, eps2: eps2, fastVec: false
                )
                eval(refH, refY, fastH, fastY, slowH, slowY)

                let diffFastH = sum(fastH.view(dtype: .uint16) .!= refH.view(dtype: .uint16)).item(
                    Int.self)
                let diffFastY = sum(fastY.view(dtype: .uint16) .!= refY.view(dtype: .uint16)).item(
                    Int.self)
                let diffSlowH = sum(slowH.view(dtype: .uint16) .!= refH.view(dtype: .uint16)).item(
                    Int.self)
                let diffSlowY = sum(slowY.view(dtype: .uint16) .!= refY.view(dtype: .uint16)).item(
                    Int.self)

                #expect(
                    diffFastH == 0 && diffFastY == 0 && diffSlowH == 0 && diffSlowY == 0,
                    "scale=\(scale) rows=\(rows): diffFastH=\(diffFastH) diffFastY=\(diffFastY) diffSlowH=\(diffSlowH) diffSlowY=\(diffSlowY)"
                )
            }
        }
    }

    @Test("cbv2FusedReadoutTopTwoAndNonFinite matches BF16 softcapped readout on saturation ties")
    func fusedReadoutTopTwoSoftcapTieExactness() throws {
        let vocab = 202_048
        let mult: Float = 0.19611613513818404
        for cap: Float in [20.0, 1.0, 0.0] {
            var rawVals = [Float](repeating: -10.0, count: vocab)
            rawVals[1161] = 116.0
            rawVals[4440] = 118.0
            rawVals[38] = 123.0
            rawVals[1574] = 124.0
            let raw = MLXArray(rawVals, [1, 1, vocab]).asType(.bfloat16)
            eval(raw)

            var refLogits = raw * mult
            if cap > 0 {
                refLogits = tanh(refLogits / cap) * cap
            }
            let refTop = cbv2TopTwoRows(refLogits)
            let got = cbv2FusedReadoutTopTwoAndNonFinite(raw, outputMultiplier: mult, softcap: cap)
            eval(refTop.ids, refTop.values, got.ids, got.values, got.nonFinite)

            let refIDs = refTop.ids.asArray(Int32.self)
            let gotIDs = got.ids.asArray(Int32.self)
            let refV = refTop.values.asArray(Float.self)
            let gotV = got.values.asArray(Float.self)
            #expect(
                gotIDs == refIDs && gotV.map(\.bitPattern) == refV.map(\.bitPattern),
                "cap=\(cap): refIDs=\(refIDs) gotIDs=\(gotIDs) refV=\(refV) gotV=\(gotV)")
        }

        // Also sweep all 65,536 finite/non-finite BF16 bit patterns in chunks of 4,096
        // through `cbv2FusedReadoutTopTwoAndNonFinite` vs MLX `outputLogits` + `cbv2TopTwoRows`.
        let allBits = MLXArray((0 ..< 65_536).map(UInt16.init)).view(dtype: .bfloat16)
            .reshaped([1, 16, 4_096])
        let cap: Float = 20.0
        var refAll = allBits * mult
        refAll = tanh(refAll / cap) * cap
        let refTopAll = cbv2TopTwoRows(refAll)
        let refNF = isNaN(sum(refAll - refAll, axes: [2])).asType(.int32)
        let gotAll = cbv2FusedReadoutTopTwoAndNonFinite(
            allBits, outputMultiplier: mult, softcap: cap)
        eval(refTopAll.ids, refTopAll.values, refNF, gotAll.ids, gotAll.values, gotAll.nonFinite)
        #expect(gotAll.ids.asArray(Int32.self) == refTopAll.ids.asArray(Int32.self))
        #expect(
            gotAll.values.asArray(Float.self).map(\.bitPattern)
                == refTopAll.values.asArray(Float.self).map(\.bitPattern))
        #expect(gotAll.nonFinite.asArray(Int32.self) == refNF.asArray(Int32.self))
    }

    @Test(
        "PagedLayerCache refuses dynamic-tree linear fallback via writeValidation instead of trapping"
    )
    func pagedLayerCacheRefusesDynamicTreeLinearFallbackWithoutTrapping() throws {
        let kinds = [CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 2, queryHeads: 4)]
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 4 << 20, dtype: .bfloat16, maxPrefillChunk: 32,
                nominalMaxSequenceLength: 64, segmentSizeBytes: 2 << 20))
        let states = try backend.makeSequenceState(
            layerKinds: kinds, promptLength: 0, maxLength: 64)
        let cache = backend.makeLayerCaches()[0]
        defer {
            cache.setRows([])
            backend.release(states)
        }
        let row = try #require(states[0] as? PagedSequenceKV)
        cache.setRows([row])
        cache.mtpSerializesRectangularAttention = true
        cache.mtpBatchesRectangularColumnsAsRows = false
        cache.mtpBatchesRectangularAttention = false

        let q = MLXArray.zeros([1, 4, 3, 64], dtype: .bfloat16)
        let k = MLXArray.zeros([1, 2, 3, 64], dtype: .bfloat16)
        let v = MLXArray.zeros([1, 2, 3, 64], dtype: .bfloat16)
        let treeMeta = MLXArray([Int32](repeating: 0, count: 9))
        eval(q, k, v, treeMeta)

        let ctx = CBv2DraftRegime.RoundContext(
            lowAcceptance: true,
            xnorDraftHeadEligible: false,
            activeDynamicTreeK: 3,
            activeDynamicTreeMeta: treeMeta)
        let output = CBv2DraftRegime.withRoundContext(ctx) {
            cache.updateAndAttend(queries: q, keys: k, values: v, scale: 0.125, sinks: nil)
        }
        eval(output)
        #expect(output.shape == q.shape)
        #expect(backend.pool.writeValidation.isFaulted)
        #expect(throws: (any Error).self) {
            try backend.pool.writeValidation.check()
        }
    }
}
