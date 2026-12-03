// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Spy wrapper around `MuseGlimmerDFlashTinyTarget` conforming to
/// `CBv2FusedVerifyReadoutForwarding` so tests can verify when the engine
/// enters vs. bypasses the fused top-two verify readout fast path.
private final class FusedReadoutSpyTarget: CBv2MTPPrefillSteppableModel,
    CBv2MTPPolicyTopTwoProviding, CBv2FusedVerifyReadoutForwarding,
    CBv2HistoricalAttentionCheckpointProviding
{
    let base: MuseGlimmerDFlashTinyTarget
    private(set) var fusedTopTwoCalls = 0
    private(set) var fullLogitsVerifyCalls = 0
    private(set) var plainForwardCalls = 0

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
        return base.forwardWithHidden(tokens: tokens, caches: caches)
    }

    func fusedVerifyForwardScoredWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
        -> (
            topTwoIDs: MLXArray, topTwoValues: MLXArray, nonFinite: MLXArray, lastHidden: MLXArray
        )?
    {
        fusedTopTwoCalls += 1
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
/// - `B > 1` batched speculative fallbacks matching solo `B = 1` runs.
/// - Full-logits fallback whenever `temperature > 0`, `logitBias`, penalties,
///   or `topLogprobs > 0` (including `> 2`) are requested.
/// - Clean `mlock` + `MTLResidencySet` release on model/drafter unload and
///   `EngineV2.shutdown()` across repeated reloads.
/// - `PagedSegmentTransfers.copySlotsInPlace` same-segment and cross-segment
///   KV byte parity plus prefix-cache checkpoint parity.
/// - Stripped contest throttling (`acceptanceCeiling` absent).
@Suite(.serialized, .tags(.integration))
struct MuseGlimmerChallengeOptimizationsTests {
    typealias Fixture = MuseGlimmerDFlashEngineFixture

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

        // 1. Greedy without bias/penalties/logprobs MUST use the fused top-two fast path.
        let greedyBase = try await runBaseline(Fixture.greedy, id: 101)
        let (greedySpec, greedySpy) = try await runSpeculative(Fixture.greedy, id: 101)
        #expect(greedySpec.tokens == greedyBase.tokens)
        #expect(greedySpy.fusedTopTwoCalls > 0)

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
    func batchedSpeculativeDecodeWithB2AndB3MatchesSoloRuns() async throws {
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
        let kinds = target.layerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 256 << 20, maxPrefillChunk: Fixture.chunk,
                segmentSizeBytes: 64 << 10,
                layerDTypes: Array(repeating: .float32, count: kinds.count)))
        let drafter = try Fixture.drafter(
            target: target,
            settings: .init(maximumSpeculativeRows: 3))
        let engine = EngineV2(
            model: target, layerKinds: kinds, backend: backend,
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
        await engine.shutdown()
        #expect(backend.bytesReserved == 0 && backend.bytesWired == 0)
    }

    @Test
    func parameterResidencyReleasesMlockAndMetalResidencySetsAcrossReloads() throws {
        let initialReleases = CBv2ParameterResidency.releaseCount

        // Cycles 1-3: direct register -> active -> release(key:) verifying zero leaks.
        for _ in 0 ..< 3 {
            let provider = SyntheticResidentProvider(count: 4, elementsPerTensor: 16_384)
            let key = provider.residentParameterKey
            CBv2ParameterResidency.prepare([provider])
            let wasTracked = CBv2ParameterResidency.activeRegistrationCount > 0
            CBv2ParameterResidency.release(key: key)
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
            #expect(CBv2ParameterResidency.activeResidencySetCount == 0)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
            if wasTracked {
                #expect(CBv2ParameterResidency.releaseCount > initialReleases)
            }
        }

        // Cycle 4: ref-counted EngineV2 leases via acquire/releaseLeases.
        do {
            let provider = SyntheticResidentProvider(count: 2, elementsPerTensor: 16_384)
            let keys1 = CBv2ParameterResidency.acquire([provider])
            let keys2 = CBv2ParameterResidency.acquire([provider])
            let hadRegistration = CBv2ParameterResidency.activeRegistrationCount > 0
            CBv2ParameterResidency.releaseLeases(keys1)
            if hadRegistration {
                // One lease still held: must remain active until final engine releases.
                #expect(CBv2ParameterResidency.activeRegistrationCount == 1)
            }
            CBv2ParameterResidency.releaseLeases(keys2)
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
            #expect(CBv2ParameterResidency.activeResidencySetCount == 0)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
        }

        // Cycle 5: MuseGlimmerDFlashDraftModel deinit releases any residency bound to it.
        do {
            let cfg = try Fixture.drafterConfiguration()
            var draftModel: MuseGlimmerDFlashDraftModel? = try MuseGlimmerDFlashFixture.model(
                cfg, seed: 77, dtype: .float32)
            if let m = draftModel {
                let target = MuseGlimmerDFlashTinyTarget(seed: 0xD3F1)
                let drafter = try MuseGlimmerDFlashDrafter(target: target, model: m)
                CBv2ParameterResidency.prepare([drafter])
            }
            draftModel = nil
            #expect(CBv2ParameterResidency.activeRegistrationCount == 0)
            #expect(CBv2ParameterResidency.activeResidencySetCount == 0)
            #expect(CBv2ParameterResidency.lockedByteCount == 0)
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
    func depthControllerDoesNotThrottleHighAcceptanceRounds() {
        // Confirm contest-only acceptanceCeiling (5x cap) is absent: 100% acceptance
        // keeps the full declared draft depth (`testedMaxDraftTokens == 7`) without
        // throttling below 7.
        let maxDraft = CBv2MTPConfig.testedMaxDraftTokens
        let fullProbs = Array(repeating: 1.0, count: maxDraft)
        let selected = CBv2MTPMarginalDepthPolicy.fixedWindowDepth(
            offeredDepth: maxDraft,
            remainingTokens: 256,
            verificationLimit: maxDraft,
            acceptanceProbabilities: fullProbs)
        #expect(selected == maxDraft)

        let controller = CBv2MTPDepthController(maxDepth: maxDraft, fixedDepth: maxDraft)
        let decision = controller.select(plannedDecodeRows: 1, canSpeculate: true)
        #expect(decision.depth == maxDraft)
    }
}
