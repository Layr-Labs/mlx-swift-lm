// Copyright © 2026 Eigen Labs.

import MLX
import Testing

@testable import MLXLMCommon

/// A multi-row rectangular verify round with a drafter that commits accepted
/// prefixes per row: one row accepts the draft while its neighbour rejects it,
/// so the round commits different widths, counts one split, and keeps the
/// common-width target tokens.
@Suite("Gemma 4 MTP per-row width split", .serialized)
struct Gemma4MTPRowWidthSplitTests {
    private static let kind = CBv2LayerKind(
        attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)

    /// Scores `(token + 1) % 32` through real attention caches.
    private final class TriggerModel: CBv2SteppableModel, @unchecked Sendable {
        static let vocabulary = 32

        func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
            let b = tokens.dim(0)
            let n = tokens.dim(1)
            var hidden = tokens.asType(.float32).reshaped([b, 1, n, 1]) / Float(Self.vocabulary)
            for cache in caches {
                let kind = cache.kind
                let output = cache.updateAndAttend(
                    queries: MLXArray.zeros([b, kind.queryHeads, n, kind.headDim]),
                    keys: broadcast(hidden, to: [b, kind.kvHeads, n, kind.headDim]),
                    values: broadcast(hidden, to: [b, kind.kvHeads, n, kind.valueHeadDim]),
                    scale: 0.125, sinks: nil)
                hidden = mean(output, axes: [1, 3], keepDims: true)
            }
            let ids = MLXArray(Int32(0) ..< Int32(Self.vocabulary))
            let next = ((tokens + 1) % Self.vocabulary).expandedDimensions(axis: -1)
            return which(ids .== next, Float(10), Float(-10))
                + 0 * hidden.reshaped([b, n, 1])
        }
    }

    private final class Target: CBv2MTPSteppableModel {
        let model = TriggerModel()
        let mtpCaptureLayers: CBv2MTPCaptureLayers? = .init(full: 0, sliding: 0)
        var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(self) }

        func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
            model.forward(tokens: tokens, caches: caches)
        }

        func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
            -> (logits: MLXArray, lastHidden: MLXArray)
        {
            (forward(tokens: tokens, caches: caches), tokens.asType(.float32)[0..., 0..., .newAxis])
        }
    }

    private final class SplitDrafter: CBv2MTPDrafter {
        private final class Capture: CBv2MTPPreparedCapture {}
        let mtpTargetIdentity: ObjectIdentifier?
        let commitsAcceptedPrefixPerRow: Bool

        init(target: Target, perRow: Bool) {
            mtpTargetIdentity = ObjectIdentifier(target)
            commitsAcceptedPrefixPerRow = perRow
        }

        func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Capture() }

        // `TriggerModel` predicts `token + 1`. Row 0 proposes exactly that and
        // is accepted; row 1 proposes `token + 2` and is rejected.
        func draftStep(
            tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
        ) -> (tokens: MLXArray, hidden: MLXArray) {
            let flat = tokens.reshaped([-1])
            let offsets = (0 ..< flat.dim(0)).map { Int32($0 % 2 == 0 ? 1 : 2) }
            let proposed = (flat + MLXArray(offsets)) % 32
            return (proposed.reshaped(tokens.shape), hidden)
        }
    }

    private func makeEngine(perRow: Bool) -> EngineV2 {
        let target = Target()
        let kind = Self.kind
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 8 << 20, kvDType: .float32))
        return EngineV2(
            model: target, layerKinds: [kind], backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: [kind]),
            sampler: CBv2DefaultSampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 16, maxWaiting: 4),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: SplitDrafter(target: target, perRow: perRow),
            mtpConfig: .init(
                enabled: true, maxDraftTokens: 1, maxSpeculativeBatch: 2,
                fixedDraftTokens: 1, verificationMode: .rectangular))
    }

    private func submitTogether(_ requests: [CBv2Request], to engine: EngineV2) throws
        -> [AsyncStream<CBv2Event>]
    {
        let loop = engine.loopForTesting
        loop.onEngineQueueSync { loop.suspendStepExecutionAtCountForTesting = loop.stepCount }
        defer { loop.onEngineQueueSync { loop.suspendStepExecutionAtCountForTesting = nil } }
        return try requests.map { try engine.submit($0) }
    }

    @Test(.timeLimit(.minutes(2)))
    func perRowSplitCommitsDifferentWidthsAndKeepsExactTokens() async throws {
        let requests = [
            CBv2Request(
                id: CBv2RequestID(1), promptTokens: [20, 21],
                sampling: .init(temperature: 0), maxTokens: 8),
            CBv2Request(
                id: CBv2RequestID(2), promptTokens: [10, 11],
                sampling: .init(temperature: 0), maxTokens: 8),
        ]
        var outputs: [Bool: [[Int]]] = [:]
        var splits: [Bool: Int] = [:]
        var accepted: [Bool: Int] = [:]
        for perRow in [false, true] {
            let engine = makeEngine(perRow: perRow)
            let streams = try submitTogether(requests, to: engine)
            let first = await cbv2SchedCollect(streams[0])
            let second = await cbv2SchedCollect(streams[1])
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(first.tokens == Array(22 ..< 30))
            #expect(second.tokens == Array(12 ..< 20))
            #expect(metrics.rounds >= 1, "no MTP round ran")
            #expect(metrics.rectangularVerificationRounds > 0)
            splits[perRow] = metrics.rowWidthSplitSteps
            accepted[perRow] = metrics.acceptedTokens
            outputs[perRow] = [first.tokens, second.tokens]
        }
        #expect(splits[false] == 0)
        #expect((splits[true] ?? 0) > 0, "per-row widths were never committed")
        // `acceptedTokens` counts drafts observed accepted per verify round, not
        // the committed width: the common-width run takes more one-token rounds
        // (5), while the per-row run commits row 0's two tokens at once and
        // finishes in fewer rounds (4). Exact counts pin the scheduling
        // semantics without treating accepted observations as a split signal.
        #expect(accepted[false] == 5)
        #expect(accepted[true] == 4)
        #expect(outputs[true] == outputs[false])
    }
}
