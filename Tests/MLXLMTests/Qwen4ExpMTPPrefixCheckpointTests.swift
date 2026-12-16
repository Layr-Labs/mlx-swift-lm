import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Qwen4 MTP trusted prefix checkpoint", .serialized)
struct Qwen4ExpMTPPrefixCheckpointTests {
    // Shared by media-cache tests so target-only restoration uses the same
    // established production assistant fixture, not a second mock drafter.
    func fixture() throws -> Qwen4ExpInlineMTPAssistant {
        try fixture(modelType: "qwen4_exp_text", primeTokenLimit: nil, maxPositionEmbeddings: 128)
    }

    func fixture(
        modelType: String, primeTokenLimit: Int?, maxPositionEmbeddings: Int = 128,
        skipColdPromptReplay: Bool? = nil
    ) throws -> Qwen4ExpInlineMTPAssistant {
        var args = Qwen4ExpTextConfiguration()
        args.modelType = modelType
        args.hiddenSize = 32
        args.hiddenLayers = 1
        args.attentionHeads = 2
        args.kvHeads = 1
        args.headDim = 16
        args.linearNumValueHeads = 2
        args.linearNumKeyHeads = 1
        args.linearKeyHeadDim = 8
        args.linearValueHeadDim = 8
        args.vocabularySize = 64
        args.maxPositionEmbeddings = maxPositionEmbeddings
        args.fullAttentionInterval = 1
        args.layerTypes = ["qwen_sparse_attention"]
        args.hcCount = 2
        args.hcLowrank = 8
        args.pleLayerIds = []
        args.pleEmbedDim = 32
        args.indexerNHeads = 2
        args.indexerKVHeads = 1
        args.indexerHeadDim = 8
        args.indexerBudget = 16
        args.indexerCompressRatio = 4
        args.numExperts = 1
        args.numExpertsPerTok = 1
        args.sharedExpertIntermediateSize = 16
        args.moeIntermediateSize = 16
        args.mropeSection = [2, 1, 1]
        args.partialRotaryFactor = 0.25
        args.mtpNumHiddenLayers = 1
        let target = Qwen4ExpTextModel(args)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: args,
            blockSize: 3, target: target, verificationMode: .rectangularExact,
            skipColdPromptReplay: skipColdPromptReplay, primeTokenLimit: primeTokenLimit,
            checkpointGPU: "Apple M5", checkpointEnvironment: [:])
        // Drain random initializer graphs before accumulating test forwards.
        eval(target.parameters(), assistant.parameters())
        return assistant
    }

    private func observation() -> CBv2MTPCommittedTargetObservation {
        .init(
            tokens: MLXArray([Int32(1), 2, 3, 4]).reshaped([1, 4]),
            hidden: MLXArray((0 ..< 256).map { Float($0) / 100 }, [1, 4, 64]).asType(.bfloat16))
    }

    private func draft(
        _ assistant: Qwen4ExpInlineMTPAssistant, _ state: any CBv2MTPRequestState,
        seed: Int32 = 5, carry: MLXArray? = nil
    )
        -> (tokens: [Int32], hidden: [UInt32])
    {
        let output = assistant.draftStep(
            tokens: MLXArray([seed]).reshaped([1, 1]),
            hidden: carry ?? observation().hidden[0..., 3 ..< 4, 0...], shortlist: nil,
            requestState: state)
        eval([output.tokens, output.hidden] + assistant.evaluationTargets(for: state))
        return (
            output.tokens.asArray(Int32.self), output.hidden.asArray(Float.self).map(\.bitPattern)
        )
    }

    @Test func restoredHistoryMatchesColdDraftAndDoesNotShareMutableCache() throws {
        let assistant = try fixture()
        let donor = assistant.makeRequestState()
        let observed = observation()
        assistant.observeCommittedTarget(observed, requestState: donor)
        let checkpoint = try #require(
            assistant.capturePrefixCheckpoint(requestState: donor, targetInputCount: 4))
        eval(checkpoint.evaluationTargets)
        let warm = try #require(assistant.restorePrefixCheckpoint(checkpoint))
        let sibling = try #require(assistant.restorePrefixCheckpoint(checkpoint))
        #expect(warm.committedInputCount == 3 && sibling.committedInputCount == 3)
        let expected = draft(assistant, donor)
        let actual = draft(assistant, warm)
        #expect(expected.tokens == actual.tokens && expected.hidden == actual.hidden)
        #expect(sibling.stagedInputCount == 0 && sibling.committedInputCount == 3)
        #expect(assistant.capturePrefixCheckpoint(requestState: warm, targetInputCount: 4) == nil)
        assistant.discardRound(requestState: donor)
        assistant.discardRound(requestState: warm)
        // Discard drops speculative head writes, but preserves the canonical
        // seed transition (token 5). The next round must supply NEW token 6,
        // not replay token 5 and accidentally test duplicate input history.
        let reference = assistant.makeRequestState()
        assistant.observeCommittedTarget(observed, requestState: reference)
        let nextHidden =
            MLXArray.ones([1, 1, 64], dtype: .bfloat16) * MLXArray(Float(0.5)).asType(.bfloat16)
        assistant.observeCommittedTarget(
            .init(
                tokens: MLXArray([Int32(5)]).reshaped([1, 1]),
                hidden: nextHidden), requestState: reference)
        #expect(warm.committedInputCount == reference.committedInputCount)
        let next = draft(assistant, warm, seed: 6, carry: nextHidden)
        let referenceNext = draft(assistant, reference, seed: 6, carry: nextHidden)
        #expect(next.tokens == referenceNext.tokens && next.hidden == referenceNext.hidden)
        for state in [donor, warm, sibling, reference] {
            assistant.discardRound(requestState: state)
            assistant.releaseRequestState(state)
            #expect(state.materializedBytes == 0)
        }
        #expect(assistant.capturePrefixCheckpoint(requestState: donor, targetInputCount: 4) == nil)
    }

    @Test func serializedHistoryRebindsToFreshAssistantWithoutRecomputingIt() throws {
        let assistant = try fixture()
        let donor = assistant.makeRequestState()
        assistant.observeCommittedTarget(observation(), requestState: donor)
        let checkpoint = try #require(
            assistant.capturePrefixCheckpoint(requestState: donor, targetInputCount: 4))
        let arrays = try #require(assistant.encodePrefixCheckpoint(checkpoint))
        let payload = arrays.map { ($0.asData().data, $0.shape, $0.dtype) }
        assistant.releaseRequestState(donor)
        let other = try fixture()
        #expect(other.restorePrefixCheckpoint(checkpoint) == nil)
        #expect(other.encodePrefixCheckpoint(checkpoint) == nil)
        #expect(other.prefixCheckpointCodecID == assistant.prefixCheckpointCodecID)
        let imported = payload.map { MLXArray($0.0, $0.1, dtype: $0.2) }
        eval(imported)
        let decoded = try #require(
            other.decodePrefixCheckpoint(tensors: imported, prefixTokens: [1, 2, 3, 4]))
        let warm = try #require(other.restorePrefixCheckpoint(decoded))
        let cold = other.makeRequestState()
        other.observeCommittedTarget(observation(), requestState: cold)
        let expected = draft(other, cold)
        let actual = draft(other, warm)
        #expect(actual.tokens == expected.tokens && actual.hidden == expected.hidden)
        for state in [warm, cold] {
            other.discardRound(requestState: state)
            other.releaseRequestState(state)
        }
    }

    @Test func malformedForeignAndUnevaluatedHistoryIsRefused() throws {
        let assistant = try fixture()
        let state = assistant.makeRequestState()
        assistant.observeCommittedTarget(observation(), requestState: state)
        let other = try fixture()
        #expect(other.capturePrefixCheckpoint(requestState: state, targetInputCount: 4) == nil)
        #expect(assistant.capturePrefixCheckpoint(requestState: state, targetInputCount: 3) == nil)
        #expect(assistant.prefixCheckpointTensorDescriptors(targetInputCount: 1) == nil)
        #expect(assistant.prefixCheckpointTensorDescriptors(targetInputCount: 129) == nil)
        let checkpoint = try #require(
            assistant.capturePrefixCheckpoint(requestState: state, targetInputCount: 4))
        let arrays = try #require(assistant.encodePrefixCheckpoint(checkpoint))
        eval(arrays)
        #expect(
            assistant.decodePrefixCheckpoint(tensors: arrays, prefixTokens: [1, 2, 3, 9]) == nil)
        #expect(
            assistant.decodePrefixCheckpoint(tensors: arrays, prefixTokens: [64, 2, 3, 4]) == nil)
        #expect(
            assistant.decodePrefixCheckpoint(
                tensors: Array(arrays.dropLast()), prefixTokens: [1, 2, 3, 4]) == nil)
        let wrongDType = [arrays[0].asType(.float32), arrays[1], arrays[2]]
        #expect(
            assistant.decodePrefixCheckpoint(tensors: wrongDType, prefixTokens: [1, 2, 3, 4]) == nil
        )
        let lazy = MLX.where(MLXArray(true), arrays[1], arrays[1])
        #expect(try lazy.evaluatedBufferInfo() == nil)
        #expect(
            assistant.decodePrefixCheckpoint(
                tensors: [arrays[0], lazy, arrays[2]], prefixTokens: [1, 2, 3, 4]) == nil)
        #expect(try lazy.evaluatedBufferInfo() == nil)
        assistant.releaseRequestState(state)
    }

    @Test func unprimedAndPrimedSnapshotsPreserveDefaultCarryPolicyExactly() throws {
        let assistant = try fixture()
        let donor = assistant.makeRequestState()
        assistant.observeCommittedTarget(observation(), requestState: donor)
        let snapshot = try assistant.snapshotRequestState(donor)
        let restored = try assistant.restoreRequestState(from: snapshot)
        let expected = draft(assistant, donor)
        let actual = draft(assistant, restored)
        #expect(expected.tokens == actual.tokens && expected.hidden == actual.hidden)
        for state in [donor, restored] {
            assistant.finalizeRound(
                requestState: state, confirmedInputTokens: 1,
                committedDraftTokens: MLXArray.zeros([1, 0], dtype: .int32),
                committedTargetHidden: MLXArray.zeros([1, 0, 64], dtype: .bfloat16))
        }
        let primed = try assistant.snapshotRequestState(donor)
        #expect(primed.cacheLayers[0].offset == 1 && primed.logicalInputBase == 3)
        #expect(primed.committedInputCount == 4)
        let resumed = try assistant.restoreRequestState(from: primed)
        let next = draft(assistant, donor, seed: 6)
        let resumedNext = draft(assistant, resumed, seed: 6)
        #expect(next.tokens == resumedNext.tokens && next.hidden == resumedNext.hidden)
        for state in [donor, restored, resumed] {
            assistant.discardRound(requestState: state)
            assistant.releaseRequestState(state)
        }
    }

    private func observation(range: Range<Int>) -> CBv2MTPCommittedTargetObservation {
        let tokens = MLXArray(range.map { Int32($0 % 64) }).reshaped([1, range.count])
        let hidden = MLXArray(
            (range.lowerBound * 64 ..< range.upperBound * 64).map { Float($0 % 41) / 100 },
            [1, range.count, 64]
        ).asType(.bfloat16)
        return .init(tokens: tokens, hidden: hidden)
    }

    @Test func restoredHostHistoryBridgesTheFirstSuffixObservation() throws {
        let assistant = try fixture(modelType: "qwen4_moe_text", primeTokenLimit: 8)
        let donor = assistant.makeRequestState()
        assistant.observeCommittedTarget(observation(range: 63 ..< 87), requestState: donor)
        let checkpoint = try #require(assistant.capturePrefixCheckpoint(
            requestState: donor, targetInputCount: 24))
        let restored = try #require(assistant.restorePrefixCheckpoint(checkpoint)
            as? Qwen4ExpInlineMTPAssistant.RequestState)
        defer {
            assistant.releaseRequestState(restored)
            assistant.releaseRequestState(donor)
        }
        let prefix = [63] + Array(0 ... 22)
        assistant.restoreHostHistory(prefix[...], requestState: restored)
        assistant.observeCommittedHostTokens(prefix[1 ... 12], startingAt: 24, requestState: restored)
        #expect(restored.maximumHostToken == 63)
        if assistant.usesContextCopy {
            #expect(restored.contextCopy?.count == 36)
            #expect(restored.contextCopy?.propose(limit: 3) == [12, 13, 14])
        }
    }

    @Test func v2BoundedTailCheckpointCapsSizeAndMatchesColdDraft() throws {
        // Default qwen4_moe codec caps tail descriptors to 512 tokens
        // (8 MiB at A3B's 8192 bf16 width vs 3.13 GiB full history at 200K).
        let moeDefault = try fixture(
            modelType: "qwen4_moe_text", primeTokenLimit: nil, maxPositionEmbeddings: 262_144)
        #expect(moeDefault.primeTokenLimit == 512)
        #expect(
            moeDefault.prefixCheckpointCodecID == "qwen4-hc-residual-tail-v2:rectangular_exact:512")
        let longDescriptors = try #require(
            moeDefault.prefixCheckpointTensorDescriptors(targetInputCount: 200_000))
        #expect(longDescriptors[0].shape == [1, 512, 64])
        #expect(longDescriptors[1].shape == [1, 512])
        #expect(longDescriptors[2].shape == [1, 1, 64])
        let a3bWidth = 4 * 2048
        #expect(512 * a3bWidth * 2 == 8 * 1024 * 1024)

        let assistant = try fixture(
            modelType: "qwen4_moe_text", primeTokenLimit: 8, skipColdPromptReplay: false)
        #expect(
            assistant.prefixCheckpointCodecID == "qwen4-hc-residual-tail-v2:rectangular_exact:8")
        let donor = assistant.makeRequestState()
        let firstChunk = observation(range: 0 ..< 12)
        let secondChunk = observation(range: 12 ..< 24)
        assistant.observeCommittedTarget(firstChunk, requestState: donor)
        assistant.observeCommittedTarget(secondChunk, requestState: donor)
        let typedDonor = try #require(donor as? Qwen4ExpInlineMTPAssistant.RequestState)
        #expect(typedDonor.backlogInputCount == 8)
        #expect(typedDonor.logicalInputBase == 15)
        #expect(typedDonor.committedInputCount == 23)

        let checkpoint = try #require(
            assistant.capturePrefixCheckpoint(requestState: donor, targetInputCount: 24))
        let encoded = try #require(assistant.encodePrefixCheckpoint(checkpoint))
        eval(encoded)
        #expect(encoded[0].shape == [1, 8, 64])
        #expect(encoded[1].shape == [1, 8])
        #expect(encoded[2].shape == [1, 1, 64])
        #expect(checkpoint.materializedBytes == encoded.reduce(0) { $0 + $1.nbytes })

        let prefixTokens = (0 ..< 24).map { $0 % 64 }
        let payload = encoded.map { ($0.asData().data, $0.shape, $0.dtype) }
        let other = try fixture(
            modelType: "qwen4_moe_text", primeTokenLimit: 8, skipColdPromptReplay: false)
        other.update(parameters: assistant.parameters())
        eval(other.parameters())
        let imported = payload.map { MLXArray($0.0, $0.1, dtype: $0.2) }
        eval(imported)
        let decoded = try #require(
            other.decodePrefixCheckpoint(tensors: imported, prefixTokens: prefixTokens))
        let warm = try #require(other.restorePrefixCheckpoint(decoded))
        let cold = other.makeRequestState()
        other.observeCommittedTarget(firstChunk, requestState: cold)
        other.observeCommittedTarget(secondChunk, requestState: cold)
        #expect(warm.committedInputCount == 23 && cold.committedInputCount == 23)

        let carry = secondChunk.hidden[0..., 11 ..< 12, 0...]
        let expected = draft(other, cold, seed: 25, carry: carry)
        let actual = draft(other, warm, seed: 25, carry: carry)
        #expect(actual.tokens == expected.tokens && actual.hidden == expected.hidden)

        // Discard + retry must preserve bit-identical history.
        other.discardRound(requestState: cold)
        other.discardRound(requestState: warm)
        #expect(warm.committedInputCount == cold.committedInputCount)
        let nextCarry =
            MLXArray.ones([1, 1, 64], dtype: .bfloat16) * MLXArray(Float(0.25)).asType(.bfloat16)
        let nextExpected = draft(other, cold, seed: 26, carry: nextCarry)
        let nextActual = draft(other, warm, seed: 26, carry: nextCarry)
        #expect(
            nextActual.tokens == nextExpected.tokens && nextActual.hidden == nextExpected.hidden)

        // Corrupted tail token or lazy token buffer is refused.
        var badTokens = prefixTokens
        badTokens[23] = (badTokens[23] + 1) % 64
        #expect(other.decodePrefixCheckpoint(tensors: imported, prefixTokens: badTokens) == nil)
        let lazy = MLX.where(MLXArray(true), imported[1], imported[1])
        #expect(
            other.decodePrefixCheckpoint(
                tensors: [imported[0], lazy, imported[2]], prefixTokens: prefixTokens) == nil)

        assistant.discardRound(requestState: donor)
        other.discardRound(requestState: warm)
        other.discardRound(requestState: cold)
        assistant.releaseRequestState(donor)
        other.releaseRequestState(warm)
        other.releaseRequestState(cold)
    }

    @Test func v2AssistantRestoresLegacyV1FullHistoryCheckpointsBitIdentically() throws {
        let v1Producer = try fixture(
            modelType: "qwen4_exp_text", primeTokenLimit: 0, skipColdPromptReplay: false)
        let v2Consumer = try fixture(
            modelType: "qwen4_moe_text", primeTokenLimit: 8, skipColdPromptReplay: false)
        v2Consumer.update(parameters: v1Producer.parameters())
        eval(v2Consumer.parameters())

        let full = observation(range: 0 ..< 24)
        let prefixTokens = (0 ..< 24).map { $0 % 64 }
        let donor = v1Producer.makeRequestState()
        v1Producer.observeCommittedTarget(full, requestState: donor)
        let v1Checkpoint = try #require(
            v1Producer.capturePrefixCheckpoint(requestState: donor, targetInputCount: 24))
        let v1Arrays = try #require(v1Producer.encodePrefixCheckpoint(v1Checkpoint))
        eval(v1Arrays)
        #expect(v1Arrays[0].shape == [1, 23, 64])
        #expect(v1Arrays[1].shape == [1, 23])

        // v2 consumer decodes legacy v1 full-history tensors, retaining only its 8-token tail.
        let decoded = try #require(
            v2Consumer.decodePrefixCheckpoint(tensors: v1Arrays, prefixTokens: prefixTokens))
        let trimmed = try #require(v2Consumer.encodePrefixCheckpoint(decoded))
        #expect(try trimmed[0].evaluatedBufferInfo() != nil)
        #expect(try trimmed[1].evaluatedBufferInfo() != nil)
        #expect(trimmed[0].shape == [1, 8, 64])
        #expect(trimmed[1].shape == [1, 8])
        #expect(trimmed[2].shape == [1, 1, 64])

        // Mismatched v1 token or lazy tensor must be refused.
        var badEarly = prefixTokens
        badEarly[1] = (badEarly[1] + 1) % 64
        #expect(v2Consumer.decodePrefixCheckpoint(tensors: v1Arrays, prefixTokens: badEarly) == nil)
        let lazyV1 = MLX.where(MLXArray(true), v1Arrays[1], v1Arrays[1])
        #expect(
            v2Consumer.decodePrefixCheckpoint(
                tensors: [v1Arrays[0], lazyV1, v1Arrays[2]], prefixTokens: prefixTokens) == nil)

        let warm = try #require(v2Consumer.restorePrefixCheckpoint(decoded))
        let cold = v2Consumer.makeRequestState()
        v2Consumer.observeCommittedTarget(full, requestState: cold)
        #expect(warm.committedInputCount == 23 && cold.committedInputCount == 23)
        let carry = full.hidden[0..., 23 ..< 24, 0...]
        let expected = draft(v2Consumer, cold, seed: 30, carry: carry)
        let actual = draft(v2Consumer, warm, seed: 30, carry: carry)
        #expect(actual.tokens == expected.tokens && actual.hidden == expected.hidden)

        v1Producer.releaseRequestState(donor)
        v2Consumer.discardRound(requestState: warm)
        v2Consumer.discardRound(requestState: cold)
        v2Consumer.releaseRequestState(warm)
        v2Consumer.releaseRequestState(cold)
    }
}
