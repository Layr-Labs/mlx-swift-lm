import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `prefoldVerifyWindow`: a verify window's target rows folded into the head
/// behind the verification keep the head's history exactly where an ordinary
/// finalize plus the next round's fold put it, and every other use of the
/// state first restores the ordinary state.
@Suite("Qwen4 Lightning MTP prefold", .serialized)
struct Qwen4ExpMTPPrefoldTests {
    private func assistant() throws -> Qwen4ExpInlineMTPAssistant {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_exp_text"
        c.hiddenSize = 32
        c.hiddenLayers = 1
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 16
        c.vocabularySize = 128
        c.maxPositionEmbeddings = 256
        c.fullAttentionInterval = 1
        c.layerTypes = ["qwen_sparse_attention"]
        c.hcCount = 2
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 32
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 8
        c.indexerBudget = 16
        c.indexerCompressRatio = 4
        c.numExperts = 1
        c.numExpertsPerTok = 1
        c.sharedExpertIntermediateSize = 16
        c.moeIntermediateSize = 16
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        c.mtpNumHiddenLayers = 1
        MLXRandom.seed(8423)
        let target = Qwen4ExpTextModel(c)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false)
        eval(target.parameters(), assistant.parameters())
        return assistant
    }

    private func hidden(_ count: Int, _ scale: Float) -> MLXArray {
        ((MLXArray(0 ..< Int32(count * 64)).asType(.float32).reshaped([1, count, 64]) * 0.001
            + scale)).asType(.bfloat16)
    }

    /// One state through a committed history and a two-draft round; returns
    /// the round's drafts.
    private func round(
        _ assistant: Qwen4ExpInlineMTPAssistant, _ state: any CBv2MTPRequestState
    ) -> [Int32] {
        let ids = MLXArray((0 ..< 12).map { Int32(3 + $0 * 5 % 97) }).reshaped([1, 12])
        assistant.observeCommittedTarget(
            .init(tokens: ids, hidden: hidden(12, 0.1)), requestState: state)
        var token = MLXArray([Int32(9)]).reshaped([1, 1])
        var h = hidden(1, 0.2)
        var drafts: [Int32] = []
        for _ in 0 ..< 2 {
            let step = assistant.draftStep(
                tokens: token, hidden: h, shortlist: nil, requestState: state)
            eval([step.tokens, step.hidden] + assistant.evaluationTargets(for: state))
            drafts.append(step.tokens.item(Int32.self))
            token = step.tokens.reshaped([1, 1])
            h = step.hidden
        }
        return drafts
    }

    @Test func prefoldKeepsTheOrdinaryHistoryAndRevertsExactly() throws {
        let assistant = try assistant()
        let reference = assistant.makeRequestState()
        let folded = assistant.makeRequestState()
        defer {
            assistant.releaseRequestState(reference)
            assistant.releaseRequestState(folded)
        }
        let typedReference = try #require(reference as? Qwen4ExpInlineMTPAssistant.RequestState)
        let typedFolded = try #require(folded as? Qwen4ExpInlineMTPAssistant.RequestState)
        let drafts = round(assistant, reference)
        #expect(round(assistant, folded) == drafts)

        // The target accepts the first draft and corrects the second.
        let windowHidden = hidden(3, 0.3)
        let targetTokens = MLXArray([drafts[0], (drafts[1] + 1) % 128, 5]).reshaped([1, 3])
        let draftIDs = MLXArray(drafts).reshaped([1, 2])
        // On by default for qwen4_moe only; the switch wins either way.
        typealias A = Qwen4ExpInlineMTPAssistant
        #expect(A.resolvedPrefold(modelType: "qwen4_moe_text", override: nil))
        #expect(!A.resolvedPrefold(modelType: "qwen4_exp_text", override: nil))
        #expect(!A.resolvedPrefold(modelType: "qwen4_moe_text", override: false))
        #expect(A.resolvedPrefold(modelType: "qwen4_exp_text", override: true))
        // Early chained-draft submission follows the prefold's default: the
        // prefolded round's chained step is its first new GPU work.
        #expect(A.resolvedEarlyDrafts(modelType: "qwen4_moe_text", override: nil))
        #expect(A.resolvedEarlyDrafts(modelType: "qwen4_moe", override: nil))
        #expect(!A.resolvedEarlyDrafts(modelType: "qwen4_exp_text", override: nil))
        #expect(!A.resolvedEarlyDrafts(modelType: "qwen4_moe_text", override: false))
        #expect(A.resolvedEarlyDrafts(modelType: "qwen4_exp_text", override: true))
        // This fixture is a Flash-Next head: the old timing unless enabled.
        #expect(assistant.submitsEveryDraftStepEarly == (A.earlyDraftsOverride == true))
        // This fixture is a Flash-Next head: off unless enabled.
        #expect(
            assistant.prefoldVerifyWindow(
                targetHidden: windowHidden, targetTokens: targetTokens, draftTokens: draftIDs,
                requestState: folded) == nil || A.prefoldOverride == true)
        assistant.prefoldStorage.forTesting = true
        defer { assistant.prefoldStorage.forTesting = nil }
        let targets = try #require(
            assistant.prefoldVerifyWindow(
                targetHidden: windowHidden, targetTokens: targetTokens, draftTokens: draftIDs,
                requestState: folded))
        eval(targets)

        for state in [reference, folded] {
            assistant.finalizeRound(
                requestState: state, confirmedInputTokens: 2,
                committedDraftTokens: draftIDs[0..., 0 ..< 1],
                committedTargetHidden: windowHidden[0..., 0 ..< 1, 0...])
        }
        // Same committed count; the fold holds the committed row and the
        // carry's (one more head row, one fewer backlog pair).
        #expect(typedFolded.committedInputCount == typedReference.committedInputCount)
        #expect(typedFolded.cacheOffset == typedReference.cacheOffset + 2)
        #expect(typedFolded.backlogInputCount == 0)
        #expect(typedReference.backlogInputCount == 1)

        // The next round starts from the folded proposal, at the same head
        // offset the ordinary fold reaches.
        let carry = targetTokens[0..., 1 ..< 2]
        let carryHidden = windowHidden[0..., 1 ..< 2, 0...]
        let next = assistant.draftStep(
            tokens: carry, hidden: carryHidden, shortlist: nil, requestState: folded)
        let reference1 = assistant.draftStep(
            tokens: carry, hidden: carryHidden, shortlist: nil, requestState: reference)
        eval(
            [next.tokens, next.hidden, reference1.tokens, reference1.hidden]
                + assistant.evaluationTargets(for: folded)
                + assistant.evaluationTargets(for: reference))
        #expect(typedFolded.cacheOffset == typedReference.cacheOffset)
        #expect(next.hidden.shape == reference1.hidden.shape)
        #expect(
            allClose(
                next.hidden.asType(.float32), reference1.hidden.asType(.float32),
                rtol: 0.05, atol: 0.05
            ).item(Bool.self))
        // A discard restores the same history on both.
        assistant.discardRound(requestState: folded)
        assistant.discardRound(requestState: reference)
        #expect(typedFolded.cacheOffset == typedReference.cacheOffset)
        #expect(typedFolded.backlogInputCount == typedReference.backlogInputCount)
        #expect(typedFolded.committedInputCount == typedReference.committedInputCount)
    }

    /// The engine folds ahead only where the committed tokens are the
    /// window's target tokens: unconstrained rows and free spans, not
    /// grammar-verified rows.
    @Test func onlyUnconstrainedRowsAndFreeSpansFoldAhead() {
        #expect(EngineLoopV2.mtpPrefoldsRow(constrained: false, freeSpan: false))
        #expect(EngineLoopV2.mtpPrefoldsRow(constrained: true, freeSpan: true))
        #expect(!EngineLoopV2.mtpPrefoldsRow(constrained: true, freeSpan: false))
    }

    @Test func anyOtherUseRevertsAFinalizedPrefold() throws {
        let assistant = try assistant()
        let folded = assistant.makeRequestState()
        let reference = assistant.makeRequestState()
        defer {
            assistant.releaseRequestState(folded)
            assistant.releaseRequestState(reference)
        }
        let typedFolded = try #require(folded as? Qwen4ExpInlineMTPAssistant.RequestState)
        let typedReference = try #require(reference as? Qwen4ExpInlineMTPAssistant.RequestState)
        let drafts = round(assistant, folded)
        #expect(round(assistant, reference) == drafts)
        let windowHidden = hidden(3, 0.4)
        let targetTokens = MLXArray([drafts[0], drafts[1], 6]).reshaped([1, 3])
        let draftIDs = MLXArray(drafts).reshaped([1, 2])
        assistant.prefoldStorage.forTesting = true
        defer { assistant.prefoldStorage.forTesting = nil }
        eval(
            try #require(
                assistant.prefoldVerifyWindow(
                    targetHidden: windowHidden, targetTokens: targetTokens, draftTokens: draftIDs,
                    requestState: folded)))
        for state in [folded, reference] {
            assistant.finalizeRound(
                requestState: state, confirmedInputTokens: 3,
                committedDraftTokens: draftIDs,
                committedTargetHidden: windowHidden[0..., 0 ..< 2, 0...])
        }
        #expect(typedFolded.prefold?.keptRows == 3)
        // An ordinary observation first restores the ordinary state.
        let ids = MLXArray([Int32(6), 7]).reshaped([1, 2])
        for state in [folded, reference] {
            assistant.observeCommittedTarget(
                .init(tokens: ids, hidden: hidden(2, 0.5)), requestState: state)
        }
        #expect(typedFolded.prefold == nil)
        #expect(typedFolded.cacheOffset == typedReference.cacheOffset)
        #expect(typedFolded.backlogInputCount == typedReference.backlogInputCount)
        #expect(typedFolded.committedInputCount == typedReference.committedInputCount)
    }
}
