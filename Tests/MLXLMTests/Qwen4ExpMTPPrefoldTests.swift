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
    private func assistant(
        modelType: String = "qwen4_exp_text", seed: UInt64 = 8423
    ) throws -> Qwen4ExpInlineMTPAssistant {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = modelType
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
        MLXRandom.seed(seed)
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

    /// Multi-row cohort prefold (`prefoldVerifyWindows`) folds all rows in one
    /// batched head call behind verification, lets each row finalize its own
    /// accepted prefix independently, and lets `draftRowsStep` consume every
    /// row's prefold at step 0 without serial backlog replay.
    @Test func cohortPrefoldConsumesBatchedStepZeroAndMatchesPerRowHistory() throws {
        let assistant = try assistant(modelType: "qwen4_moe_text", seed: 9021)
        assistant.prefoldStorage.forTesting = true
        defer { assistant.prefoldStorage.forTesting = nil }

        let ref0 = assistant.makeRequestState()
        let ref1 = assistant.makeRequestState()
        let fold0 = assistant.makeRequestState()
        let fold1 = assistant.makeRequestState()
        defer {
            for s in [ref0, ref1, fold0, fold1] { assistant.releaseRequestState(s) }
        }
        let tRef0 = try #require(ref0 as? Qwen4ExpInlineMTPAssistant.RequestState)
        let tRef1 = try #require(ref1 as? Qwen4ExpInlineMTPAssistant.RequestState)
        let tFold0 = try #require(fold0 as? Qwen4ExpInlineMTPAssistant.RequestState)
        let tFold1 = try #require(fold1 as? Qwen4ExpInlineMTPAssistant.RequestState)

        let d0 = round(assistant, ref0)
        #expect(round(assistant, fold0) == d0)
        let d1 = round(assistant, ref1)
        #expect(round(assistant, fold1) == d1)

        // Row 0 accepts 1 draft and corrects draft 1; row 1 accepts both drafts.
        let win0 = hidden(3, 0.3)
        let win1 = hidden(3, 0.5)
        let windowHidden = concatenated([win0, win1], axis: 0)
        let t0 = MLXArray([d0[0], (d0[1] + 1) % 128, 5]).reshaped([1, 3])
        let t1 = MLXArray([d1[0], d1[1], 7]).reshaped([1, 3])
        let targetTokens = concatenated([t0, t1], axis: 0)
        let draftIDs = concatenated(
            [MLXArray(d0).reshaped([1, 2]), MLXArray(d1).reshaped([1, 2])], axis: 0)

        let targets = try #require(
            assistant.prefoldVerifyWindows(
                targetHidden: windowHidden, targetTokens: targetTokens, draftTokens: draftIDs,
                requestStates: [fold0, fold1]))
        eval(targets)

        for state in [ref0, fold0] {
            assistant.finalizeRound(
                requestState: state, confirmedInputTokens: 2,
                committedDraftTokens: draftIDs[0 ..< 1, 0 ..< 1],
                committedTargetHidden: win0[0..., 0 ..< 1, 0...])
        }
        for state in [ref1, fold1] {
            assistant.finalizeRound(
                requestState: state, confirmedInputTokens: 3,
                committedDraftTokens: draftIDs[1 ..< 2, 0 ..< 2],
                committedTargetHidden: win1[0..., 0 ..< 2, 0...])
        }
        #expect(tFold0.prefold?.keptRows == 2)
        #expect(tFold1.prefold?.keptRows == 3)
        #expect(tFold0.backlogInputCount == 0 && tFold1.backlogInputCount == 0)
        #expect(tRef0.backlogInputCount == 1 && tRef1.backlogInputCount == 2)

        // Step 0 of the next round consumes both prefolds in one draftRowsStep call.
        let carry0 = t0[0..., 1 ..< 2]
        let carry1 = t1[0..., 2 ..< 3]
        let carryH0 = win0[0..., 1 ..< 2, 0...]
        let carryH1 = win1[0..., 2 ..< 3, 0...]
        let batched = try #require(
            assistant.draftRowsStep(
                tokens: [carry0, carry1], hiddens: [carryH0, carryH1],
                shortlists: [nil, nil], requestStates: [fold0, fold1]))
        let r0 = assistant.draftStep(
            tokens: carry0, hidden: carryH0, shortlist: nil, requestState: ref0)
        let r1 = assistant.draftStep(
            tokens: carry1, hidden: carryH1, shortlist: nil, requestState: ref1)
        eval(
            batched.tokens + batched.hiddens + [r0.tokens, r0.hidden, r1.tokens, r1.hidden]
                + assistant.evaluationTargets(for: fold0)
                + assistant.evaluationTargets(for: fold1)
                + assistant.evaluationTargets(for: ref0)
                + assistant.evaluationTargets(for: ref1))

        #expect(tFold0.cacheOffset == tRef0.cacheOffset)
        #expect(tFold1.cacheOffset == tRef1.cacheOffset)
        #expect(
            allClose(
                batched.hiddens[0].asType(.float32), r0.hidden.asType(.float32),
                rtol: 0.05, atol: 0.05
            ).item(Bool.self))
        #expect(
            allClose(
                batched.hiddens[1].asType(.float32), r1.hidden.asType(.float32),
                rtol: 0.05, atol: 0.05
            ).item(Bool.self))

        // Step 1 chained cohort draft advances both rows cleanly.
        let chained = try #require(
            assistant.draftRowsStep(
                tokens: batched.tokens.map { $0.reshaped([1, 1]) }, hiddens: batched.hiddens,
                shortlists: [nil, nil], requestStates: [fold0, fold1]))
        eval(chained.tokens + chained.hiddens)
        #expect(tFold0.roundDraftSteps == 2 && tFold1.roundDraftSteps == 2)

        // Discarding restores identical history on every row.
        for s in [fold0, fold1, ref0, ref1] { assistant.discardRound(requestState: s) }
        #expect(tFold0.cacheOffset == tRef0.cacheOffset)
        #expect(tFold1.cacheOffset == tRef1.cacheOffset)
        #expect(tFold0.backlogInputCount == tRef0.backlogInputCount)
        #expect(tFold1.backlogInputCount == tRef1.backlogInputCount)
    }
}
