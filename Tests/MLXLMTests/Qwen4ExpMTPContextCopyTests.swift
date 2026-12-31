import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Qwen4 Lightning MTP context copy", .serialized)
struct Qwen4ExpMTPContextCopyTests {
    /// 20 distinct tokens, 6 fillers, then the first 14 again: the tail
    /// matches 14 tokens and the 6 that followed are proposed.
    static let stretch = Array(100 ..< 120)
    static let history = stretch + [7, 7, 8, 8, 9, 9] + Array(stretch.prefix(14))

    @Test func proposesTheTokensThatFollowedTheLongestMatch() {
        let copy = Qwen4ExpMTPContextCopy()
        copy.record(Self.history[...], startingAt: 0)
        #expect(copy.count == Self.history.count)
        #expect(copy.propose(limit: 4) == [114, 115, 116, 117])
        // The copy runs on past the repeated stretch into what followed it.
        #expect(copy.propose(limit: 10) == Array(114 ..< 120) + [7, 7, 8, 8])
        #expect(copy.propose(limit: 1).isEmpty)
        // The same state proposes the same tokens.
        #expect(copy.propose(limit: 4) == [114, 115, 116, 117])
    }

    /// A request whose own copied steps keep failing sits out 4, 8, 16, then 32 chances, however
    /// many failed in a row: `2 << 62` would be `Int.min`, and counting it down ends the process.
    @Test func pauseAfterFailedCopyStepsStaysInItsRange() {
        #expect(
            (1 ... 6).map { Qwen4ExpInlineMTPAssistant.copyStepPause(misses: $0) }
                == [4, 8, 16, 32, 32, 32])
        for misses in 4 ... 100 {
            #expect(Qwen4ExpInlineMTPAssistant.copyStepPause(misses: misses) == 32, "\(misses)")
        }
    }

    @Test func needsATwelveTokenMatch() {
        let copy = Qwen4ExpMTPContextCopy()
        copy.record((Self.stretch + [7, 7] + Array(Self.stretch.prefix(11)))[...], startingAt: 0)
        #expect(copy.propose(limit: 4).isEmpty)
        copy.record([111][...], startingAt: copy.count)
        #expect(copy.propose(limit: 4) == [112, 113, 114, 115])
    }

    @Test func positionsAreIdempotentAndGapsAreIgnored() {
        let copy = Qwen4ExpMTPContextCopy()
        copy.record(Self.history.prefix(10), startingAt: 0)
        copy.record(Self.history[5 ..< 10], startingAt: 5)
        #expect(copy.count == 10)
        copy.record([1, 2][...], startingAt: 20)
        #expect(copy.count == 10)
        copy.record(Self.history[10...], startingAt: 10)
        #expect(copy.propose(limit: 4) == [114, 115, 116, 117])
        // A different token at a recorded position rebuilds from there.
        copy.record([5][...], startingAt: Self.history.count - 1)
        #expect(copy.count == Self.history.count)
        #expect(copy.propose(limit: 4).isEmpty)
    }

    /// A request with pictures is first observed at its answer: only an index
    /// that may start there fills, and it serves steps of its own alone.
    @Test func anAnswersIndexStartsWhereTheAnswerDoes() {
        let prompt = 5_000
        let before = Qwen4ExpMTPContextCopy()
        before.record(Self.history[...], startingAt: prompt)
        #expect(before.count == 0)
        let copy = Qwen4ExpMTPContextCopy(startsAtAnswer: true)
        copy.record(Self.history.prefix(30), startingAt: prompt)
        copy.record(Self.history[29...], startingAt: prompt + 29)
        #expect(copy.count == Self.history.count && copy.answerOnly)
        let step = copy.proposeStep(limit: 6, enter: 6)
        #expect(step.drafts == Array(114 ..< 120) && step.length == 14)
        #expect(copy.proposeStep(limit: 6, enter: 15).drafts.isEmpty)
        // A gap still waits for the missing positions.
        copy.record([1, 2][...], startingAt: prompt + Self.history.count + 3)
        #expect(copy.count == Self.history.count)
        // Observed from position 0 the index is the usual one.
        let text = Qwen4ExpMTPContextCopy(startsAtAnswer: true)
        text.record(Self.history[...], startingAt: 0)
        #expect(!text.answerOnly && text.propose(limit: 4) == [114, 115, 116, 117])
        // An earlier start than the first one begins again there.
        copy.record(Self.history[...], startingAt: 0)
        #expect(!copy.answerOnly && copy.propose(limit: 4) == [114, 115, 116, 117])
    }

    @Test func pausesAfterRepeatedMisses() {
        let copy = Qwen4ExpMTPContextCopy()
        copy.record(Self.history[...], startingAt: 0)
        for _ in 0 ..< Qwen4ExpMTPContextCopy.missesBeforeQuiet - 1 { copy.observe(accepted: 0) }
        #expect(!copy.isPaused)
        copy.observe(accepted: 2)
        for _ in 0 ..< Qwen4ExpMTPContextCopy.missesBeforeQuiet { copy.observe(accepted: 0) }
        #expect(copy.isPaused)
        #expect(copy.propose(limit: 4).isEmpty)
        for _ in 0 ..< Qwen4ExpMTPContextCopy.quietProposals { copy.notePausedProposal() }
        #expect(!copy.isPaused)
        #expect(copy.propose(limit: 4) == [114, 115, 116, 117])
    }

    private func assistant(contextCopy: Bool) throws -> Qwen4ExpInlineMTPAssistant {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = contextCopy ? "qwen4_moe_text" : "qwen4_exp_text"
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
        MLXRandom.seed(8422)
        let target = Qwen4ExpTextModel(c)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false)
        eval(target.parameters(), assistant.parameters())
        return assistant
    }

    /// Committed target tokens with their hidden rows, as the engine reports
    /// them: device observation plus host token ids at their positions.
    private func commit(
        _ assistant: Qwen4ExpInlineMTPAssistant, _ state: any CBv2MTPRequestState,
        _ tokens: [Int], at start: Int
    ) {
        let ids = MLXArray(tokens.map { Int32($0 % 128) }).reshaped([1, tokens.count])
        let hidden = (MLXArray.ones([1, tokens.count, 64]) * 0.1).asType(.bfloat16)
        assistant.observeCommittedTarget(.init(tokens: ids, hidden: hidden), requestState: state)
        assistant.observeCommittedHostTokens(tokens[...], startingAt: start, requestState: state)
    }

    @Test func assistantDraftsTheCopyAndLearnsItsOutcome() throws {
        let assistant = try assistant(contextCopy: true)
        #expect(assistant.usesContextCopy)
        let state = assistant.makeRequestState()
        defer { assistant.releaseRequestState(state) }
        let history = Self.history
        commit(assistant, state, Array(history.dropLast()), at: 0)
        // The round's seed (carry) completes the matched tail.
        assistant.observeCommittedHostTokens(
            [history.last!][...], startingAt: history.count - 1, requestState: state)
        // The qwen4_moe depth cap (3) bounds the copy like any round.
        let cap = Qwen4ExpInlineMTPAssistant.qwen4MoEMaximumDraftTokens
        #expect(assistant.copiedDraftCount(requestState: state, limit: 4) == cap)
        #expect(assistant.copiedDraftCount(requestState: state, limit: 2) == 2)

        var token = MLXArray([Int32(history.last!)]).reshaped([1, 1])
        var hidden = (MLXArray.ones([1, 1, 64]) * 0.2).asType(.bfloat16)
        var drafted: [Int32] = []
        for _ in 0 ..< 3 {
            let step = assistant.draftStep(
                tokens: token, hidden: hidden, shortlist: nil, requestState: state)
            eval([step.tokens, step.hidden] + assistant.evaluationTargets(for: state))
            drafted.append(step.tokens.item(Int32.self))
            token = step.tokens.reshaped([1, 1])
            hidden = step.hidden
            #expect(assistant.roundUsesCopiedDrafts(state))
        }
        #expect(drafted == [114, 115, 116])
        // Two copied drafts were accepted: the copy keeps proposing.
        assistant.finalizeRound(
            requestState: state, confirmedInputTokens: 3,
            committedDraftTokens: MLXArray([Int32(114), 115]).reshaped([1, 2]),
            committedTargetHidden: (MLXArray.ones([1, 2, 64]) * 0.3).asType(.bfloat16))
        #expect(!assistant.roundUsesCopiedDrafts(state))
        assistant.observeCommittedHostTokens(
            [114, 115, 116][...], startingAt: history.count, requestState: state)
        // The tail now repeats the first stretch through 116: 117, 118, 119
        // and the first filler followed it (capped at the depth limit).
        #expect(assistant.copiedDraftCount(requestState: state, limit: 4) == cap)
    }

    @Test func controlTokensDoNotSelectTheDraftVocabulary() throws {
        let assistant = try assistant(contextCopy: true)
        let state = assistant.makeRequestState()
        defer { assistant.releaseRequestState(state) }
        let typed = try #require(state as? Qwen4ExpInlineMTPAssistant.RequestState)
        assistant.observeCommittedHostTokens(
            [248_045, 12, 248_046, 7][...], startingAt: 0, requestState: state)
        #expect(typed.maximumHostToken == 12)
        assistant.observeCommittedHostTokens([70_000][...], startingAt: 4, requestState: state)
        #expect(typed.maximumHostToken == 70_000)
    }

    @Test func flashNextKeepsTheHeadChain() throws {
        let assistant = try assistant(contextCopy: false)
        #expect(!assistant.usesContextCopy)
        let state = assistant.makeRequestState()
        defer { assistant.releaseRequestState(state) }
        commit(assistant, state, Self.history, at: 0)
        #expect(assistant.copiedDraftCount(requestState: state, limit: 4) == 0)
    }
}
