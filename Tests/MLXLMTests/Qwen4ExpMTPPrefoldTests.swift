import Foundation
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
        modelType: String = "qwen4_exp_text", seed: UInt64 = 8423, limit: Int? = nil
    ) throws -> Qwen4ExpInlineMTPAssistant {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = modelType
        c.hiddenSize = 32
        c.hiddenLayers = 1
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 16
        c.vocabularySize = 128
        c.maxPositionEmbeddings = limit == 512 ? 8192 : 256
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
            skipColdPromptReplay: false, primeTokenLimit: limit,
            // Bounded cold trios require the qualified tail codec and backlog trimming.
            checkpointGPU: limit == nil ? Qwen4ExpInexactOptIn.gpuName : "Apple M5 Ultra",
            checkpointEnvironment: limit == nil ? Qwen4ExpEnvironment.snapshot : [:])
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

    #if DEBUG
        // Replay only the last seven pairs plus the carry in both banks.
        // In the reference, remove the oldest early. In the candidate the
        // round owns that pair until finalize or discard.
        @Test func boundedColdTrioPreservesNextDraftAndHistory() throws {
            try checkColdTrio(limit: 8, histories: [17, 25, 29])
        }

        @Test(
            .enabled(
                if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
                    && ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_B3_COLD_TEST"] == "1"))
        func boundedColdTrioAt512() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
            try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
            try checkColdTrio(limit: 512, histories: [4118, 4118, 4118])
            try checkColdDiscardAt512()
        }

        private func checkColdDiscardAt512() throws {
            let a = try assistant(modelType: "qwen4_moe_text", limit: 512)
            a.prefoldStorage.forTesting = true
            a.prefoldStorage.coldForTesting = true
            let states = (0 ..< 3).map { _ in a.makeRequestState() }
            defer { for state in states { a.releaseRequestState(state) } }
            var expected: [(tokens: MLXArray, hidden: MLXArray, base: Int)] = []
            var windows: [Window] = []
            for (i, state) in states.enumerated() {
                let count = 4118 + i
                let t = ids(count, seed: i)
                let h = hidden(count, 0.1 + Float(i) * 0.01)
                a.observeCommittedTarget(.init(tokens: t, hidden: h), requestState: state)
                let row = try typed(state)
                try #require(row.backlogInputCount == 512)
                let base = row.logicalInputBase
                #expect(base == count - 513)
                let carry = MLXArray([Int32(9 + i)]).reshaped(1, 1)
                let carryHidden = hidden(1, 0.2 + Float(i) * 0.01)
                expected.append((
                    concatenated([t[0..., (count - 512)...], carry], axis: 1),
                    concatenated([h[0..., base ..< (count - 1), 0...], carryHidden], axis: 1), base))
                let draftIDs = draft(a, state, carry: carry, carryHidden: carryHidden, steps: 1)
                #expect(row.roundSkippedColdInputCount == 1)
                #expect(row.logicalInputBase == base && row.cacheOffset == 512)
                windows.append(window(draftIDs, accepted: i % 2, scale: 0.3))
            }
            let proposals = try #require(batchedPrefold(a, windows, states))
            try checkedEval(proposals)
            for (i, state) in states.enumerated() {
                let row = try typed(state)
                #expect(row.logicalInputBase == expected[i].base)
                a.discardRound(requestState: state)
                #expect(row.logicalInputBase == expected[i].base)
                #expect(row.prefold == nil && row.cacheOffset == 0 && row.backlogInputCount == 513)
                let tokensMatch = try sameColdBits(concatenated(row.backlogTokens, axis: 1), expected[i].tokens)
                let hiddenMatch = try sameColdBits(concatenated(row.backlogHidden, axis: 1), expected[i].hidden)
                #expect(tokensMatch && hiddenMatch)
            }
        }

        /// `SECOND_DRAFT_FIRST`: the second draft submitted right after a round is finalized is
        /// the ordinary second step's, bit for bit, and so is everything the head keeps, whether
        /// the next round takes it over, stops at one draft, is discarded or never comes; also
        /// where the head keeps its history in two copies in turn (`accepted` from 3 on).
        @Test(arguments: 0 ... 5, ["taken", "one draft", "discarded", "observed"])
        func theSecondDraftAheadIsTheOrdinaryOne(accepted: Int, next: String) throws {
            let inTurn = accepted > 2, accepted = accepted % 3
            defer { A.historyInTurnForTesting = nil }
            func appends() -> UInt64 {
                CBv2WayCounts.bySize(.historyInTurn).values.reduce(0, +)
            }
            A.historyInTurnForTesting = false
            let a = try assistant(modelType: "qwen4_moe_text", seed: 77)
            a.prefoldStorage.forTesting = true
            a.prefoldStorage.secondDraftFirstForTesting = true
            // The history's kind is set when a state is made.
            var states = [a.makeRequestState()]
            A.historyInTurnForTesting = inTurn
            states.append(a.makeRequestState())
            defer { for state in states { a.releaseRequestState(state) } }
            let rows = try states.map(typed)
            let drafts = round(a, states[0])
            let before = appends()
            #expect(round(a, states[1]) == drafts)
            var target = drafts + [5]
            if accepted < 2 { target[accepted] = (target[accepted] + 1) % 128 }
            let window = hidden(3, 0.3), draftIDs = MLXArray(drafts).reshaped([1, 2])
            for state in states {
                try checkedEval(
                    #require(
                        a.prefoldVerifyWindow(
                            targetHidden: window, targetTokens: MLXArray(target).reshaped([1, 3]),
                            draftTokens: draftIDs, requestState: state)))
                a.finalizeRound(
                    requestState: state, confirmedInputTokens: 1 + accepted,
                    committedDraftTokens: draftIDs[0..., 0 ..< accepted],
                    committedTargetHidden: window[0..., 0 ..< accepted, 0...])
            }
            // Only where the last round was planned with a second draft.
            #expect(a.secondDraftTargets(requestState: states[1]) == nil)
            rows[1].plansSecondDraft = true
            try checkedEval(#require(a.secondDraftTargets(requestState: states[1])))
            #expect(a.secondDraftTargets(requestState: states[1]) == nil, "once a round")
            // Four appends in, this row is the first the small history takes in turn.
            #expect((appends() > before) == inTurn)
            #expect(rows[1].cacheOffset == rows[0].cacheOffset + 1)
            #expect(rows[1].committedInputCount == rows[0].committedInputCount)

            if next == "observed" {
                for state in states {
                    a.observeCommittedTarget(
                        .init(tokens: ids(2, seed: 3), hidden: hidden(2, 0.5)), requestState: state)
                }
            } else {
                var steps: [[MLXArray]] = [[], []]
                for (i, state) in states.enumerated() {
                    var token = MLXArray([target[accepted]]).reshaped([1, 1])
                    var h = window[0..., accepted ..< accepted + 1, 0...]
                    for _ in 0 ..< (next == "one draft" ? 1 : 2) {
                        let step = a.draftStep(
                            tokens: token, hidden: h, shortlist: nil, requestState: state)
                        steps[i] += [step.tokens, step.hidden]
                        token = step.tokens.reshaped([1, 1])
                        h = step.hidden
                    }
                    try checkedEval(steps[i] + a.evaluationTargets(for: state))
                }
                for (x, y) in zip(steps[0], steps[1]) { #expect(try sameColdBits(x, y)) }
                #expect(rows[0].roundDraftSteps == rows[1].roundDraftSteps)
                #expect(rows[0].roundValidHistoryOffset == rows[1].roundValidHistoryOffset)
                if next == "discarded" {
                    for state in states { a.discardRound(requestState: state) }
                } else {
                    // The next window folds over whatever row the round didn't use.
                    let count = rows[0].roundDraftSteps
                    let made = concatenated(
                        (0 ..< count).map { steps[0][2 * $0].reshaped([1, 1]) }, axis: 1)
                    let after = concatenated([made, MLXArray([Int32(8)]).reshaped([1, 1])], axis: 1)
                    for state in states {
                        try checkedEval(
                            #require(
                                a.prefoldVerifyWindow(
                                    targetHidden: hidden(count + 1, 0.6), targetTokens: after,
                                    draftTokens: made, requestState: state)))
                        a.finalizeRound(
                            requestState: state, confirmedInputTokens: count + 1,
                            committedDraftTokens: made,
                            committedTargetHidden: hidden(count + 1, 0.6)[0..., 0 ..< count, 0...])
                    }
                }
            }
            #expect(rows[0].cacheOffset == rows[1].cacheOffset)
            #expect(rows[0].committedInputCount == rows[1].committedInputCount)
            #expect(rows[0].backlogInputCount == rows[1].backlogInputCount)
            for (x, y) in zip(try activeColdHistory(rows[0]), try activeColdHistory(rows[1])) {
                #expect(try sameColdBits(x, y))
            }
        }

        // Compare active bytes only. Capacity and unused storage can differ.
        private func activeColdHistory(_ row: A.RequestState) throws -> [MLXArray] {
            let layer = try #require(row.caches.first as? CBv2LayerCache)
            let sequence = try #require(layer.rows.first as? CBv2FullSequenceKV)
            let snapshot = sequence.snapshot()
            let n = row.cacheOffset
            try #require(snapshot.offset == n && layer.rows.count == 1)
            var active = [snapshot.keys, snapshot.values]
            let keys = try #require(layer.qwen4IndexKeys)
            let positions = try #require(layer.qwen4IndexPositionIds)
            try #require(keys.ndim == 3 && keys.dim(1) >= n)
            try #require(positions.ndim >= 1 && positions.dim(-1) >= n)
            try #require((layer.qwen4IndexTokenCount ?? keys.dim(1)) == n)
            active.append(keys[0..., ..<n, 0...])
            active.append(positions[.ellipsis, ..<n])
            let blocks = layer.qwen4PooledIndexBlocks
            if blocks > 0 {
                let pooled = try #require(layer.qwen4PooledIndexKeys)
                try #require(pooled.ndim == 3 && pooled.dim(1) >= blocks && blocks <= n / 4)
                active.append(pooled[0..., ..<blocks, 0...])
            }
            return active
        }

        private func sameColdBits(_ a: MLXArray, _ b: MLXArray) throws -> Bool {
            guard a.dtype == b.dtype, a.shape == b.shape else { return false }
            func bits(_ x: MLXArray) -> MLXArray {
                if x.dtype == .bfloat16 || x.dtype == .float16 { return x.view(dtype: .uint16) }
                if x.dtype == .float32 { return x.view(dtype: .uint32) }
                return x
            }
            return try Qwen4ExpExpertFront.matches([bits(a)], [bits(b)])
        }

        private func checkColdTrio(limit: Int, histories: [Int]) throws {
            let assistant = try assistant(modelType: "qwen4_moe_text", limit: limit)
            assistant.prefoldStorage.forTesting = true
            for mask in 0 ..< 8 {
                let folded = histories.map { _ in assistant.makeRequestState() }
                let reference = histories.map { _ in assistant.makeRequestState() }
                defer { for state in folded + reference { assistant.releaseRequestState(state) } }
                var windows: [Window] = []
                for (i, count) in histories.enumerated() {
                    let t = ids(count, seed: i)
                    let h = hidden(count, 0.1 + 0.01 * Float(i))
                    assistant.observeCommittedTarget(.init(tokens: t, hidden: h), requestState: folded[i])
                    assistant.observeCommittedTarget(
                        .init(tokens: t[0..., (count - limit)...], hidden: h[0..., (count - limit)..., 0...]),
                        requestState: reference[i])
                    let carry = MLXArray([Int32(9 + i)])
                    let residual = hidden(1, 0.2 + 0.01 * Float(i))
                    let idsA = draft(
                        assistant, folded[i], carry: carry, carryHidden: residual, steps: 1)
                    let idsB = draft(
                        assistant, reference[i], carry: carry, carryHidden: residual, steps: 1)
                    #expect(idsA == idsB)
                    let row = try typed(folded[i])
                    #expect(row.roundSkippedColdInputCount == 1 && row.cacheOffset == limit)
                    #expect(row.logicalInputBase == count - limit - 1 && row.committedInputCount == count)
                    windows.append(window(idsA, accepted: (mask >> i) & 1, scale: 0.3 + 0.01 * Float(i)))
                }
                assistant.prefoldStorage.coldForTesting = false
                #expect(batchedPrefold(assistant, windows, folded) == nil)
                assistant.prefoldStorage.coldForTesting = true
                let first = try typed(folded[0])
                first.roundCopy = [9]
                #expect(batchedPrefold(assistant, windows, folded) == nil)
                first.roundCopy = []
                first.roundStepCopied = true
                #expect(batchedPrefold(assistant, windows, folded) == nil)
                first.roundStepCopied = false
                for invalid in [0, 2] {
                    first.roundSkippedColdInputCount = invalid
                    #expect(batchedPrefold(assistant, windows, folded) == nil)
                    first.roundSkippedColdInputCount = 1
                }
                #expect(batchedPrefold(assistant, windows, [folded[0], folded[1], folded[1]]) == nil)
                for state in folded {
                    let row = try typed(state)
                    #expect(row.cacheOffset == limit && row.prefold == nil)
                }
                let a = try #require(batchedPrefold(assistant, windows, folded))
                let b = try #require(batchedPrefold(assistant, windows, reference))
                try checkedEval(a + b)
                for i in histories.indices {
                    finalize(assistant, folded[i], windows[i])
                    finalize(assistant, reference[i], windows[i])
                    let row = try typed(folded[i])
                    let ref = try typed(reference[i])
                    #expect(row.logicalInputBase == histories[i] - limit)
                    #expect(row.committedInputCount == histories[i] + windows[i].accepted)
                    #expect(row.cacheOffset == limit + 1 + windows[i].accepted && row.cacheOffset == ref.cacheOffset)
                    let cache = try activeColdHistory(row)
                    let expected = try activeColdHistory(ref)
                    #expect(cache.count == expected.count)
                    for (lhs, rhs) in zip(cache, expected) {
                        let same = try sameColdBits(lhs, rhs)
                        #expect(same)
                    }
                }
                let aNext = try #require(assistant.draftRowsStep(
                    tokens: windows.map(\.carry), hiddens: windows.map(\.carryHidden),
                    shortlists: [nil, nil, nil], requestStates: folded))
                let bNext = try #require(assistant.draftRowsStep(
                    tokens: windows.map(\.carry), hiddens: windows.map(\.carryHidden),
                    shortlists: [nil, nil, nil], requestStates: reference))
                for i in histories.indices {
                    #expect(aNext.tokens[i] === a[i])
                    #expect(aNext.tokens[i].item(Int32.self) == bNext.tokens[i].item(Int32.self))
                    let same = try sameColdBits(aNext.hiddens[i], bNext.hiddens[i])
                    #expect(same)
                }
                for state in folded + reference { assistant.discardRound(requestState: state) }
            }
        }

        @Test func boundedColdTrioDiscardRestoresWholeBacklog() throws {
            let assistant = try assistant(modelType: "qwen4_moe_text", limit: 8)
            assistant.prefoldStorage.forTesting = true
            assistant.prefoldStorage.coldForTesting = true
            let cohort = (0 ..< 3).map { _ in assistant.makeRequestState() }
            defer { for state in cohort { assistant.releaseRequestState(state) } }
            let windows = cohort.enumerated().map { i, state in
                window(round(assistant, state, history: 25, seed: i, steps: 1),
                       accepted: i % 2, scale: 0.3)
            }
            let targets = try #require(batchedPrefold(assistant, windows, cohort))
            try checkedEval(targets)
            for (i, state) in cohort.enumerated() {
                assistant.discardRound(requestState: state)
                let row = try typed(state)
                #expect(row.cacheOffset == 0 && row.logicalInputBase == 16)
                #expect(row.prefold == nil && row.backlogInputCount == 9 && row.committedInputCount == 25)
                _ = draft(assistant, state, carry: MLXArray([Int32(10 + i)]),
                          carryHidden: hidden(1, 0.25), steps: 1)
                #expect(row.roundSkippedColdInputCount == 2 && row.cacheOffset == 8)
            }
            #expect(batchedPrefold(assistant, windows, cohort) == nil)
            for state in cohort { assistant.discardRound(requestState: state) }
        }
    #endif

    // MARK: - Cohort prefold edge cases

    private typealias A = Qwen4ExpInlineMTPAssistant

    private func ids(_ count: Int, seed: Int) -> MLXArray {
        MLXArray((0 ..< count).map { Int32(3 + ($0 * 5 + seed) % 97) }).reshaped([1, count])
    }

    /// `steps` per-row draft steps from `carry`; returns the drafts.
    private func draft(
        _ assistant: A, _ state: any CBv2MTPRequestState, carry: MLXArray,
        carryHidden: MLXArray, steps: Int
    ) -> [Int32] {
        var token = carry.reshaped([1, 1])
        var h = carryHidden
        var drafts: [Int32] = []
        for _ in 0 ..< steps {
            let step = assistant.draftStep(
                tokens: token, hidden: h, shortlist: nil, requestState: state)
            eval([step.tokens, step.hidden] + assistant.evaluationTargets(for: state))
            drafts.append(step.tokens.item(Int32.self))
            token = step.tokens.reshaped([1, 1])
            h = step.hidden
        }
        return drafts
    }

    /// `state` takes `history` committed rows, then drafts a `steps`-draft
    /// round per row. Rows with different `history` hold ragged head offsets.
    private func round(
        _ assistant: A, _ state: any CBv2MTPRequestState, history: Int, seed: Int,
        steps: Int = 2
    ) -> [Int32] {
        assistant.observeCommittedTarget(
            .init(
                tokens: ids(history, seed: seed),
                hidden: hidden(history, 0.1 + 0.01 * Float(seed))),
            requestState: state)
        return draft(
            assistant, state, carry: MLXArray([Int32(9 + seed)]),
            carryHidden: hidden(1, 0.2 + 0.01 * Float(seed)), steps: steps)
    }

    private struct Window {
        let hidden: MLXArray
        let targets: MLXArray
        let draftIDs: MLXArray
        let accepted: Int
        var carry: MLXArray { targets[0..., accepted ..< accepted + 1] }
        var carryHidden: MLXArray { hidden[0..., accepted ..< accepted + 1, 0...] }
    }

    /// A verify window over `drafts` whose target accepts the first
    /// `accepted` drafts and corrects the next one.
    private func window(_ drafts: [Int32], accepted: Int, scale: Float) -> Window {
        let k = drafts.count
        let targets = (0 ... k).map { j -> Int32 in
            if j < accepted { return drafts[j] }
            if j == accepted && j < k { return (drafts[j] + 1) % 128 }
            return Int32(5 + j)
        }
        return Window(
            hidden: hidden(k + 1, scale), targets: MLXArray(targets).reshaped([1, k + 1]),
            draftIDs: MLXArray(drafts).reshaped([1, k]), accepted: accepted)
    }

    private func finalize(_ assistant: A, _ state: any CBv2MTPRequestState, _ w: Window) {
        assistant.finalizeRound(
            requestState: state, confirmedInputTokens: w.accepted + 1,
            committedDraftTokens: w.draftIDs[0..., 0 ..< w.accepted],
            committedTargetHidden: w.hidden[0..., 0 ..< w.accepted, 0...])
    }

    private func batchedPrefold(
        _ assistant: A, _ windows: [Window], _ states: [any CBv2MTPRequestState]
    ) -> [MLXArray]? {
        assistant.prefoldVerifyWindows(
            targetHidden: concatenated(windows.map(\.hidden), axis: 0),
            targetTokens: concatenated(windows.map(\.targets), axis: 0),
            draftTokens: concatenated(windows.map(\.draftIDs), axis: 0),
            requestStates: states)
    }

    private func close(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape
            && allClose(a.asType(.float32), b.asType(.float32), rtol: 0.05, atol: 0.05)
                .item(Bool.self)
    }

    private func typed(_ state: any CBv2MTPRequestState) throws -> A.RequestState {
        try #require(state as? A.RequestState)
    }

    /// The batched fold over rows of different history lengths (ragged head
    /// offsets, one past the 16-token QSA budget) leaves each row exactly
    /// where its own one-row fold leaves it: the same base, width and head
    /// offset, the same draft and residual, the same head K/V.
    @Test func cohortPrefoldMatchesEachRowsOwnFoldOnRaggedHistories() throws {
        let assistant = try assistant(modelType: "qwen4_moe_text", seed: 9101)
        assistant.prefoldStorage.forTesting = true
        defer { assistant.prefoldStorage.forTesting = nil }
        let histories = [5, 13, 21]
        let solo = histories.map { _ in assistant.makeRequestState() }
        let folded = histories.map { _ in assistant.makeRequestState() }
        defer { for s in solo + folded { assistant.releaseRequestState(s) } }
        var windows: [Window] = []
        for (row, history) in histories.enumerated() {
            let drafts = round(assistant, solo[row], history: history, seed: row)
            #expect(round(assistant, folded[row], history: history, seed: row) == drafts)
            windows.append(window(drafts, accepted: row % 3, scale: 0.3 + 0.1 * Float(row)))
        }
        for (row, w) in windows.enumerated() {
            eval(
                try #require(
                    assistant.prefoldVerifyWindow(
                        targetHidden: w.hidden, targetTokens: w.targets, draftTokens: w.draftIDs,
                        requestState: solo[row])))
        }
        eval(try #require(batchedPrefold(assistant, windows, folded)))
        for row in histories.indices {
            let s = try typed(solo[row])
            let f = try typed(folded[row])
            let sp = try #require(s.prefold)
            let fp = try #require(f.prefold)
            #expect(fp.baseOffset == sp.baseOffset && fp.width == sp.width, "row \(row)")
            #expect(f.cacheOffset == s.cacheOffset, "row \(row)")
            #expect(fp.draft?.shape == sp.draft?.shape && fp.residual.shape == sp.residual.shape)
            #expect(close(fp.residual, sp.residual), "row \(row)")
            let fState = f.caches.flatMap { $0.innerState() }
            let sState = s.caches.flatMap { $0.innerState() }
            #expect(fState.count == sState.count)
            for (a, b) in zip(fState, sState) { #expect(close(a, b), "row \(row) head K/V") }
        }
        // Both finalize to the same kept rows, then start the next round at
        // the same head offset with the same residual.
        for row in histories.indices {
            finalize(assistant, solo[row], windows[row])
            finalize(assistant, folded[row], windows[row])
            #expect(try typed(folded[row]).prefold?.keptRows == windows[row].accepted + 1)
            #expect(
                try typed(folded[row]).committedInputCount
                    == typed(solo[row]).committedInputCount)
        }
        let batched = try #require(
            assistant.draftRowsStep(
                tokens: windows.map { $0.carry }, hiddens: windows.map { $0.carryHidden },
                shortlists: histories.map { _ in nil }, requestStates: folded))
        // Consumed in place: no fold left, the folded residual and draft as
        // the round's only roots (an ordinary first step adds three).
        for row in histories.indices {
            let f = try typed(folded[row])
            #expect(f.prefold == nil && f.roundInFlight && f.roundRoots.count == 2, "row \(row)")
        }
        for row in histories.indices {
            let one = assistant.draftStep(
                tokens: windows[row].carry, hidden: windows[row].carryHidden, shortlist: nil,
                requestState: solo[row])
            eval([one.tokens, one.hidden, batched.tokens[row], batched.hiddens[row]])
            #expect(try typed(folded[row]).cacheOffset == typed(solo[row]).cacheOffset)
            #expect(close(batched.hiddens[row], one.hidden), "row \(row)")
        }
    }

    /// A cohort the batched fold cannot take (a row not in a round, a row
    /// already folded, a released row, the same row twice, a draft count
    /// another row did not draft, one row) is refused before any row changes.
    @Test func cohortPrefoldRefusesWithoutTouchingAnyRow() throws {
        let assistant = try assistant(modelType: "qwen4_moe_text", seed: 9202)
        assistant.prefoldStorage.forTesting = true
        defer { assistant.prefoldStorage.forTesting = nil }
        let states = (0 ..< 3).map { _ in assistant.makeRequestState() }
        defer { for s in states { assistant.releaseRequestState(s) } }
        var windows: [Window] = []
        for (row, state) in states.prefix(2).enumerated() {
            let drafts = round(assistant, state, history: 7 + 6 * row, seed: row)
            windows.append(window(drafts, accepted: 1, scale: 0.3))
        }
        // Row 2 observed history but never started a round.
        assistant.observeCommittedTarget(
            .init(tokens: ids(9, seed: 2), hidden: hidden(9, 0.12)), requestState: states[2])
        let snapshot = try states.map { s -> (Int, Bool, Int) in
            let t = try typed(s)
            return (t.cacheOffset, t.roundInFlight, t.roundDraftSteps)
        }
        func untouched() throws {
            for (row, s) in states.enumerated() {
                let t = try typed(s)
                #expect(
                    t.cacheOffset == snapshot[row].0 && t.roundInFlight == snapshot[row].1
                        && t.roundDraftSteps == snapshot[row].2 && t.prefold == nil, "row \(row)")
            }
        }
        let third = window([1, 2], accepted: 0, scale: 0.5)
        #expect(batchedPrefold(assistant, windows + [third], states) == nil)
        try untouched()
        #expect(
            batchedPrefold(assistant, [windows[0], windows[0]], [states[0], states[0]]) == nil)
        try untouched()
        #expect(batchedPrefold(assistant, [windows[0]], [states[0]]) == nil)
        try untouched()
        let short = window([windows[1].draftIDs[0, 0].item(Int32.self)], accepted: 1, scale: 0.6)
        #expect(batchedPrefold(assistant, [short, short], Array(states.prefix(2))) == nil)
        try untouched()
        // A row that already holds a fold refuses the cohort.
        eval(
            try #require(
                assistant.prefoldVerifyWindow(
                    targetHidden: windows[0].hidden, targetTokens: windows[0].targets,
                    draftTokens: windows[0].draftIDs, requestState: states[0])))
        let foldedOffset = try typed(states[0]).cacheOffset
        #expect(batchedPrefold(assistant, windows, Array(states.prefix(2))) == nil)
        #expect(try typed(states[0]).cacheOffset == foldedOffset)
        #expect(try typed(states[1]).cacheOffset == snapshot[1].0)
        #expect(try typed(states[1]).prefold == nil)
        // A released row refuses the cohort.
        let extra = assistant.makeRequestState()
        _ = round(assistant, extra, history: 11, seed: 4)
        assistant.releaseRequestState(extra)
        #expect(batchedPrefold(assistant, [windows[1], windows[1]], [states[1], extra]) == nil)
        #expect(try typed(states[1]).cacheOffset == snapshot[1].0)
        #expect(try typed(states[1]).prefold == nil)
    }

    /// Step 0 of a cohort whose rows do not all hold a consumable fold
    /// (here one row finalized without a fold, or a row given a shortlist)
    /// returns nil without touching any row; the per-row draft steps then
    /// consume each fold or fold as usual, so the history matches rows that
    /// never folded.
    @Test func cohortStepZeroFallsBackPerRowAndKeepsEveryFold() throws {
        let assistant = try assistant(modelType: "qwen4_moe_text", seed: 9303)
        assistant.prefoldStorage.forTesting = true
        defer { assistant.prefoldStorage.forTesting = nil }
        let folded = (0 ..< 2).map { _ in assistant.makeRequestState() }
        let reference = (0 ..< 3).map { _ in assistant.makeRequestState() }
        let plain = assistant.makeRequestState()
        defer { for s in folded + reference + [plain] { assistant.releaseRequestState(s) } }
        var windows: [Window] = []
        for row in 0 ..< 3 {
            let drafts = round(assistant, reference[row], history: 8 + 5 * row, seed: row)
            #expect(
                round(assistant, row < 2 ? folded[row] : plain, history: 8 + 5 * row, seed: row)
                    == drafts)
            windows.append(window(drafts, accepted: [2, 0, 1][row], scale: 0.35))
        }
        eval(try #require(batchedPrefold(assistant, Array(windows.prefix(2)), folded)))
        for row in 0 ..< 3 { finalize(assistant, reference[row], windows[row]) }
        for row in 0 ..< 2 { finalize(assistant, folded[row], windows[row]) }
        finalize(assistant, plain, windows[2])
        let offsets = try (folded + [plain]).map { try typed($0).cacheOffset }

        // Mixed cohort: the fold rows and a row without a fold.
        let cohort = folded + [plain]
        #expect(
            assistant.draftRowsStep(
                tokens: windows.map { $0.carry }, hiddens: windows.map { $0.carryHidden },
                shortlists: [nil, nil, nil], requestStates: cohort) == nil)
        // Fold rows with a shortlisted row: also per row.
        #expect(
            assistant.draftRowsStep(
                tokens: windows.prefix(2).map { $0.carry },
                hiddens: windows.prefix(2).map { $0.carryHidden },
                shortlists: [nil, MLXArray([Int32(1), 2, 3])], requestStates: folded) == nil)
        for (row, s) in cohort.enumerated() {
            let t = try typed(s)
            #expect(!t.roundInFlight && t.cacheOffset == offsets[row], "row \(row)")
            #expect((t.prefold?.keptRows != nil) == (row < 2), "row \(row)")
        }
        for row in 0 ..< 3 {
            let mine = assistant.draftStep(
                tokens: windows[row].carry, hidden: windows[row].carryHidden, shortlist: nil,
                requestState: cohort[row])
            let theirs = assistant.draftStep(
                tokens: windows[row].carry, hidden: windows[row].carryHidden, shortlist: nil,
                requestState: reference[row])
            eval([mine.tokens, mine.hidden, theirs.tokens, theirs.hidden])
            #expect(try typed(cohort[row]).cacheOffset == typed(reference[row]).cacheOffset)
            #expect(close(mine.hidden, theirs.hidden), "row \(row)")
            // The fold rows consumed theirs (two roots); the other folded as usual.
            #expect(try typed(cohort[row]).roundRoots.count == (row < 2 ? 2 : 3), "row \(row)")
        }
    }

    /// Rows that accept none of their drafts and rows that accept all of
    /// them fold together; each keeps its own rows and every later step of
    /// repeated cohort rounds (fold, consume, chained cohort step) leaves
    /// each row's head where rows that never fold leave theirs. Row 1 is
    /// released and row 2 discarded mid-way; the others carry on.
    @Test func repeatedCohortRoundsKeepEveryRowsHistory() throws {
        let assistant = try assistant(modelType: "qwen4_moe_text", seed: 9404)
        assistant.prefoldStorage.forTesting = true
        defer { assistant.prefoldStorage.forTesting = nil }
        let rows = 4
        let folded = (0 ..< rows).map { _ in assistant.makeRequestState() }
        let reference = (0 ..< rows).map { _ in assistant.makeRequestState() }
        defer { for s in folded + reference { assistant.releaseRequestState(s) } }
        var drafts: [[Int32]] = []
        for row in 0 ..< rows {
            drafts.append(round(assistant, reference[row], history: 6 + 4 * row, seed: row))
            #expect(round(assistant, folded[row], history: 6 + 4 * row, seed: row) == drafts[row])
        }
        // Round r: row i accepts (i + r) % 3 of its two drafts: 0, 1 and 2.
        var live = Array(0 ..< rows)
        for r in 0 ..< 3 {
            let windows = live.map { row in
                window(drafts[row], accepted: (row + r) % 3, scale: 0.3 + 0.05 * Float(r + row))
            }
            eval(try #require(batchedPrefold(assistant, windows, live.map { folded[$0] })))
            if r == 1 {
                // Row 1 ends before finalize; row 2's round is discarded.
                assistant.releaseRequestState(folded[1])
                assistant.releaseRequestState(reference[1])
                #expect(try typed(folded[1]).isReleased && typed(folded[1]).prefold == nil)
                assistant.discardRound(requestState: folded[2])
                assistant.discardRound(requestState: reference[2])
                #expect(try typed(folded[2]).prefold == nil)
                #expect(try typed(folded[2]).cacheOffset == typed(reference[2]).cacheOffset)
                #expect(
                    try typed(folded[2]).backlogInputCount
                        == typed(reference[2]).backlogInputCount)
            }
            for (index, row) in live.enumerated() where !(r == 1 && (row == 1 || row == 2)) {
                finalize(assistant, folded[row], windows[index])
                finalize(assistant, reference[row], windows[index])
                #expect(
                    try typed(folded[row]).prefold?.keptRows == windows[index].accepted + 1,
                    "round \(r) row \(row)")
                #expect(
                    try typed(folded[row]).committedInputCount
                        == typed(reference[row]).committedInputCount, "round \(r) row \(row)")
            }
            var carries = Dictionary(
                uniqueKeysWithValues: zip(live, windows).map { ($0, ($1.carry, $1.carryHidden)) })
            if r == 1 {
                live.removeAll { $0 == 1 }
                // The discarded row restarts from its own carry.
                carries[2] = (MLXArray([Int32(11)]).reshaped([1, 1]), hidden(1, 0.27))
            }
            // Step 0: rows that all hold a fold consume them together;
            // otherwise each row drafts alone.
            let step0 = assistant.draftRowsStep(
                tokens: live.map { carries[$0]!.0 }, hiddens: live.map { carries[$0]!.1 },
                shortlists: live.map { _ in nil }, requestStates: live.map { folded[$0] })
            #expect((step0 == nil) == (r == 1), "round \(r)")
            var current: [(MLXArray, MLXArray)] = []
            for (index, row) in live.enumerated() {
                let mine: (MLXArray, MLXArray)
                if let step0 {
                    mine = (step0.tokens[index], step0.hiddens[index])
                } else {
                    let s = assistant.draftStep(
                        tokens: carries[row]!.0, hidden: carries[row]!.1, shortlist: nil,
                        requestState: folded[row])
                    mine = (s.tokens, s.hidden)
                }
                let theirs = assistant.draftStep(
                    tokens: carries[row]!.0, hidden: carries[row]!.1, shortlist: nil,
                    requestState: reference[row])
                eval([mine.0, mine.1, theirs.tokens, theirs.hidden])
                #expect(
                    try typed(folded[row]).cacheOffset == typed(reference[row]).cacheOffset,
                    "round \(r) row \(row) step 0")
                #expect(close(mine.1, theirs.hidden), "round \(r) row \(row) step 0")
                current.append((mine.0, mine.1))
                drafts[row] = [mine.0.item(Int32.self)]
            }
            // Step 1: one chained cohort step against each row's own step.
            let step1 = try #require(
                assistant.draftRowsStep(
                    tokens: current.map { $0.0.reshaped([1, 1]) }, hiddens: current.map { $0.1 },
                    shortlists: live.map { _ in nil }, requestStates: live.map { folded[$0] }))
            for (index, row) in live.enumerated() {
                let theirs = assistant.draftStep(
                    tokens: current[index].0.reshaped([1, 1]), hidden: current[index].1,
                    shortlist: nil, requestState: reference[row])
                eval([step1.tokens[index], step1.hiddens[index], theirs.tokens, theirs.hidden])
                #expect(
                    try typed(folded[row]).cacheOffset == typed(reference[row]).cacheOffset,
                    "round \(r) row \(row) step 1")
                #expect(close(step1.hiddens[index], theirs.hidden), "round \(r) row \(row) step 1")
                #expect(try typed(folded[row]).roundDraftSteps == 2)
                drafts[row].append(step1.tokens[index].item(Int32.self))
            }
        }
    }

    /// Context-copy rows inside a cohort: a chained cohort step proposes each
    /// copied row's own next copied token (a row without a copy takes the
    /// head's); when every row is copied, the step runs no head work (head
    /// offsets unchanged) and passes the hiddens through.
    @Test func cohortChainedStepsFollowEachRowsContextCopy() throws {
        let assistant = try assistant(modelType: "qwen4_moe_text", seed: 9505)
        #expect(assistant.usesContextCopy || A.contextCopyOverride == false)
        guard assistant.usesContextCopy, (assistant.maximumDraftTokens ?? 0) >= 3 else { return }
        // 21 tokens, then their first 14 again: the copy proposes 24, 25, 26.
        let copied: [Int] = Array(10 ... 30) + Array(10 ... 23)
        let other: [Int] = (0 ..< 35).map { 40 + ($0 * 7) % 50 }
        func start(_ host: [Int], seed: Int) throws -> any CBv2MTPRequestState {
            let state = assistant.makeRequestState()
            assistant.observeCommittedHostTokens(host[...], startingAt: 0, requestState: state)
            assistant.observeCommittedTarget(
                .init(
                    tokens: MLXArray(host.dropLast().map(Int32.init)).reshaped([1, host.count - 1]),
                    hidden: hidden(host.count - 1, 0.1 + 0.01 * Float(seed))),
                requestState: state)
            return state
        }
        for allCopied in [false, true] {
            let states = [
                try start(copied, seed: 0), try start(allCopied ? copied : other, seed: 1),
            ]
            defer { for s in states { assistant.releaseRequestState(s) } }
            let expectCopy = [true, allCopied]
            var tokens: [MLXArray] = []
            var hiddens: [MLXArray] = []
            for (row, s) in states.enumerated() {
                let step = assistant.draftStep(
                    tokens: MLXArray([Int32(23)]).reshaped([1, 1]), hidden: hidden(1, 0.2),
                    shortlist: nil, requestState: s)
                eval([step.tokens, step.hidden] + assistant.evaluationTargets(for: s))
                #expect(assistant.roundUsesCopiedDrafts(s) == expectCopy[row], "row \(row)")
                if expectCopy[row] { #expect(step.tokens.item(Int32.self) == 24) }
                tokens.append(step.tokens.reshaped([1, 1]))
                hiddens.append(step.hidden)
            }
            let offsets = try states.map { try typed($0).cacheOffset }
            let step = try #require(
                assistant.draftRowsStep(
                    tokens: tokens, hiddens: hiddens, shortlists: [nil, nil],
                    requestStates: states))
            eval(step.tokens + step.hiddens)
            #expect(step.tokens[0].item(Int32.self) == 25)
            if allCopied {
                #expect(step.tokens[1].item(Int32.self) == 25)
                for row in 0 ..< 2 {
                    #expect(try typed(states[row]).cacheOffset == offsets[row])
                    #expect(step.hiddens[row].shape == hiddens[row].shape)
                }
            }
            for s in states { #expect(try typed(s).roundDraftSteps == 2) }
        }
    }

    /// Flash-Next (`qwen4_exp*`) never folds or drafts a cohort together: it
    /// keeps one speculating row, whatever the prefold switch says.
    @Test func flashNextNeverFoldsACohort() throws {
        let assistant = try assistant(modelType: "qwen4_exp_text", seed: 9606)
        assistant.prefoldStorage.forTesting = true
        defer { assistant.prefoldStorage.forTesting = nil }
        #expect(assistant.maximumSpeculativeBatch == 1)
        let states = (0 ..< 2).map { _ in assistant.makeRequestState() }
        defer { for s in states { assistant.releaseRequestState(s) } }
        var windows: [Window] = []
        for (row, s) in states.enumerated() {
            windows.append(
                window(round(assistant, s, history: 9, seed: row), accepted: 1, scale: 0.4))
        }
        let offsets = try states.map { try typed($0).cacheOffset }
        #expect(batchedPrefold(assistant, windows, states) == nil)
        #expect(try states.map { try typed($0).cacheOffset } == offsets)
        #expect(
            assistant.draftRowsStep(
                tokens: windows.map { $0.carry }, hiddens: windows.map { $0.carryHidden },
                shortlists: [nil, nil], requestStates: states) == nil)
    }

    /// The switches around the cohort fold: a common committed width never
    /// folds a cohort ahead; the load-time kernel warm-up switch parses like
    /// every Qwen4 switch; the cohort cap keeps its rollbacks for both
    /// targets.
    @Test func cohortFoldSwitches() {
        #expect(EngineLoopV2.mtpPrefoldsWindow(rows: 1, perRowCommit: false))
        #expect(EngineLoopV2.mtpPrefoldsWindow(rows: 1, perRowCommit: true))
        #expect(EngineLoopV2.mtpPrefoldsWindow(rows: 4, perRowCommit: true))
        #expect(!EngineLoopV2.mtpPrefoldsWindow(rows: 2, perRowCommit: false))
        let key = "DARKBLOOM_QWEN4_PREPARE_MTP_KERNELS"
        #expect(Qwen4ExpTextModel.preparesMTPKernels(environment: [:]))
        for on in ["1", "on", "yes", "true", "x"] {
            #expect(Qwen4ExpTextModel.preparesMTPKernels(environment: [key: on]), "\(on)")
        }
        for off in ["0", "false", "no", "off", " OFF "] {
            #expect(!Qwen4ExpTextModel.preparesMTPKernels(environment: [key: off]), "\(off)")
        }
        let cap = A.cohortMaximumRowsKey
        for model in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp_text"] {
            #expect(A.cohortMaximumRows(modelType: model, environment: [:]) == 5, "\(model)")
            for rollback in [2, 4, 5] {
                #expect(
                    A.cohortMaximumRows(modelType: model, environment: [cap: "\(rollback)"])
                        == rollback, "\(model) \(rollback)")
            }
        }
    }

    /// The cohort fold's acceptance (`acceptedDrafts`): each row's leading
    /// drafts equal to its target tokens (all, some, one, none), zero for a
    /// one-column window.
    @Test func cohortAcceptanceCountsEachRowsLeadingMatches() {
        let drafts = MLXArray([Int32(4), 5, 6, 4, 5, 6, 4, 5, 6, 9, 5, 6]).reshaped([4, 3])
        let targets = MLXArray(
            [Int32(4), 5, 6, 1, 4, 5, 7, 2, 4, 9, 9, 3, 5, 5, 6, 0]
        ).reshaped([4, 4])
        let accepted = A.acceptedDrafts(draftTokens: drafts, targetTokens: targets)
        #expect(accepted.dtype == .int32)
        // Row 3 matches at columns 1 and 2, after its first mismatch: none count.
        #expect(accepted.asArray(Int32.self) == [3, 2, 1, 0])
        let one = A.acceptedDrafts(
            draftTokens: MLXArray.zeros([3, 0], dtype: .int32),
            targetTokens: MLXArray([Int32(1), 2, 3]).reshaped([3, 1]))
        #expect(one.asArray(Int32.self) == [0, 0, 0])
    }

    /// The draft vocabulary tier of a request is the smallest tier above
    /// every committed id (control ids never count), the last tier once past
    /// it under the cap, the whole head without the cap; Flash-Next drafts
    /// over the whole head.
    @Test func draftVocabularyTierBoundaries() {
        func tier(_ maximum: Int, capped: Bool = true, model: String = "qwen4_moe") -> Int? {
            A.resolvedDraftVocabularyRows(
                modelType: model, override: nil, maximumHostToken: maximum, capped: capped)
        }
        #expect(tier(-1) == 65_536)
        #expect(tier(65_535) == 65_536)
        #expect(tier(65_536) == 98_304)
        #expect(tier(131_071) == 131_072)
        #expect(tier(131_072) == 151_680)
        #expect(tier(151_679) == 151_680)
        #expect(tier(151_680) == 151_680)
        #expect(tier(248_043) == 151_680)
        #expect(tier(151_680, capped: false) == nil)
        #expect(tier(100, model: "qwen4_exp_text") == nil)
        #expect(
            A.resolvedDraftVocabularyRows(
                modelType: "qwen4_moe", override: .some(2048), maximumHostToken: 2047) == 2048)
        #expect(
            A.resolvedDraftVocabularyRows(
                modelType: "qwen4_moe", override: .some(2048), maximumHostToken: 2048) == nil)
        #expect(
            A.resolvedDraftVocabularyRows(
                modelType: "qwen4_moe", override: .some(nil), maximumHostToken: 0) == nil)
    }
}

/// Cohort draft steps over a quantized head with more rows than the first
/// draft vocabulary tier (65,600 rows): rows whose committed ids sit below
/// the tier score only its prefix; a row past it moves the whole cohort to
/// the full head. Drafts only: the target verifies every draft.
@Suite("Qwen4 Lightning MTP cohort draft vocabulary", .serialized)
struct Qwen4ExpMTPCohortDraftVocabularyTests {
    private typealias A = Qwen4ExpInlineMTPAssistant

    private func assistant() throws -> Qwen4ExpInlineMTPAssistant {
        try fixture().assistant
    }

    private func fixture() throws -> (
        target: Qwen4ExpTextModel, assistant: Qwen4ExpInlineMTPAssistant
    ) {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_moe_text"
        c.hiddenSize = 64
        c.hiddenLayers = 1
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 32
        c.vocabularySize = 65_600
        c.maxPositionEmbeddings = 256
        c.fullAttentionInterval = 1
        c.layerTypes = ["qwen_sparse_attention"]
        c.hcCount = 2
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 64
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 16
        c.indexerBudget = 16
        c.indexerCompressRatio = 4
        c.numExperts = 1
        c.numExpertsPerTok = 1
        c.sharedExpertIntermediateSize = 64
        c.moeIntermediateSize = 64
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        c.mtpNumHiddenLayers = 1
        MLXRandom.seed(7_311)
        let target = Qwen4ExpTextModel(c)
        quantize(
            model: target, groupSize: 64, bits: 8, mode: .affine,
            filter: { path, _ in path == "lm_head" })
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false)
        eval(target.parameters(), assistant.parameters())
        return (target, assistant)
    }

    private func hidden(_ count: Int, _ scale: Float) -> MLXArray {
        ((MLXArray(0 ..< Int32(count * 128)).asType(.float32).reshaped([1, count, 128]) * 0.001
            + scale)).asType(.bfloat16)
    }

    /// The load-time warm-ups (`Qwen4ExpTextModel.prepare`'s
    /// `prepareConcurrentMTPKernels` and the head's `prepareMTPModuleKernels`)
    /// run on a `qwen4_moe` target with a quantized head past the first draft
    /// tier without trapping, and leave no state behind: a draft round after
    /// them has the bits of the same round before them. Also run it under
    /// `DARKBLOOM_QWEN4_MULTIROW=0` (read once per process): without exact
    /// multirow the warm-ups take no cohort shape, which would trap in QSA.
    @Test func loadTimeWarmupsLeaveDraftsUnchanged() throws {
        let (target, assistant) = try fixture()
        func draftRound() throws -> [MLXArray] {
            let state = assistant.makeRequestState()
            defer { assistant.releaseRequestState(state) }
            let history = (0 ..< 9).map { Int32(3 + ($0 * 13) % 900) }
            assistant.observeCommittedHostTokens(
                history.map(Int.init)[...], startingAt: 0, requestState: state)
            assistant.observeCommittedTarget(
                .init(tokens: MLXArray(history).reshaped([1, 9]), hidden: hidden(9, 0.07)),
                requestState: state)
            var token = MLXArray([Int32(17)]).reshaped([1, 1])
            var h = hidden(1, 0.3)
            var out: [MLXArray] = []
            for _ in 0 ..< 3 {
                let step = assistant.draftStep(
                    tokens: token, hidden: h, shortlist: nil, requestState: state)
                eval([step.tokens, step.hidden] + assistant.evaluationTargets(for: state))
                out += [step.tokens, step.hidden]
                token = step.tokens.reshaped([1, 1])
                h = step.hidden
            }
            let t = try #require(state as? A.RequestState)
            return out + t.caches.flatMap { $0.innerState() }
        }
        let before = try draftRound()
        try target.prepare()
        assistant.prepareMTPModuleKernels()
        let after = try draftRound()
        #expect(before.count == after.count)
        for (index, (a, b)) in zip(before, after).enumerated() {
            #expect(a.shape == b.shape && all(a .== b).item(Bool.self), "array \(index)")
        }
    }

    /// The opt-in envelope warm-up (`DARKBLOOM_QWEN4_MTP_PREWARM_ENVELOPE`,
    /// exercised through the test-only `envelope:` override) warms the extra
    /// widths 5/6 and cohort shapes without trapping and leaves the draft
    /// round bit-identical; the off call records no envelope shape. The
    /// fixture has no GDN or PLE layer, so those subsystems stay at zero.
    @Test func envelopeWarmupsLeaveDraftsUnchangedAndCountTheirShapes() throws {
        let (target, assistant) = try fixture()
        func draftRound() throws -> [MLXArray] {
            let state = assistant.makeRequestState()
            defer { assistant.releaseRequestState(state) }
            let history = (0 ..< 9).map { Int32(3 + ($0 * 13) % 900) }
            assistant.observeCommittedHostTokens(
                history.map(Int.init)[...], startingAt: 0, requestState: state)
            assistant.observeCommittedTarget(
                .init(tokens: MLXArray(history).reshaped([1, 9]), hidden: hidden(9, 0.07)),
                requestState: state)
            var token = MLXArray([Int32(17)]).reshaped([1, 1])
            var h = hidden(1, 0.3)
            var out: [MLXArray] = []
            for _ in 0 ..< 3 {
                let step = assistant.draftStep(
                    tokens: token, hidden: h, shortlist: nil, requestState: state)
                eval([step.tokens, step.hidden] + assistant.evaluationTargets(for: state))
                out += [step.tokens, step.hidden]
                token = step.tokens.reshaped([1, 1])
                h = step.hidden
            }
            let t = try #require(state as? A.RequestState)
            return out + t.caches.flatMap { $0.innerState() }
        }
        Qwen4ExpMTPPrewarmInvocation.reset()
        try target.prepare()
        assistant.prepareMTPModuleKernels(envelope: false)
        #expect(Qwen4ExpMTPPrewarmInvocation.snapshot().isEmpty)
        let before = try draftRound()
        target.prepareConcurrentMTPKernels(envelope: true)
        assistant.prepareMTPModuleKernels(envelope: true)
        let counts = Qwen4ExpMTPPrewarmInvocation.snapshot()
        #expect(counts["target.moe"] == 5)
        #expect(counts["target.hc"] == 17)
        #expect(counts["target.top_two"] == 2)
        #expect(counts["mtp.module"] == 5)
        #expect(counts["target.gdn"] == nil)
        #expect(counts["target.ple"] == nil)
        let after = try draftRound()
        #expect(before.count == after.count)
        for (index, (a, b)) in zip(before, after).enumerated() {
            #expect(a.shape == b.shape && all(a .== b).item(Bool.self), "array \(index)")
        }
        Qwen4ExpMTPPrewarmInvocation.reset()
    }

    @Test func cohortStepsScoreTheSharedTierOrTheWholeHead() throws {
        let assistant = try assistant()
        if A.draftVocabularyOverride != nil || A.draftHeadBits != nil { return }
        // No cohorts without exact multirow (`DARKBLOOM_QWEN4_MULTIROW=0`).
        guard (assistant.maximumSpeculativeBatch ?? 1) > 1 else { return }
        for (label, highest) in [("prefix", [700, 65_535]), ("whole head", [700, 65_550])] {
            let states = highest.map { _ in assistant.makeRequestState() }
            defer { for s in states { assistant.releaseRequestState(s) } }
            var tokens: [MLXArray] = []
            var hiddens: [MLXArray] = []
            for (row, s) in states.enumerated() {
                let history = (0 ..< 9).map { 3 + ($0 * 11 + row) % 500 }
                assistant.observeCommittedHostTokens(
                    (history + [highest[row]])[...], startingAt: 0, requestState: s)
                assistant.observeCommittedTarget(
                    .init(
                        tokens: MLXArray(history.map(Int32.init)).reshaped([1, 9]),
                        hidden: hidden(9, 0.05 * Float(row + 1))),
                    requestState: s)
                let step = assistant.draftStep(
                    tokens: MLXArray([Int32(highest[row])]).reshaped([1, 1]),
                    hidden: hidden(1, 0.3), shortlist: nil, requestState: s)
                eval([step.tokens, step.hidden] + assistant.evaluationTargets(for: s))
                tokens.append(step.tokens.reshaped([1, 1]))
                hiddens.append(step.hidden)
            }
            let step = try #require(
                assistant.draftRowsStep(
                    tokens: tokens, hiddens: hiddens, shortlists: [nil, nil],
                    requestStates: states))
            eval(step.tokens)
            for (row, s) in states.enumerated() {
                let t = try #require(s as? A.RequestState)
                // The step's own head input (`roundRoots`: residual, mixed, draft).
                let mixed = t.roundRoots[t.roundRoots.count - 2]
                let full = assistant.headLogits(mixed)[0..., -1, 0...].asType(.float32)
                let draft = step.tokens[row].item(Int32.self)
                let scored = label == "prefix" ? full[0..., 0 ..< 65_536] : full
                let best = scored.max().item(Float.self)
                let mine = full[0, Int(draft)].item(Float.self)
                if label == "prefix" { #expect(draft < 65_536, "row \(row)") }
                // The kernels differ from the stock head by rounding only.
                #expect(mine >= best - (0.05 * abs(best) + 0.05), "\(label) row \(row)")
            }
        }
    }
}
