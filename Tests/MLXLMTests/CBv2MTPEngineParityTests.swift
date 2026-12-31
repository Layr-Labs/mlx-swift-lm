// CBv2MTPEngineParityTests.swift
//
// Token authority through the real EngineV2. The adversarial drafter proves
// that the first mismatch emits the target correction, never the draft.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

final class CBv2ParityScriptCursor: CBv2MTPPreparedCapture {
    let baseIndices: [Int]
    var step = 0

    init(baseIndices: [Int]) { self.baseIndices = baseIndices }
}

/// Position-keyed deterministic drafter. offset 0 is an oracle; offset 1 is
/// guaranteed to disagree with the probed target continuation.
final class CBv2ParityScriptedDrafter: CBv2MTPDrafter {
    private let script: [Int]
    private let promptLength: Int
    private let offset: Int
    private let offsetsByStep: [Int]?
    private let vocabSize: Int
    var supportsTargetPrefixAcceptance: Bool { true }
    let supportsEarlyDraftSubmission: Bool
    let mtpTargetIdentity: ObjectIdentifier?

    init(
        script: [Int], promptLength: Int, offset: Int, vocabSize: Int,
        target: Gemma4TextModel, offsetsByStep: [Int]? = nil,
        earlyDraftSubmission: Bool = false
    ) {
        self.script = script
        self.promptLength = promptLength
        self.offset = offset
        self.offsetsByStep = offsetsByStep
        self.vocabSize = vocabSize
        self.supportsEarlyDraftSubmission = earlyDraftSubmission
        self.mtpTargetIdentity = ObjectIdentifier(target)
    }

    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        CBv2ParityScriptCursor(
            baseIndices: rows.map { $0.anchor - promptLength + 1 })
    }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let cursor = prepared as! CBv2ParityScriptCursor
        defer { cursor.step += 1 }
        let ids = cursor.baseIndices.map { base -> Int32 in
            let index = base + cursor.step
            let value = index < script.count ? script[index] : 0
            let stepOffset =
                offsetsByStep.flatMap {
                    cursor.step < $0.count ? $0[cursor.step] : nil
                } ?? offset
            return Int32((value + stepOffset) % vocabSize)
        }
        return (MLXArray(ids), hidden)
    }
}

/// The real Gemma drafter, counting the steps that received a coupled
/// selection (`CBv2MTPCoupledStepDrafter`).
final class CBv2CoupledStepSpyDrafter: CBv2MTPCoupledStepDrafter {
    private let base: Gemma4CBv2MTPDrafter
    private(set) var coupledSteps = 0

    init(_ base: Gemma4CBv2MTPDrafter) { self.base = base }

    var mtpTargetIdentity: ObjectIdentifier? { base.mtpTargetIdentity }
    var supportsTargetPrefixAcceptance: Bool { base.supportsTargetPrefixAcceptance }

    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        base.prepare(rows: rows)
    }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        base.draftStep(tokens: tokens, hidden: hidden, prepared: prepared)
    }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture, step: Int,
        selection: CBv2MTPBlockProposalSelection
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        coupledSteps += 1
        return base.draftStep(
            tokens: tokens, hidden: hidden, prepared: prepared, step: step, selection: selection)
    }
}

private final class CBv2ParityConstantSampler: CBv2StepSampler {
    func sample(
        logits: MLXArray, params: [CBv2SamplingParams], requestIDs: [CBv2RequestID],
        stepIndex: Int, pendingSampledTokens: MLXArray?,
        rowContext: () -> [CBv2SamplerRow]
    ) -> MLXArray {
        MLXArray.zeros([params.count], dtype: .int32)
    }
}

/// A full default-sampler implementation that deliberately does NOT adopt the
/// batched grammar protocol. Custom samplers fall back to ordinary decode.
private final class CBv2NonBatchedGrammarSampler: CBv2StepSampler {
    let inner = CBv2DefaultSampler()
    var supportsTokenConstraints: Bool { inner.supportsTokenConstraints }
    var supportsReasoningBudgets: Bool { inner.supportsReasoningBudgets }
    func reasoningBudgetFailure(for id: CBv2RequestID) -> String? {
        inner.reasoningBudgetFailure(for: id)
    }
    func sample(
        logits: MLXArray, params: [CBv2SamplingParams], requestIDs: [CBv2RequestID],
        stepIndex: Int, pendingSampledTokens: MLXArray?,
        rowContext: () -> [CBv2SamplerRow]
    ) -> MLXArray {
        inner.sample(
            logits: logits, params: params, requestIDs: requestIDs, stepIndex: stepIndex,
            pendingSampledTokens: pendingSampledTokens, rowContext: rowContext)
    }
    func takeStepLogprobs() -> CBv2StepLogprobs? { inner.takeStepLogprobs() }
    func requestDidFinish(_ id: CBv2RequestID) { inner.requestDidFinish(id) }
    func confirmSampledTokens(_ tokens: [Int], requestIDs: [CBv2RequestID]) {
        inner.confirmSampledTokens(tokens, requestIDs: requestIDs)
    }
    func tokenConstraintFailure(for id: CBv2RequestID) -> String? {
        inner.tokenConstraintFailure(for: id)
    }
    var supportsConstrainedChainedDecode: Bool { inner.supportsConstrainedChainedDecode }
    func takeInvalidatedChainedRows() -> [CBv2RequestID] { inner.takeInvalidatedChainedRows() }
    func redrawChainedSuccessor(logits: MLXArray, requestIDs: [CBv2RequestID]) -> MLXArray? {
        inner.redrawChainedSuccessor(logits: logits, requestIDs: requestIDs)
    }
    var supportsMTPTargetPrefix: Bool { inner.supportsMTPTargetPrefix }
    func mtpCoupledDraftProposal(
        logits: MLXArray, params: [CBv2SamplingParams], requestIDs: [CBv2RequestID],
        stepBases: [Int]
    ) -> MLXArray? {
        inner.mtpCoupledDraftProposal(
            logits: logits, params: params, requestIDs: requestIDs, stepBases: stepBases)
    }
    func mtpVerifySample(
        logits: MLXArray, params: [CBv2SamplingParams], requestIDs: [CBv2RequestID],
        stepBases: [Int]
    ) -> MLXArray? {
        inner.mtpVerifySample(
            logits: logits, params: params, requestIDs: requestIDs, stepBases: stepBases)
    }
    func mtpVerifySample(
        logits: MLXArray, params: [CBv2SamplingParams], requestIDs: [CBv2RequestID],
        stepBases: [Int], penalties: CBv2MTPVerifyPenalties?
    ) -> MLXArray? {
        inner.mtpVerifySample(
            logits: logits, params: params, requestIDs: requestIDs, stepBases: stepBases,
            penalties: penalties)
    }
    func mtpVerifyTypical(
        logits: MLXArray, draftIDs: MLXArray, delta: Float, params: [CBv2SamplingParams],
        requestIDs: [CBv2RequestID], stepBases: [Int]
    ) -> (tokens: MLXArray, accept: MLXArray)? {
        inner.mtpVerifyTypical(
            logits: logits, draftIDs: draftIDs, delta: delta, params: params,
            requestIDs: requestIDs, stepBases: stepBases)
    }
    func mtpVerifyTypical(
        logits: MLXArray, draftIDs: MLXArray, delta: Float, params: [CBv2SamplingParams],
        requestIDs: [CBv2RequestID], stepBases: [Int], penalties: CBv2MTPVerifyPenalties?
    ) -> (tokens: MLXArray, accept: MLXArray)? {
        inner.mtpVerifyTypical(
            logits: logits, draftIDs: draftIDs, delta: delta, params: params,
            requestIDs: requestIDs, stepBases: stepBases, penalties: penalties)
    }
    func mtpRoundDidCommit(requestIDs: [CBv2RequestID]) {
        inner.mtpRoundDidCommit(requestIDs: requestIDs)
    }
    var supportsMTPPenaltyVerification: Bool { inner.supportsMTPPenaltyVerification }
    var supportsMTPRepetitionPenaltyVerification: Bool {
        inner.supportsMTPRepetitionPenaltyVerification
    }
    var supportsMTPLogitBiasVerification: Bool { inner.supportsMTPLogitBiasVerification }
}

private final class CBv2MTPNoopConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let maxTokens: Int
    let fallbackTokenID = 0
    let initialState = 0
    private let vocabSize: Int

    init(maxTokens: Int, vocabSize: Int) {
        self.maxTokens = maxTokens
        self.vocabSize = vocabSize
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        remainingTokens > 0 ? Array(0 ..< vocabSize) : []
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        tokenID >= 0 && tokenID < vocabSize ? 0 : nil
    }
}

private final class CBv2MTPPathConstraint: CBv2TokenConstraint, Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let path: [Int]
    let failureAt: Int?
    var maxTokens: Int { path.count }

    init(_ path: [Int], failureAt: Int? = nil) {
        self.path = path
        self.failureAt = failureAt
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard path.indices.contains(state), remainingTokens > 0, state != failureAt else {
            return []
        }
        return [path[state]]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard path.indices.contains(state), tokenID == path[state] else { return nil }
        return state + 1
    }
}

private final class CBv2MTPBranchConstraint: CBv2TokenConstraint, Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let maxTokens = 12

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard remainingTokens > 0 else { return [] }
        if remainingTokens == 1 { return [254] }
        return [30 + state * 17, 31 + state * 17]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        let allowed = allowedTokenIDs(state: state, remainingTokens: maxTokens - state)
        return allowed.contains(tokenID) ? state + 1 : nil
    }
}

private final class CBv2MTPPreviewPathConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let path: [Int]
    let failureAt: Int?
    var maxTokens: Int { path.count }
    private let lock = NSLock()
    private var confirmed: [Int] = []
    private var previews: [Int] = []
    var allowsSpeculativeGrammarPreview: Bool { true }
    var confirmedTransitions: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return confirmed
    }
    var previewTransitions: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return previews
    }
    init(_ path: [Int], failureAt: Int? = nil) {
        self.path = path
        self.failureAt = failureAt
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard path.indices.contains(state), remainingTokens > 0, state != failureAt else {
            return []
        }
        return [path[state]]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        confirmed.append(tokenID)
        guard path.indices.contains(state), tokenID == path[state] else { return nil }
        return state + 1
    }

    func previewNextState(state: Int, tokenID: Int) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        previews.append(tokenID)
        guard path.indices.contains(state), tokenID == path[state] else { return nil }
        return state + 1
    }
}

private final class CBv2MTPPreviewBranchConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let maxTokens = 12
    var allowsSpeculativeGrammarPreview: Bool { true }
    private let lock = NSLock()
    private var previews = 0
    var previewCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return previews
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard remainingTokens > 0 else { return [] }
        if remainingTokens == 1 { return [254] }
        return [30 + state * 17, 31 + state * 17]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        let allowed = allowedTokenIDs(state: state, remainingTokens: maxTokens - state)
        return allowed.contains(tokenID) ? state + 1 : nil
    }

    func previewNextState(state: Int, tokenID: Int) -> Int? {
        lock.lock()
        previews += 1
        lock.unlock()
        let allowed = allowedTokenIDs(state: state, remainingTokens: maxTokens - state)
        return allowed.contains(tokenID) ? state + 1 : nil
    }
}

private final class CBv2MTPPreviewDraftBranchConstraint: CBv2TokenConstraint, Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let maxTokens = 12
    var allowsSpeculativeGrammarPreview: Bool { true }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard remainingTokens > 0 else { return [] }
        switch state {
        case 0: return [10, 11]
        case 1: return [20, 21]
        case 2: return [22, 23]
        case 3: return [30, 31]
        case 4: return [32, 33]
        default: return []
        }
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        switch state {
        case 0:
            if tokenID == 10 { return 1 }
            if tokenID == 11 { return 2 }
            return nil
        case 1: return [20, 21].contains(tokenID) ? 3 : nil
        case 2: return [22, 23].contains(tokenID) ? 4 : nil
        case 3: return [30, 31].contains(tokenID) ? 5 : nil
        case 4: return [32, 33].contains(tokenID) ? 6 : nil
        default: return nil
        }
    }

    func previewNextState(state: Int, tokenID: Int) -> Int? {
        nextState(state: state, tokenID: tokenID)
    }
}

private final class CBv2MTPDeclaredPreviewOnlyConstraint: CBv2TokenConstraint, Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let path: [Int]
    var maxTokens: Int { path.count }
    var allowsSpeculativeGrammarPreview: Bool { true }

    init(_ path: [Int]) { self.path = path }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard path.indices.contains(state), remainingTokens > 0 else { return [] }
        return [path[state]]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard path.indices.contains(state), tokenID == path[state] else { return nil }
        return state + 1
    }
}

private final class CBv2MTPBrokenPreviewConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let path: [Int]
    var maxTokens: Int { path.count }
    private let lock = NSLock()
    private var previews = 0
    var allowsSpeculativeGrammarPreview: Bool { true }
    var previewCalls: Int {
        lock.lock()
        defer { lock.unlock() }
        return previews
    }

    init(_ path: [Int]) { self.path = path }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard path.indices.contains(state), remainingTokens > 0 else { return [] }
        return [path[state]]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard path.indices.contains(state), tokenID == path[state] else { return nil }
        return state + 1
    }

    func previewNextState(state: Int, tokenID: Int) -> Int? {
        lock.lock()
        previews += 1
        lock.unlock()
        return nil
    }
}

private final class CBv2MTPPreviewUnmaskedConstraint: CBv2TokenConstraint, Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let maxTokens = 2
    var allowsSpeculativeGrammarPreview: Bool { true }

    func leavesUnmasked(state: Int) -> Bool { state == 0 }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard state == 1, remainingTokens > 0 else { return [] }
        return [42]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        if state == 0 { return tokenID >= 0 && tokenID < 64 ? 1 : nil }
        if state == 1, tokenID == 42 { return 2 }
        return nil
    }

    func previewNextState(state: Int, tokenID: Int) -> Int? {
        nextState(state: state, tokenID: tokenID)
    }
}

private final class CBv2MTPPreviewFallbackAcceptedConstraint: CBv2TokenConstraint,
    @unchecked Sendable
{
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let path: [Int]
    let failureAt: Int
    var maxTokens: Int { path.count }
    var fallbackTokenID: Int { path[failureAt] }
    private let lock = NSLock()
    private var previews = 0
    var allowsSpeculativeGrammarPreview: Bool { true }
    var previewCalls: Int {
        lock.lock()
        defer { lock.unlock() }
        return previews
    }

    init(_ path: [Int], failureAt: Int) {
        self.path = path
        self.failureAt = failureAt
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard path.indices.contains(state), remainingTokens > 0 else { return [] }
        if state == failureAt { return [] }
        return [path[state]]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard path.indices.contains(state), tokenID == path[state] else { return nil }
        return state + 1
    }

    func previewNextState(state: Int, tokenID: Int) -> Int? {
        lock.lock()
        previews += 1
        lock.unlock()
        guard path.indices.contains(state), tokenID == path[state] else { return nil }
        return state + 1
    }
}

final class CBv2MTPInterningConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let path: [Int]
    var maxTokens: Int { path.count }
    private let lock = NSLock()
    private var states: [[Int]] = [[]]
    private var transitions: [Int] = []

    init(_ path: [Int]) { self.path = path }

    var confirmedTransitions: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return transitions
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        lock.lock()
        defer { lock.unlock() }
        guard states.indices.contains(state), remainingTokens > 0 else { return [] }
        let index = states[state].count
        return path.indices.contains(index) ? [path[index]] : []
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        transitions.append(tokenID)
        guard states.indices.contains(state) else { return nil }
        var prefix = states[state]
        guard path.indices.contains(prefix.count), path[prefix.count] == tokenID else { return nil }
        prefix.append(tokenID)
        if let existing = states.firstIndex(of: prefix) { return existing }
        guard states.count <= maxTokens else { return nil }
        states.append(prefix)
        return states.count - 1
    }
}

private final class CBv2MTPMixedScriptedDrafter: CBv2MTPDrafter {
    private final class Cursor: CBv2MTPPreparedCapture {
        let rows: [(plan: Int, start: Int)]
        var step = 0
        init(_ rows: [(plan: Int, start: Int)]) { self.rows = rows }
    }
    let mtpTargetIdentity: ObjectIdentifier?
    let paths: [[Int]]
    let promptLengths: [Int]
    let rejectionPositions: [Int]

    init(target: Gemma4TextModel, paths: [[Int]], promptLengths: [Int], rejections: [Int]) {
        mtpTargetIdentity = ObjectIdentifier(target)
        self.paths = paths
        self.promptLengths = promptLengths
        self.rejectionPositions = rejections
    }

    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        Cursor(
            rows.map { row in
                let plan = promptLengths.indices.last { promptLengths[$0] <= row.anchor + 1 }!
                return (plan, row.anchor - promptLengths[plan] + 1)
            })
    }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let cursor = prepared as! Cursor
        defer { cursor.step += 1 }
        let proposed = cursor.rows.map { row -> Int32 in
            let index = row.start + cursor.step
            let path = paths[row.plan]
            let token = path.indices.contains(index) ? path[index] : 0
            return Int32(token + (cursor.step == rejectionPositions[row.plan] ? 1 : 0))
        }
        return (MLXArray(proposed), hidden)
    }
}

/// How `CBv2StepMaskDrafter` guesses the tokens each request writes alone.
enum CBv2ScriptedGuess: CaseIterable, Sendable { case right, wrong, random, mixed }

/// A drafter without request state, as Gemma's, whose target masks constrained rows in the
/// step. Requests are told apart by their prompt lengths, which must lie farther apart than
/// their answers are long.
private final class CBv2StepMaskDrafter: CBv2MTPStepGrammarSource {
    private final class Cursor: CBv2MTPPreparedCapture {
        let rows: [(plan: Int, start: Int)]
        var step = 0
        init(_ rows: [(plan: Int, start: Int)]) { self.rows = rows }
    }
    let mtpTargetIdentity: ObjectIdentifier?
    let masksGrammarInStep: Bool
    let commitsAcceptedPrefixPerRow: Bool
    var supportsTargetPrefixAcceptance: Bool { true }
    private let answers: [[Int]]
    private let promptLengths: [Int]
    private let guess: CBv2ScriptedGuess

    init(
        target: Gemma4TextModel, answers: [[Int]], promptLengths: [Int], guess: CBv2ScriptedGuess,
        inStep: Bool, perRow: Bool
    ) {
        mtpTargetIdentity = ObjectIdentifier(target)
        self.answers = answers
        self.promptLengths = promptLengths
        self.guess = guess
        masksGrammarInStep = inStep
        commitsAcceptedPrefixPerRow = perRow
    }

    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        Cursor(
            rows.map { row in
                let plan = promptLengths.indices.last { promptLengths[$0] <= row.anchor + 1 }!
                return (plan, row.anchor - promptLengths[plan] + 1)
            })
    }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let cursor = prepared as! Cursor
        defer { cursor.step += 1 }
        let drafts = cursor.rows.map { row -> Int32 in
            let index = row.start + cursor.step
            let answer = answers[row.plan]
            let right = answer.indices.contains(index) ? answer[index] : 1
            let any = (index * 97 + row.plan * 31 + 13) % 255 + 1
            return switch guess {
            case .right: Int32(right)
            case .wrong: Int32(right % 255 + 1)
            case .random: Int32(any)
            case .mixed: Int32(index % 3 == 2 ? any : right)
            }
        }
        return (MLXArray(drafts), hidden)
    }
}

/// Submits `requests` in one frame of the engine's queue, so that no step runs before all of
/// them have arrived: which rows share a step does not depend on how busy the machine is.
func cbv2SubmitTogether(_ engine: EngineV2, _ requests: [CBv2Request]) throws
    -> [AsyncStream<CBv2Event>]
{
    var streams: [AsyncStream<CBv2Event>] = []
    try engine.loopForTesting.onEngineQueueSync {
        for request in requests { streams.append(try engine.submit(request)) }
    }
    return streams
}

/// Refuses about a quarter of the vocabulary at every position; nothing is allowed at
/// `deadState`. `previews` false: no pure preview, as most tool grammars. `confirmed` hears of
/// every confirmed token's new state, on the engine's queue.
final class CBv2QuarterConstraint: CBv2TokenConstraint, Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let maxTokens: Int
    let deadState: Int?
    let previews: Bool
    let confirmed: (@Sendable (Int) -> Void)?

    init(
        deadState: Int? = nil, previews: Bool = true, maxTokens: Int = 12,
        confirmed: (@Sendable (Int) -> Void)? = nil
    ) {
        self.confirmed = confirmed
        self.maxTokens = maxTokens
        self.deadState = deadState
        self.previews = previews
    }

    private func admits(_ token: Int, _ state: Int) -> Bool {
        state != deadState && (1 ..< 256).contains(token) && (token * 5 + state) % 4 != 1
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        remainingTokens > 0 ? (0 ..< 256).filter { admits($0, state) } : []
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard admits(tokenID, state) else { return nil }
        confirmed?(state + 1)
        return state + 1
    }
    var allowsSpeculativeGrammarPreview: Bool { previews }
    func previewNextState(state: Int, tokenID: Int) -> Int? {
        previews && admits(tokenID, state) ? state + 1 : nil
    }
    func maskCacheKey(state: Int, remainingTokens: Int) -> Int? {
        remainingTokens > 0 && state != deadState ? state % 4 : nil
    }
}

@Suite("CBv2MTPEngineParity", .serialized)
struct CBv2MTPEngineParityTests {
    private let vocabSize = 256
    private let hiddenSize = 64
    private let slidingWindow = 16
    private let k = 2

    private func targetConfig(
        tieWordEmbeddings: Bool = true
    ) throws -> Gemma4TextConfiguration {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": \(hiddenSize),
                "num_hidden_layers": 6,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "head_dim": 32,
                "global_head_dim": 32,
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 2,
                "layer_types": ["sliding_attention", "full_attention",
                                "full_attention", "sliding_attention",
                                "sliding_attention", "full_attention"],
                "sliding_window": \(slidingWindow),
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": \(tieWordEmbeddings),
                "vocab_size": \(vocabSize),
                "vocab_size_per_layer_input": \(vocabSize),
                "rms_norm_eps": 1e-6,
                "hidden_size_per_layer_input": 0,
                "use_double_wide_mlp": false
            }
            """
        return try JSONDecoder.json5().decode(
            Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func drafterConfig() throws -> Gemma4AssistantConfiguration {
        let json = """
            {
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": \(hiddenSize),
                "use_ordered_embeddings": false,
                "num_centroids": 16,
                "centroid_intermediate_top_k": 4,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 2,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "head_dim": 32,
                    "global_head_dim": 32,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "sliding_window": \(slidingWindow),
                    "final_logit_softcapping": null,
                    "tie_word_embeddings": true,
                    "vocab_size": \(vocabSize),
                    "vocab_size_per_layer_input": \(vocabSize),
                    "rms_norm_eps": 1e-6,
                    "hidden_size_per_layer_input": 0,
                    "use_double_wide_mlp": false
                }
            }
            """
        return try JSONDecoder.json5().decode(
            Gemma4AssistantConfiguration.self, from: Data(json.utf8))
    }

    private struct Fixture {
        let target: Gemma4TextModel
        let drafter: Gemma4AssistantDraftModel
    }

    private func makeFixture(
        seed: UInt64 = 0x9A7E, deterministicTarget: Bool = false
    ) throws -> Fixture {
        MLXRandom.seed(seed)
        let target = Gemma4TextModel(
            try targetConfig(tieWordEmbeddings: !deterministicTarget))
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        if deterministicTarget { stabilizeCBv2MTPGreedyCycleTarget(target) }
        eval(target, drafter)
        return Fixture(target: target, drafter: drafter)
    }

    private func makeEngine(
        target: Gemma4TextModel, drafter: (any CBv2MTPDrafter)?,
        maxSpeculativeBatch: Int = 4, maxConcurrent: Int = 4,
        fixedDepth: Int? = nil,
        sampler: CBv2StepSampler = CBv2DefaultSampler(),
        verificationMode: CBv2MTPVerificationMode = .serialTarget,
        maxAutomaticRectangularTokens: Int = 8,
        constrainedSpeculation: Bool = false, needsPreview: Bool = false,
        needsCompany: Bool = false,
        batchedGrammarVerification: Bool = false,
        coupledProposals: Bool = false,
        requestProbeDepth: Int? = nil,
        adaptiveMaxDepth: Int? = nil,
        probedDepths: [Int]? = nil
    ) -> EngineV2 {
        let kinds = target.cbv2LayerKinds
        let depth = fixedDepth ?? adaptiveMaxDepth ?? k
        // A request-probe engine is adaptive (no fixed depth) up to `adaptiveMaxDepth ?? k`.
        var mtpConfig = CBv2MTPConfig(
            enabled: drafter != nil, maxDraftTokens: depth,
            maxSpeculativeBatch: maxSpeculativeBatch,
            fixedDraftTokens: requestProbeDepth == nil ? depth : nil,
            verificationMode: verificationMode,
            maxAutomaticRectangularTokens: maxAutomaticRectangularTokens,
            constrainedSpeculation: constrainedSpeculation,
            batchedGrammarVerification: batchedGrammarVerification,
            coupledProposals: coupledProposals,
            requestProbeDepth: requestProbeDepth,
            probedDraftTokensByDecodeRows: probedDepths)
        mtpConfig.constrainedSpeculationNeedsPreview = needsPreview
        mtpConfig.constrainedRowsDraftOnlyInCompany = needsCompany
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target),
            layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 28)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: sampler,
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: maxConcurrent, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            mtpDrafter: drafter,
            mtpConfig: mtpConfig)
    }

    private func realDrafter(_ fixture: Fixture) throws -> Gemma4CBv2MTPDrafter {
        try Gemma4CBv2MTPDrafter(drafter: fixture.drafter, target: fixture.target)
    }

    private func request(id: UInt64, prompt: [Int], maxTokens: Int) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: maxTokens)
    }

    private func run(
        _ engine: EngineV2, _ request: CBv2Request
    ) async throws -> CBv2SchedCollected {
        await cbv2SchedCollect(try engine.submit(request))
    }

    private func baseline(
        _ fixture: Fixture, prompt: [Int], maxTokens: Int, id: UInt64 = 1
    ) async throws -> CBv2SchedCollected {
        let engine = makeEngine(target: fixture.target, drafter: nil)
        let result = try await run(engine, request(id: id, prompt: prompt, maxTokens: maxTokens))
        await engine.shutdown()
        return result
    }

    private func expectAccounting(_ metrics: CBv2MTPMetrics) {
        #expect(metrics.active)
        #expect((0 ... k).contains(metrics.selectedDepth))
        #expect(metrics.depthSelections[k, default: 0] > 0)
        #expect(metrics.proposedTokens == metrics.draftedTokens)
        #expect(metrics.draftedTokens >= metrics.rounds)
        #expect(metrics.draftedTokens <= metrics.rounds * k)
        #expect(metrics.acceptedTokens <= metrics.draftedTokens)
        #expect(metrics.acceptedTokens <= metrics.emittedTokens)
        #expect(metrics.emittedTokens >= metrics.rounds)
        #expect(metrics.emittedTokens <= metrics.acceptedTokens + metrics.rounds)
        #expect(metrics.perPositionAccepted.reduce(0, +) == metrics.acceptedTokens)
        for position in metrics.perPositionAccepted.indices.dropFirst() {
            #expect(
                metrics.perPositionAccepted[position]
                    <= metrics.perPositionAccepted[position - 1])
        }
    }

    /// One to four requests on a drafter without request state: two under a grammar, one of
    /// which runs dry, one without and one under a grammar again. With the masks in the step or
    /// at finalize, one width for all rows or each its own, whatever the drafts are: the tokens
    /// and finish reasons of each request alone in plain decode.
    @Test(arguments: CBv2ScriptedGuess.allCases, [Float(0), 1])
    func stepMasksNeedNoRequestState(_ guess: CBv2ScriptedGuess, _ temperature: Float)
        async throws
    {
        let fixture = try makeFixture(deterministicTarget: true)
        let lengths = [5, 25, 45, 65]
        func item(_ index: Int) -> CBv2Request {
            var item = request(
                id: UInt64(8100 + index),
                prompt: (0 ..< lengths[index]).map { 1 + ($0 * 7 + index) % 200 }, maxTokens: 12)
            item.sampling = .init(
                temperature: temperature, topP: 0.95, topK: temperature > 0 ? 40 : 0,
                seed: UInt64(70 + index))
            item.stopTokens = [0]
            item.tokenConstraint =
                index == 2 ? nil : CBv2QuarterConstraint(deadState: index == 1 ? 7 : nil)
            return item
        }
        var expected: [CBv2SchedCollected] = []
        for index in lengths.indices {
            let alone = makeEngine(target: fixture.target, drafter: nil, maxConcurrent: 1)
            expected.append(try await run(alone, item(index)))
            await alone.shutdown()
        }
        for rows in 1 ... 4 {
            for (inStep, perRow) in [(true, true), (true, false), (false, true)] {
                let engine = makeEngine(
                    target: fixture.target,
                    drafter: CBv2StepMaskDrafter(
                        target: fixture.target, answers: expected.map(\.tokens),
                        promptLengths: lengths, guess: guess, inStep: inStep, perRow: perRow),
                    verificationMode: .rectangular, constrainedSpeculation: true,
                    needsPreview: true)
                let streams = try cbv2SubmitTogether(engine, (0 ..< rows).map(item))
                for (index, stream) in streams.enumerated() {
                    let actual = await cbv2SchedCollect(stream)
                    let label = "\(rows) rows, request \(index), in step \(inStep)"
                    #expect(actual.tokens == expected[index].tokens, "\(label)")
                    #expect(actual.finishReason == expected[index].finishReason, "\(label)")
                }
                let metrics = try #require(engine.mtpMetricsSnapshot())
                await engine.shutdown()
                #expect(metrics.rounds > 0)
                if guess == .right { #expect(metrics.acceptedTokens > 0) }
                let drawn = metrics.controllerFallbacks["grammar_drawn_in_step"] ?? 0
                #expect(inStep ? drawn > 0 : drawn == 0)
            }
        }
    }

    /// `constrainedRowsDraftOnlyInCompany`: a lone row under a grammar never drafts; beside
    /// another row it does, and stops when that row has left. A lone free row drafts as ever.
    @Test func aLoneGrammarRowWaitsForCompany() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        func item(_ index: Int, constrained: Bool = true, maxTokens: Int = 12) -> CBv2Request {
            var item = request(
                id: UInt64(8300 + index),
                prompt: (0 ..< 5 + 20 * index).map { 1 + ($0 * 7 + index) % 200 },
                maxTokens: maxTokens)
            item.stopTokens = [0]
            item.tokenConstraint = constrained ? CBv2QuarterConstraint(maxTokens: maxTokens) : nil
            return item
        }
        func drafted(_ items: [CBv2Request]) async throws -> Int {
            var expected: [CBv2SchedCollected] = []
            for item in items {
                let alone = makeEngine(target: fixture.target, drafter: nil, maxConcurrent: 1)
                expected.append(try await run(alone, item))
                await alone.shutdown()
            }
            let engine = makeEngine(
                target: fixture.target,
                drafter: CBv2StepMaskDrafter(
                    target: fixture.target, answers: expected.map(\.tokens),
                    promptLengths: items.map(\.promptTokens.count), guess: .right, inStep: true,
                    perRow: true),
                verificationMode: .rectangular, constrainedSpeculation: true, needsPreview: true,
                needsCompany: true)
            let streams = try cbv2SubmitTogether(engine, items)
            for (index, stream) in streams.enumerated() {
                let actual = await cbv2SchedCollect(stream)
                #expect(actual.tokens == expected[index].tokens)
                #expect(actual.finishReason == expected[index].finishReason)
            }
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            return metrics.draftedTokens
        }
        #expect(try await drafted([item(0)]) == 0)
        #expect(try await drafted([item(0, constrained: false)]) > 0)
        let pair = try await drafted([item(0), item(1)])
        let uneven = try await drafted([item(0, maxTokens: 5), item(1)])
        #expect(pair > 0 && uneven > 0 && uneven < pair, "\(pair) and \(uneven)")
    }

    /// A constrained request that joins while another one writes, whatever the drafts are:
    /// both have the tokens of the request alone. Neither drafts before the other is there. The
    /// second one is submitted when the first one's grammar confirms its fourth token.
    @Test(arguments: CBv2ScriptedGuess.allCases, [Float(0), 1])
    func aGrammarRowJoinsInTheMiddle(_ guess: CBv2ScriptedGuess, _ temperature: Float) async throws
    {
        /// Engine queue only until the first request has finished.
        final class Join: @unchecked Sendable {
            var submit: (() throws -> AsyncStream<CBv2Event>)?
            var stream: AsyncStream<CBv2Event>?
            var draftedBefore: Int?
        }
        let join = Join()
        let fixture = try makeFixture(deterministicTarget: true)
        let lengths = [5, 65]
        let joins: @Sendable (Int) -> Void = { state in
            guard state == 4, let submit = join.submit else { return }
            join.submit = nil
            join.stream = try? submit()
        }
        let items = [56, 12].enumerated().map { (index: Int, maxTokens: Int) -> CBv2Request in
            var item = request(
                id: UInt64(8400 + index),
                prompt: (0 ..< lengths[index]).map { 1 + ($0 * 7 + index) % 200 },
                maxTokens: maxTokens)
            item.sampling = .init(
                temperature: temperature, topP: 0.95, topK: temperature > 0 ? 40 : 0,
                seed: UInt64(90 + index))
            item.stopTokens = [0]
            item.tokenConstraint = CBv2QuarterConstraint(
                maxTokens: maxTokens, confirmed: index == 1 ? nil : joins)
            return item
        }
        var expected: [CBv2SchedCollected] = []
        for item in items {
            let alone = makeEngine(target: fixture.target, drafter: nil, maxConcurrent: 1)
            expected.append(try await run(alone, item))
            await alone.shutdown()
        }
        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2StepMaskDrafter(
                target: fixture.target, answers: expected.map(\.tokens), promptLengths: lengths,
                guess: guess, inStep: true, perRow: true),
            verificationMode: .rectangular, constrainedSpeculation: true, needsPreview: true,
            needsCompany: true)
        join.submit = {
            join.draftedBefore = engine.mtpMetricsSnapshot()?.draftedTokens
            return try engine.submit(items[1])
        }
        let first = await cbv2SchedCollect(try engine.submit(items[0]))
        let joiner = await cbv2SchedCollect(try #require(join.stream))
        #expect(join.draftedBefore == 0)
        #expect(joiner.tokens == expected[1].tokens)
        #expect(joiner.finishReason == expected[1].finishReason)
        #expect(first.tokens == expected[0].tokens)
        #expect(first.finishReason == expected[0].finishReason)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()
        #expect(metrics.draftedTokens > 0)
        #expect(metrics.controllerFallbacks["grammar_drawn_in_step"] ?? 0 > 0)
    }

    /// `constrainedSpeculationNeedsPreview`: a grammar without a pure preview keeps its row,
    /// and so the rows beside it, target-only; one with it drafts.
    @Test func onlyGrammarsWithAPreviewDraft() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        for previews in [true, false] {
            for needed in [true, false] {
                var item = request(id: 8200, prompt: [3, 7, 11, 19, 23], maxTokens: 12)
                item.stopTokens = [0]
                item.tokenConstraint = CBv2QuarterConstraint(previews: previews)
                let oracle = makeEngine(target: fixture.target, drafter: nil)
                let expected = try await run(oracle, item)
                await oracle.shutdown()
                let engine = makeEngine(
                    target: fixture.target, drafter: try realDrafter(fixture),
                    verificationMode: .rectangular, constrainedSpeculation: true,
                    needsPreview: needed)
                let actual = try await run(engine, item)
                let metrics = try #require(engine.mtpMetricsSnapshot())
                await engine.shutdown()
                #expect(actual.tokens == expected.tokens)
                #expect((metrics.draftedTokens > 0) == (previews || !needed))
                let drawn = metrics.controllerFallbacks["grammar_drawn_in_step"] ?? 0
                #expect((drawn > 0) == previews)
            }
        }
    }

    @Test func constrainedRowsStayTargetOnlyWhenMTPIsEnabled() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let maxTokens = 8
        var constrained = request(id: 991, prompt: prompt, maxTokens: maxTokens)
        constrained.tokenConstraint = CBv2MTPNoopConstraint(
            maxTokens: maxTokens, vocabSize: vocabSize)

        let expected = try await baseline(
            fixture, prompt: prompt, maxTokens: maxTokens, id: 991)
        let engine = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture))
        let actual = try await run(engine, constrained)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(actual.tokens == expected.tokens)
        #expect(metrics.rounds == 0)
        #expect(metrics.seedSteps == 0)
        #expect(metrics.proposedTokens == 0)
    }

    @Test(.tags(.integration))
    func grammarMTPMatchesConstrainedNonSpeculativeOracleInMixedBatch() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        var constrained = request(id: 991, prompt: prompt, maxTokens: path.count)
        constrained.stopTokens = [0]
        constrained.tokenConstraint = CBv2MTPPathConstraint(path)
        let ordinary = request(id: 992, prompt: prompt, maxTokens: path.count)

        let oracle = makeEngine(target: fixture.target, drafter: nil)
        let expectedConstrained = try await run(oracle, constrained)
        let expectedOrdinary = try await run(oracle, ordinary)
        await oracle.shutdown()
        #expect(expectedConstrained.tokens == path)

        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2ParityScriptedDrafter(
                script: path, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: fixture.target),
            constrainedSpeculation: true)
        let constrainedStream = try engine.submit(constrained)
        let ordinaryStream = try engine.submit(ordinary)
        let actualConstrained = await cbv2SchedCollect(constrainedStream)
        let actualOrdinary = await cbv2SchedCollect(ordinaryStream)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(actualConstrained.tokens == expectedConstrained.tokens)
        #expect(actualConstrained.finishReason == expectedConstrained.finishReason)
        #expect(actualOrdinary.tokens == expectedOrdinary.tokens)
        #expect(actualOrdinary.finishReason == expectedOrdinary.finishReason)
        #expect((actualConstrained.usage?.timing.mtpRounds ?? 0) > 0)
        #expect((actualOrdinary.usage?.timing.mtpRounds ?? 0) > 0)
        #expect(metrics.rounds > 0)
        #expect(metrics.acceptedTokens > 0)
    }

    @Test(.tags(.integration))
    func grammarRejectsInvalidDraftsAndMasksBonusTokens() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        var item = request(id: 993, prompt: prompt, maxTokens: path.count)
        item.stopTokens = [0]
        item.tokenConstraint = CBv2MTPPathConstraint(path)
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        let expected = try await run(oracle, item)
        await oracle.shutdown()
        #expect(expected.tokens == path)

        for mode in [CBv2MTPVerificationMode.serialTarget, .rectangular] {
            for offsets in [[1, 0], [0, 1], [0, 0]] {
                let engine = makeEngine(
                    target: fixture.target,
                    drafter: CBv2ParityScriptedDrafter(
                        script: expected.tokens, promptLength: prompt.count, offset: 0,
                        vocabSize: vocabSize, target: fixture.target, offsetsByStep: offsets),
                    verificationMode: mode, constrainedSpeculation: true)
                let actual = try await run(engine, item)
                let metrics = try #require(engine.mtpMetricsSnapshot())
                await engine.shutdown()
                #expect(actual.tokens == expected.tokens)
                #expect(actual.finishReason == expected.finishReason)
                #expect(actual.usage?.completionTokens == expected.usage?.completionTokens)
                #expect(metrics.rounds > 0)
                if offsets == [1, 0] { #expect(metrics.acceptedTokens == 0) }
                if offsets == [0, 0] { #expect(metrics.acceptedTokens > 0) }
            }
        }
    }

    @Test(.tags(.integration))
    func grammarSeededSamplingMatchesOracleAndHonorsClosingBudget() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        var item = request(id: 994, prompt: prompt, maxTokens: 12)
        item.sampling = .init(temperature: 1.3, topP: 0.9, topK: 8, minP: 0.05, seed: 1234)
        item.stopTokens = [0]
        item.tokenConstraint = CBv2MTPBranchConstraint()
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        let expected = try await run(oracle, item)
        await oracle.shutdown()
        #expect(expected.tokens.count == 12)
        #expect(expected.tokens.last == 254)
        for offset in [0, 1] {
            let engine = makeEngine(
                target: fixture.target,
                drafter: CBv2ParityScriptedDrafter(
                    script: expected.tokens, promptLength: prompt.count, offset: offset,
                    vocabSize: vocabSize, target: fixture.target),
                verificationMode: .rectangular, constrainedSpeculation: true)
            let actual = try await run(engine, item)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(metrics.rounds > 0)
            if offset == 0 { #expect(metrics.acceptedTokens > 0) }
        }
    }

    @Test(.tags(.integration))
    func grammarFailureAndReusedRequestIDMatchOrdinaryDecode() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2ParityScriptedDrafter(
                script: path, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: fixture.target),
            constrainedSpeculation: true)
        for failureAt in [Int?(5), nil] {
            var item = request(id: 995, prompt: prompt, maxTokens: path.count)
            item.stopTokens = [0]
            item.tokenConstraint = CBv2MTPPathConstraint(path, failureAt: failureAt)
            let oracle = makeEngine(target: fixture.target, drafter: nil)
            let expected = try await run(oracle, item)
            await oracle.shutdown()
            let actual = try await run(engine, item)
            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(actual.usage?.completionTokens == expected.usage?.completionTokens)
        }
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()
        #expect(metrics.rounds > 0)
    }

    @Test(.tags(.integration))
    func grammarCommonPrefixDoesNotInternDiscardedSuffix() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompts = [[3, 7, 11, 19, 23], Array(repeating: 9, count: 45)]
        let paths = [
            [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241],
            [51, 52, 91, 92, 131, 132, 171],
        ]
        for rejections in [[0, 1], [1, 0], [2, 1]] {
            var expected: [CBv2SchedCollected] = []
            for row in paths.indices {
                let oracle = makeEngine(target: fixture.target, drafter: nil)
                let grammar = CBv2MTPInterningConstraint(paths[row])
                var item = request(
                    id: UInt64(996 + row), prompt: prompts[row], maxTokens: paths[row].count)
                item.stopTokens = [0]
                item.tokenConstraint = grammar
                expected.append(try await run(oracle, item))
                await oracle.shutdown()
                #expect(grammar.confirmedTransitions == paths[row])
            }
            let engine = makeEngine(
                target: fixture.target,
                drafter: CBv2MTPMixedScriptedDrafter(
                    target: fixture.target, paths: paths, promptLengths: prompts.map(\.count),
                    rejections: rejections),
                verificationMode: .rectangular, constrainedSpeculation: true)
            let grammars = paths.map(CBv2MTPInterningConstraint.init)
            let streams = try paths.indices.map { row in
                var item = request(
                    id: UInt64(996 + row), prompt: prompts[row], maxTokens: paths[row].count)
                item.stopTokens = [0]
                item.tokenConstraint = grammars[row]
                return try engine.submit(item)
            }
            var actual: [CBv2SchedCollected] = []
            for stream in streams { actual.append(await cbv2SchedCollect(stream)) }
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            for row in paths.indices {
                #expect(actual[row].tokens == expected[row].tokens)
                #expect(actual[row].finishReason == expected[row].finishReason)
                #expect(grammars[row].confirmedTransitions == paths[row])
                #expect((actual[row].usage?.timing.mtpRounds ?? 0) > 0)
            }
            #expect(metrics.rounds > 0)
        }
    }

    @Test func batchedGrammarVerificationSwitchIsExactOptIn() {
        typealias Config = CBv2MTPConfig
        #expect(!Config.batchedGrammarVerificationSwitch(environment: [:]))
        for on in ["1", "true", "yes", "on", " TRUE ", "Yes"] {
            #expect(
                Config.batchedGrammarVerificationSwitch(
                    environment: ["DARKBLOOM_CBV2_MTP_GRAMMAR_BATCH": on]))
        }
        for off in ["0", "false", "no", "off", "", "2", "enabled"] {
            #expect(
                !Config.batchedGrammarVerificationSwitch(
                    environment: ["DARKBLOOM_CBV2_MTP_GRAMMAR_BATCH": off]))
        }
        let enabled = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 2, batchedGrammarVerification: true)
        #expect(enabled.batchedGrammarVerification)
        #expect(enabled.requiring(.rectangular).batchedGrammarVerification)
        #expect(enabled.requiring(.serialTarget).batchedGrammarVerification)
    }

    @Test(.tags(.integration))
    func batchedGrammarColumnsUseSourceRowsDraftsAndPreviewEdges() throws {
        let sampler = CBv2DefaultSampler()
        let vocab = 128
        let limit = 3
        let rows = [
            CBv2SamplerRow(
                id: .init(7001), params: .init(temperature: 0), promptTokens: [1],
                tokenConstraint: CBv2MTPPreviewDraftBranchConstraint(), maxTokens: 12),
            CBv2SamplerRow(
                id: .init(7002), params: .init(temperature: 0), promptTokens: [1],
                tokenConstraint: CBv2MTPPreviewDraftBranchConstraint(), maxTokens: 12),
        ]
        var values = [Float](repeating: 0, count: 4 * limit * vocab)
        func bias(_ batch: Int, _ column: Int, _ token: Int, _ value: Float) {
            values[(batch * limit + column) * vocab + token] = value
        }
        bias(0, 0, 11, 8)
        bias(0, 1, 21, 8)
        bias(0, 2, 32, 8)
        bias(2, 0, 10, 8)
        bias(2, 1, 23, 8)
        bias(2, 2, 30, 8)
        bias(3, 0, 10, 10)
        bias(3, 1, 20, 10)
        bias(3, 2, 30, 10)
        bias(1, 0, 11, 10)
        bias(1, 1, 22, 10)
        bias(1, 2, 32, 10)
        let logits = MLXArray(values).reshaped([4, limit, vocab])
        let drafts = [10, 20, 11, 22]
        let result = try #require(
            sampler.mtpBatchedConstrainedColumns(
                logits: logits, rows: rows, sourceRows: [3, 1], drafts: drafts, depth: 2,
                limit: limit, stepIndex: 0))
        #expect(result.tokens.asArray(Int32.self).map(Int.init) == [10, 20, 30, 11, 22, 32])
        #expect(result.maskFailures.allSatisfy { $0.allSatisfy { $0 == nil } })

        #expect(
            sampler.mtpBatchedConstrainedColumns(
                logits: logits, rows: rows, sourceRows: [3, 1], drafts: drafts, depth: 2,
                limit: 1, stepIndex: 0) == nil)
        #expect(
            sampler.mtpBatchedConstrainedColumns(
                logits: logits[0..., 0, 0...], rows: rows, sourceRows: [3, 1], drafts: drafts,
                depth: 2, limit: limit, stepIndex: 0) == nil)
        #expect(
            sampler.mtpBatchedConstrainedColumns(
                logits: logits, rows: rows, sourceRows: [3, 4], drafts: drafts, depth: 2,
                limit: limit, stepIndex: 0) == nil)
        var nonPreview = rows[1]
        nonPreview.tokenConstraint = CBv2MTPPathConstraint([31, 32])
        nonPreview.maxTokens = 2
        #expect(
            sampler.mtpBatchedConstrainedColumns(
                logits: logits, rows: [rows[0], nonPreview], sourceRows: [3, 1],
                drafts: drafts, depth: 2, limit: limit, stepIndex: 0) == nil)
        let budget = try CBv2ReasoningBudget(
            maximumTokens: 4, openTokenID: 1, closeTokenID: 2, startsInsideThought: false)
        let budgeted = rows.map { row -> CBv2SamplerRow in
            var copy = row
            copy.reasoningBudget = budget
            return copy
        }
        #expect(
            sampler.mtpBatchedConstrainedColumns(
                logits: logits, rows: budgeted, sourceRows: [3, 1], drafts: drafts, depth: 2,
                limit: limit, stepIndex: 0) == nil)
    }

    @Test(.tags(.integration))
    func rejectedGrammarSuffixLeavesOnlyConfirmedStateAndNoPendingLogprobs() throws {
        let sampler = CBv2DefaultSampler(fallbackSeed: 17)
        let id = CBv2RequestID(7099)
        var row = CBv2SamplerRow(
            id: id, params: .init(temperature: 0, presencePenalty: 1, topLogprobs: 2),
            promptTokens: [1], tokenConstraint: CBv2MTPPreviewDraftBranchConstraint(), maxTokens: 12
        )
        var scores = [Float](repeating: 0, count: 3 * 64)
        scores[11] = 10
        scores[64 + 20] = 10
        scores[128 + 30] = 10
        let batch = try #require(
            sampler.mtpBatchedConstrainedColumns(
                logits: MLXArray(scores).reshaped([1, 3, 64]), rows: [row], sourceRows: [0],
                drafts: [10, 20], depth: 2, limit: 3, stepIndex: 0))
        #expect(batch.tokens.asArray(Int32.self) == [11, 20, 30])
        #expect(sampler.takeStepLogprobs() == nil)
        #expect(sampler.confirmedConstraintState(for: id, outputTokenCount: 0) == 0)
        sampler.confirmBatchedConstrainedColumns([11], requestIDs: [id], maskFailures: [nil])
        #expect(sampler.confirmedConstraintState(for: id, outputTokenCount: 1) == 2)
        row.outputTokens = [11]
        let next = sampler.sample(
            logits: MLXArray(scores).reshaped([3, 64])[1 ..< 2, 0...], params: [row.params],
            requestIDs: [id], stepIndex: 1, pendingSampledTokens: nil, rowContext: { [row] })
        #expect([22, 23].contains(Int(next.item(Int32.self))))
    }

    @Test(.tags(.integration))
    func batchedGrammarColumnsKeepUnmaskedStatesOpen() throws {
        let sampler = CBv2DefaultSampler()
        let vocab = 64
        var values = [Float](repeating: 0, count: 2 * vocab)
        values[5] = 10
        values[vocab + 42] = 10
        let logits = MLXArray(values).reshaped([1, 2, vocab])
        let row = CBv2SamplerRow(
            id: .init(7003), params: .init(temperature: 0), promptTokens: [1],
            tokenConstraint: CBv2MTPPreviewUnmaskedConstraint(), maxTokens: 2)
        let result = try #require(
            sampler.mtpBatchedConstrainedColumns(
                logits: logits, rows: [row], sourceRows: [0], drafts: [5], depth: 1, limit: 2,
                stepIndex: 0))
        #expect(result.tokens.asArray(Int32.self).map(Int.init) == [5, 42])
        #expect(result.maskFailures.allSatisfy { $0.allSatisfy { $0 == nil } })
    }

    @Test(.tags(.integration))
    func batchedGrammarColumnsFailClosedWhenAdmittedDraftPreviewIsNil() throws {
        let sampler = CBv2DefaultSampler()
        let vocab = 128
        let path = [41, 42, 81, 82]
        let broken = CBv2MTPBrokenPreviewConstraint(path)
        let row = CBv2SamplerRow(
            id: .init(7004), params: .init(temperature: 0), promptTokens: [1],
            tokenConstraint: broken, maxTokens: path.count)
        var values = [Float](repeating: 0, count: 3 * vocab)
        for column in 0 ..< 3 {
            values[column * vocab + path[column]] = 10
        }
        let logits = MLXArray(values).reshaped([1, 3, vocab])
        let result = sampler.mtpBatchedConstrainedColumns(
            logits: logits, rows: [row], sourceRows: [0], drafts: path.prefix(2).map { $0 },
            depth: 2, limit: 3, stepIndex: 0)
        #expect(result == nil)
        #expect(broken.previewCalls == 1)
    }

    @Test(.tags(.integration))
    func grammarMTPBatchedPreviewFailsClosedWhenPreviewIsMissing() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        let declared = CBv2MTPDeclaredPreviewOnlyConstraint(path)
        #expect(declared.allowsSpeculativeGrammarPreview)
        #expect(declared.previewNextState(state: 0, tokenID: path[0]) == nil)
        var oracleItem = request(id: 7010, prompt: prompt, maxTokens: path.count)
        oracleItem.stopTokens = [0]
        oracleItem.tokenConstraint = declared
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        let expected = try await run(oracle, oracleItem)
        await oracle.shutdown()
        #expect(expected.tokens == path)
        for batched in [false, true] {
            let grammar = CBv2MTPBrokenPreviewConstraint(path)
            var item = request(id: 7010, prompt: prompt, maxTokens: path.count)
            item.stopTokens = [0]
            item.tokenConstraint = grammar
            let engine = makeEngine(
                target: fixture.target,
                drafter: CBv2ParityScriptedDrafter(
                    script: path, promptLength: prompt.count, offset: 0,
                    vocabSize: vocabSize, target: fixture.target),
                verificationMode: .rectangular, constrainedSpeculation: true,
                batchedGrammarVerification: batched)
            let actual = try await run(engine, item)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(metrics.rounds > 0)
            #expect(batched ? grammar.previewCalls > 0 : grammar.previewCalls == 0)
        }
    }

    @Test(.tags(.integration))
    func grammarMTPBatchedPreviewMaskFailureLatchesBeforeAcceptedFallback() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        var oracleItem = request(id: 7011, prompt: prompt, maxTokens: path.count)
        oracleItem.stopTokens = [0]
        oracleItem.tokenConstraint = CBv2MTPPreviewFallbackAcceptedConstraint(path, failureAt: 5)
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        let expected = try await run(oracle, oracleItem)
        await oracle.shutdown()
        guard case .error(let expectedReason)? = expected.finishReason else {
            Issue.record("oracle mask failure did not finish as an error")
            return
        }
        #expect(expectedReason == CBv2TokenConstraintFailure.impossibleState)
        // The failed mask's fallback ID must never be published, even if nextState accepts it.
        #expect(expected.tokens == Array(path.prefix(5)))
        for batched in [false, true] {
            let grammar = CBv2MTPPreviewFallbackAcceptedConstraint(path, failureAt: 5)
            var item = request(id: 7011, prompt: prompt, maxTokens: path.count)
            item.stopTokens = [0]
            item.tokenConstraint = grammar
            let engine = makeEngine(
                target: fixture.target,
                drafter: CBv2ParityScriptedDrafter(
                    script: path, promptLength: prompt.count, offset: 0,
                    vocabSize: vocabSize, target: fixture.target),
                verificationMode: .rectangular, constrainedSpeculation: true,
                batchedGrammarVerification: batched)
            let actual = try await run(engine, item)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(actual.tokens == Array(path.prefix(5)))
            #expect(metrics.rounds > 0)
            #expect(batched ? grammar.previewCalls > 0 : grammar.previewCalls == 0)
        }
    }

    @Test(.tags(.integration))
    func grammarMTPBatchedFallsBackForNonBatchedSampler() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        var oracleItem = request(id: 7012, prompt: prompt, maxTokens: path.count)
        oracleItem.stopTokens = [0]
        oracleItem.tokenConstraint = CBv2MTPPreviewPathConstraint(path)
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        let expected = try await run(oracle, oracleItem)
        await oracle.shutdown()
        #expect(expected.tokens == path)
        let grammar = CBv2MTPPreviewPathConstraint(path)
        var item = request(id: 7012, prompt: prompt, maxTokens: path.count)
        item.stopTokens = [0]
        item.tokenConstraint = grammar
        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2ParityScriptedDrafter(
                script: path, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: fixture.target),
            sampler: CBv2NonBatchedGrammarSampler(),
            verificationMode: .rectangular, constrainedSpeculation: true,
            batchedGrammarVerification: true)
        let actual = try await run(engine, item)
        #expect(engine.mtpMetricsSnapshot() == nil)
        #expect(
            engine.mtpInactiveReason
                == "sampler CBv2NonBatchedGrammarSampler is not proven argmax-equivalent")
        await engine.shutdown()
        #expect(actual.tokens == expected.tokens)
        #expect(actual.finishReason == expected.finishReason)
        #expect(grammar.previewTransitions.isEmpty)
    }

    @Test(.tags(.integration))
    func grammarMTPBatchedPreviewMatchesSerialAndOracle() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        for offsets in [[0, 0], [1, 0]] {
            for mode in [CBv2MTPVerificationMode.serialTarget, .rectangular] {
                let oracle = makeEngine(target: fixture.target, drafter: nil)
                let oracleGrammar = CBv2MTPPreviewPathConstraint(path)
                var oracleItem = request(id: 997, prompt: prompt, maxTokens: path.count)
                oracleItem.stopTokens = [0]
                oracleItem.tokenConstraint = oracleGrammar
                let expected = try await run(oracle, oracleItem)
                await oracle.shutdown()
                #expect(expected.tokens == path)

                var results: [CBv2SchedCollected] = []
                var syncCounts: [Int] = []
                let wasCounting = CBv2CoreInstrumentation.countingEnabled
                CBv2CoreInstrumentation.countingEnabled = true
                defer { CBv2CoreInstrumentation.countingEnabled = wasCounting }
                for batched in [false, true] {
                    let grammar = CBv2MTPPreviewPathConstraint(path)
                    var item = request(id: 998, prompt: prompt, maxTokens: path.count)
                    item.stopTokens = [0]
                    item.tokenConstraint = grammar
                    let engine = makeEngine(
                        target: fixture.target,
                        drafter: CBv2ParityScriptedDrafter(
                            script: path, promptLength: prompt.count, offset: 0,
                            vocabSize: vocabSize, target: fixture.target, offsetsByStep: offsets),
                        verificationMode: mode, constrainedSpeculation: true,
                        batchedGrammarVerification: batched)
                    let syncsBefore = CBv2CoreInstrumentation.hostSyncs
                    let actual = try await run(engine, item)
                    let syncs = CBv2CoreInstrumentation.hostSyncs - syncsBefore
                    let metrics = try #require(engine.mtpMetricsSnapshot())
                    await engine.shutdown()
                    #expect(actual.tokens == expected.tokens)
                    #expect(actual.finishReason == expected.finishReason)
                    #expect(actual.usage?.completionTokens == expected.usage?.completionTokens)
                    #expect(metrics.rounds > 0)
                    expectAccounting(metrics)
                    #expect(grammar.confirmedTransitions == path)
                    if batched {
                        #expect(!grammar.previewTransitions.isEmpty)
                    } else {
                        #expect(grammar.previewTransitions.isEmpty)
                    }
                    results.append(actual)
                    syncCounts.append(syncs)
                }
                #expect(results[0].tokens == results[1].tokens)
                if offsets == [0, 0] {
                    #expect(syncCounts[1] < syncCounts[0])
                } else {
                    #expect(syncCounts[1] <= syncCounts[0])
                }
            }
        }
    }

    @Test(.tags(.integration))
    func grammarMTPBatchedMixedBatchMatchesSerialAndOracle() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        // Force a distinct first grammar token, then match the ordinary row's +1 cycle.
        // A shared drafter missing every ordinary token limits verification to one column.
        let path = [41] + Array(25 ... 35)
        var constrained = request(id: 991, prompt: prompt, maxTokens: path.count)
        constrained.stopTokens = [0]
        constrained.tokenConstraint = CBv2MTPPreviewPathConstraint(path)
        let ordinary = request(id: 992, prompt: prompt, maxTokens: path.count)
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        let expectedConstrained = try await run(oracle, constrained)
        let expectedOrdinary = try await run(oracle, ordinary)
        await oracle.shutdown()
        #expect(expectedConstrained.tokens == path)
        for batched in [false, true] {
            var item = constrained
            let grammar = CBv2MTPPreviewPathConstraint(path)
            item.tokenConstraint = grammar
            let engine = makeEngine(
                target: fixture.target,
                drafter: CBv2ParityScriptedDrafter(
                    script: path, promptLength: prompt.count, offset: 0,
                    vocabSize: vocabSize, target: fixture.target),
                verificationMode: .rectangular, constrainedSpeculation: true,
                batchedGrammarVerification: batched)
            let (ordinaryStream, constrainedStream) = try engine.loopForTesting.onEngineQueueSync {
                (try engine.submit(ordinary), try engine.submit(item))
            }
            let actualConstrained = await cbv2SchedCollect(constrainedStream)
            let actualOrdinary = await cbv2SchedCollect(ordinaryStream)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(actualConstrained.tokens == expectedConstrained.tokens)
            #expect(actualConstrained.finishReason == expectedConstrained.finishReason)
            #expect(actualOrdinary.tokens == expectedOrdinary.tokens)
            #expect(actualOrdinary.finishReason == expectedOrdinary.finishReason)
            #expect(metrics.rounds > 0)
            #expect(metrics.acceptedTokens > 0)
            #expect(
                batched ? !grammar.previewTransitions.isEmpty : grammar.previewTransitions.isEmpty)
        }
    }

    @Test(.tags(.integration))
    func grammarMTPBatchedSeededSamplingMatchesSerialOracle() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        var item = request(id: 999, prompt: prompt, maxTokens: 12)
        item.sampling = .init(temperature: 1.3, topP: 0.9, topK: 8, minP: 0.05, seed: 1234)
        item.stopTokens = [0]
        item.tokenConstraint = CBv2MTPPreviewBranchConstraint()
        let expected = try await run(oracle, item)
        await oracle.shutdown()
        #expect(expected.tokens.count == 12)
        #expect(expected.tokens.last == 254)
        for batched in [false, true] {
            var candidate = item
            let grammar = CBv2MTPPreviewBranchConstraint()
            candidate.tokenConstraint = grammar
            let engine = makeEngine(
                target: fixture.target,
                drafter: CBv2ParityScriptedDrafter(
                    script: expected.tokens, promptLength: prompt.count, offset: 0,
                    vocabSize: vocabSize, target: fixture.target),
                verificationMode: .rectangular, constrainedSpeculation: true,
                batchedGrammarVerification: batched)
            let actual = try await run(engine, candidate)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(metrics.rounds > 0)
            if batched {
                #expect(grammar.previewCount > 0)
            } else {
                #expect(grammar.previewCount == 0)
            }
        }
    }

    @Test(.tags(.integration))
    func batchedGrammarFlagKeepsConstrainedRowsTargetOnlyWithoutGrammarOptIn() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162]
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        var oracleItem = request(id: 995, prompt: prompt, maxTokens: path.count)
        oracleItem.stopTokens = [0]
        oracleItem.tokenConstraint = CBv2MTPPreviewPathConstraint(path)
        let expected = try await run(oracle, oracleItem)
        await oracle.shutdown()
        #expect(expected.tokens == path)
        for batched in [false, true] {
            var item = request(id: 995, prompt: prompt, maxTokens: path.count)
            item.stopTokens = [0]
            let grammar = CBv2MTPPreviewPathConstraint(path)
            item.tokenConstraint = grammar
            let engine = makeEngine(
                target: fixture.target, drafter: try realDrafter(fixture),
                constrainedSpeculation: false, batchedGrammarVerification: batched)
            let actual = try await run(engine, item)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(actual.tokens == expected.tokens)
            #expect(metrics.rounds == 0)
            #expect(metrics.proposedTokens == 0)
            #expect(grammar.previewTransitions.isEmpty)
        }
    }

    @Test(.tags(.integration))
    func grammarMTPBatchedPreviewMaskFailureMatchesSerialAndOracle() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        var oracleItem = request(id: 996, prompt: prompt, maxTokens: path.count)
        oracleItem.stopTokens = [0]
        oracleItem.tokenConstraint = CBv2MTPPreviewPathConstraint(path, failureAt: 5)
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        let expected = try await run(oracle, oracleItem)
        await oracle.shutdown()
        for batched in [false, true] {
            let grammar = CBv2MTPPreviewPathConstraint(path, failureAt: 5)
            var item = request(id: 996, prompt: prompt, maxTokens: path.count)
            item.stopTokens = [0]
            item.tokenConstraint = grammar
            let engine = makeEngine(
                target: fixture.target,
                drafter: CBv2ParityScriptedDrafter(
                    script: path, promptLength: prompt.count, offset: 0,
                    vocabSize: vocabSize, target: fixture.target),
                verificationMode: .rectangular, constrainedSpeculation: true,
                batchedGrammarVerification: batched)
            let actual = try await run(engine, item)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(actual.usage?.completionTokens == expected.usage?.completionTokens)
            #expect(metrics.rounds > 0)
            #expect(
                batched ? !grammar.previewTransitions.isEmpty : grammar.previewTransitions.isEmpty)
        }
    }

    @Test(.tags(.integration))
    func grammarMTPBatchedPreviewFallsBackForNonPreviewConstraint() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = [3, 7, 11, 19, 23]
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        let oracle = makeEngine(target: fixture.target, drafter: nil)
        var oracleItem = request(id: 994, prompt: prompt, maxTokens: path.count)
        oracleItem.stopTokens = [0]
        oracleItem.tokenConstraint = CBv2MTPPathConstraint(path)
        let expected = try await run(oracle, oracleItem)
        await oracle.shutdown()
        #expect(expected.tokens == path)
        var item = request(id: 994, prompt: prompt, maxTokens: path.count)
        item.stopTokens = [0]
        item.tokenConstraint = CBv2MTPPathConstraint(path)
        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2ParityScriptedDrafter(
                script: path, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: fixture.target),
            verificationMode: .rectangular, constrainedSpeculation: true,
            batchedGrammarVerification: true)
        let actual = try await run(engine, item)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()
        #expect(actual.tokens == expected.tokens)
        #expect(actual.finishReason == expected.finishReason)
        #expect(metrics.rounds > 0)
    }

    /// Coupled proposals reach the Gemma step drafter only for sampled rows,
    /// and never change the output: exact acceptance emits the target's
    /// keyed draws, so a seeded row gets the same tokens with coupling on or off.
    @Test func coupledProposalsReachSampledRowsWithoutChangingTokens() async throws {
        let fixture = try makeFixture()
        let prompt = makePromptTokens(length: 13, seed: 301, vocabSize: vocabSize)
        var sampled = request(id: 31, prompt: prompt, maxTokens: 24)
        sampled.sampling = .init(temperature: 1, seed: 4242)
        let greedy = request(id: 32, prompt: prompt, maxTokens: 24)
        for item in [sampled, greedy] {
            var tokens: [Bool: [Int]] = [:]
            for coupled in [false, true] {
                let spy = CBv2CoupledStepSpyDrafter(try realDrafter(fixture))
                let engine = makeEngine(
                    target: fixture.target, drafter: spy, coupledProposals: coupled)
                let result = try await run(engine, item)
                let metrics = try #require(engine.mtpMetricsSnapshot())
                await engine.shutdown()
                let label = "temperature \(item.sampling.temperature), coupled \(coupled)"
                #expect(result.tokens.count == 24, "\(label)")
                #expect(metrics.rounds > 0, "\(label)")
                #expect(
                    (spy.coupledSteps > 0) == (coupled && item.sampling.temperature > 0), "\(label)"
                )
                tokens[coupled] = result.tokens
            }
            #expect(tokens[true] == tokens[false], "temperature \(item.sampling.temperature)")
        }
    }

    @Test func b1ParityAcrossRaggedPromptLengths() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        for (index, length) in [5, 13, 24, 41].enumerated() {
            let prompt = makePromptTokens(
                length: length, seed: UInt64(100 + index), vocabSize: vocabSize)
            let off = try await baseline(fixture, prompt: prompt, maxTokens: 24)
            let engine = makeEngine(
                target: fixture.target, drafter: try realDrafter(fixture))
            let on = try await run(engine, request(id: 1, prompt: prompt, maxTokens: 24))
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()

            let expected = cbv2MTPExpectedGreedyCycle(
                after: prompt.last!, count: 24, vocabularySize: vocabSize)
            #expect(off.tokens == expected)
            #expect(on.tokens == off.tokens, "prompt length \(length)")
            #expect(metrics.rounds > 0)
            expectAccounting(metrics)
        }
    }

    /// The request-probe controller (Gemma QAT's adaptive depth) chooses only how many drafts a round proposes:
    /// over several requests on one engine, greedy tokens equal target-only decode, and a sampled request takes
    /// exactly the target-only draws for its seed (target-prefix acceptance keys each column's draw on its output
    /// index, whatever the depth).
    @Test func requestProbeDepthKeepsGreedyAndSampledTokens() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let engine = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture), maxSpeculativeBatch: 1,
            maxConcurrent: 1, verificationMode: .automatic, requestProbeDepth: 2,
            adaptiveMaxDepth: 4)
        for (index, length) in [7, 19, 33].enumerated() {
            let prompt = makePromptTokens(
                length: length, seed: UInt64(300 + index), vocabSize: vocabSize)
            let off = try await baseline(
                fixture, prompt: prompt, maxTokens: 48, id: UInt64(10 + index))
            let on = try await run(
                engine, request(id: UInt64(10 + index), prompt: prompt, maxTokens: 48))
            #expect(on.tokens == off.tokens, "prompt length \(length)")
        }
        let metrics = try #require(engine.mtpMetricsSnapshot())
        #expect(metrics.rounds > 0)
        // The probe at 2, then one measuring window each at 1, 3 and 4 (B=1, envelope 8: ceiling 4).
        #expect(
            Set(metrics.depthSelections.keys).isSuperset(of: [1, 2, 3, 4]),
            "\(metrics.depthSelections)")
        #expect(metrics.probeOutcomes["measuring", default: 0] >= 1)
        let prompt = makePromptTokens(length: 21, seed: 0x5A, vocabSize: vocabSize)
        var sampled = request(id: 77, prompt: prompt, maxTokens: 32)
        sampled.sampling = CBv2SamplingParams(temperature: 0.8, topP: 0.95, topK: 16, seed: 4242)
        let plainEngine = makeEngine(target: fixture.target, drafter: nil)
        let plain = try await run(plainEngine, sampled)
        await plainEngine.shutdown()
        let speculative = try await run(engine, sampled)
        await engine.shutdown()
        #expect(speculative.tokens == plain.tokens)
    }

    /// Constant round costs on the real engine: a request drafts at the same places first after loading and again after
    /// others. Measured costs open a fresh engine with one more window, for the depth nothing has timed yet.
    @Test(arguments: [true, false])
    func constantRoundCostsKeepARequestsPlacesAfterOthers(constant: Bool) async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let drafter = try Gemma4CBv2MTPDrafter(
            drafter: fixture.drafter, target: fixture.target, batchesVerifyColumnsAsDecodeRows: nil,
            loneRoundCosts: constant ? [1.6, 1.9] : nil)
        let engine = makeEngine(
            target: fixture.target, drafter: drafter, maxSpeculativeBatch: 1, maxConcurrent: 1,
            verificationMode: .automatic, requestProbeDepth: 2, adaptiveMaxDepth: 2)
        let prompt = makePromptTokens(length: 23, seed: 0xC0, vocabSize: vocabSize)
        func drafted(_ id: UInt64, _ prompt: [Int]) async throws -> (
            tokens: [Int], rounds: [Int: Int]
        ) {
            let before = engine.mtpMetricsSnapshot()?.depthSelections ?? [:]
            let answer = try await run(engine, request(id: id, prompt: prompt, maxTokens: 200))
            let after = try #require(engine.mtpMetricsSnapshot()).depthSelections
            return (
                answer.tokens,
                after.filter { $0.key > 0 }.mapValues { $0 }.merging(before.filter { $0.key > 0 }) {
                    $0 - $1
                }
                .filter { $0.value != 0 }
            )
        }
        let first = try await drafted(1, prompt)
        for (index, length) in [9, 40].enumerated() {
            _ = try await drafted(
                UInt64(2 + index),
                makePromptTokens(length: length, seed: UInt64(70 + index), vocabSize: vocabSize))
        }
        let again = try await drafted(9, prompt)
        await engine.shutdown()
        #expect(first.tokens == again.tokens)
        #expect(first.rounds[2, default: 0] >= 8)
        #expect((first.rounds == again.rounds) == constant, "\(first.rounds) \(again.rounds)")
    }

    /// The drafter's factors reach the engine's controller; what the target writes stays the same.
    @Test func roundCostFactorsReachTheEngine() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = makePromptTokens(length: 23, seed: 0xC0, vocabSize: vocabSize)
        func counted() -> UInt64 { CBv2WayCounts.bySize(.scaledRoundCosts).values.reduce(0, +) }
        var answers: [[Int]] = []
        for factors in [nil, [.init(1.05), .init(1.04)]] as [[CBv2MTPRoundCostFactor]?] {
            let drafter = try Gemma4CBv2MTPDrafter(
                drafter: fixture.drafter, target: fixture.target,
                batchesVerifyColumnsAsDecodeRows: nil,
                loneRoundCostFactors: factors)
            let engine = makeEngine(
                target: fixture.target, drafter: drafter, maxSpeculativeBatch: 1, maxConcurrent: 1,
                verificationMode: .automatic, requestProbeDepth: 2, adaptiveMaxDepth: 2)
            let before = counted()
            for id in 0 ..< 2 {
                answers.append(
                    try await run(
                        engine, request(id: UInt64(id + 1), prompt: prompt, maxTokens: 120)
                    ).tokens)
            }
            await engine.shutdown()
            if factors != nil { #expect(counted() > before) }
        }
        #expect(Set(answers).count == 1)
    }

    /// Each request's windows take the factor of its own kind, counted by kind, one after the other on one engine.
    @Test func roundCostFactorsFollowTheRequestsKind() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let drafter = try Gemma4CBv2MTPDrafter(
            drafter: fixture.drafter, target: fixture.target, batchesVerifyColumnsAsDecodeRows: nil,
            loneRoundCostFactors: [.init(greedy: 1.03, drawn: 1.09), .init(1.04)])
        let engine = makeEngine(
            target: fixture.target, drafter: drafter, maxSpeculativeBatch: 1, maxConcurrent: 1,
            verificationMode: .automatic, requestProbeDepth: 2, adaptiveMaxDepth: 2)
        let prompt = makePromptTokens(length: 23, seed: 0xC0, vocabSize: vocabSize)
        func counted(_ way: CBv2WayCounts.Way) -> UInt64 {
            CBv2WayCounts.bySize(way).values.reduce(0, +)
        }
        let requests: [(CBv2SamplingParams, draws: Bool)] = [
            (.init(temperature: 0), false),
            (.init(temperature: 0.8, topP: 0.95, topK: 16, seed: 42), true),
            (.init(temperature: 0, topP: 0.95, topK: 16), false),
            (.init(temperature: 1, seed: 7), true),
        ]
        for (index, (sampling, draws)) in requests.enumerated() {
            let before = (counted(.scaledGreedyWindows), counted(.scaledDrawnWindows))
            var asked = request(id: UInt64(index + 1), prompt: prompt, maxTokens: 120)
            asked.sampling = sampling
            _ = try await run(engine, asked)
            let taken = (
                counted(.scaledGreedyWindows) - before.0, counted(.scaledDrawnWindows) - before.1
            )
            #expect((taken.0 > 0) == !draws && (taken.1 > 0) == draws, "request \(index): \(taken)")
        }
        await engine.shutdown()
    }

    @Test func roundCostFactorsTakeOnlyNumbersInRange() {
        func both(_ factors: Double...) -> [CBv2MTPRoundCostFactor] { factors.map { .init($0) } }
        #expect(Gemma4CBv2MTPDrafter.roundCostFactors("1.05,1.04") == both(1.05, 1.04))
        #expect(Gemma4CBv2MTPDrafter.roundCostFactors(" 0.97 , 2 ") == both(0.97, 2))
        #expect(
            Gemma4CBv2MTPDrafter.roundCostFactors("1.029/1.034,1.025")
                == [.init(greedy: 1.029, drawn: 1.034), .init(1.025)])
        #expect(
            Gemma4CBv2MTPDrafter.roundCostFactors("1.04, 1.02 / 1.03")
                == [.init(1.04), .init(greedy: 1.02, drawn: 1.03)])
        for raw in [
            nil, "", "0", "off", "1.05,", "1.05;1.04", "0.4,1", "1,2.1", "1.05,nan",
            "1,1,1,1,1,1,1,1", "/", "1.03/",
            "/1.03,1", "1.03/1.04/1.05", "1.03/2.1,1", "1.03//1.04",
        ] {
            #expect(Gemma4CBv2MTPDrafter.roundCostFactors(raw) == nil, "\(raw ?? "unset")")
        }
    }

    @Test func roundCostsTakeOnlyNumbersInRange() {
        #expect(Gemma4CBv2MTPDrafter.roundCosts("1.60,1.83") == [1.6, 1.83])
        #expect(Gemma4CBv2MTPDrafter.roundCosts(" 1.5 , 2 ") == [1.5, 2])
        for raw in [
            nil, "", "0", "off", "1.6,", "1.6;1.8", "0.9,1.8", "1.6,nan", "1,1,1,1,1,1,1,1",
        ] {
            #expect(Gemma4CBv2MTPDrafter.roundCosts(raw) == nil, "\(raw ?? "unset")")
        }
    }

    /// Request-probe mode under the automatic verification envelope (`B * (1 + depth) <= limit`): 8 on M3-M5 with 2-4
    /// concurrent requests, 4 on M1/M2 with 1-2. The assistant's random drafts are rejected, so ordinary decode must win
    /// after the probe and the measuring windows, and the controller never asks for a depth the envelope refuses.
    @Test(arguments: [(1, 4), (2, 4), (2, 8), (3, 8), (4, 8)])
    func requestProbeReturnsToOrdinaryDecodeUnderTheEnvelope(rows: Int, envelope: Int) async throws
    {
        // Wide logit margins: greedy equality checks the controller, not near-ties of random weights.
        let fixture = try makeFixture(deterministicTarget: true)
        let prompts = (0 ..< rows).map { row in
            makePromptTokens(
                length: 11 + row * 5, seed: UInt64(500 + rows * 10 + row), vocabSize: vocabSize)
        }
        let maxTokens = 160
        var expected: [CBv2SchedCollected] = []
        for (row, prompt) in prompts.enumerated() {
            expected.append(
                try await baseline(
                    fixture, prompt: prompt, maxTokens: maxTokens, id: UInt64(row + 1)))
        }
        let engine = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture), maxSpeculativeBatch: 4,
            verificationMode: .automatic, maxAutomaticRectangularTokens: envelope,
            requestProbeDepth: 2, adaptiveMaxDepth: 4)
        let streams = try prompts.enumerated().map { row, prompt in
            try engine.submit(request(id: UInt64(row + 1), prompt: prompt, maxTokens: maxTokens))
        }
        var results: [CBv2SchedCollected] = []
        for stream in streams { results.append(await cbv2SchedCollect(stream)) }
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()
        for row in prompts.indices {
            #expect(
                results[row].tokens == expected[row].tokens,
                "B=\(rows) envelope \(envelope) row \(row)")
        }
        let ceiling = envelope / rows - 1
        #expect(metrics.rounds > 0)
        #expect(metrics.depthSelections.keys.allSatisfy { $0 <= ceiling })
        #expect(
            metrics.controllerFallbacks["automatic_rectangular_limit", default: 0] == 0,
            "the controller asked past the envelope: \(metrics.controllerFallbacks)")
        #expect(
            metrics.depthSelections[0, default: 0] >= maxTokens / 2,
            "ordinary decode steps: \(metrics.depthSelections)")
    }

    /// With a depth table two to four rows draft at their own depth from the start, and a request that writes alone
    /// afterwards opens with its probe and stays within the first entry. Greedy tokens equal target-only decode.
    @Test(arguments: [2, 3, 4])
    func companyDraftsByTableAndALoneRequestStillProbes(_ rows: Int) async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let table = [2, 2, 1, 1, 0]
        let prompts = (0 ... rows).map { row in
            makePromptTokens(
                length: 9 + row * 6, seed: UInt64(700 + rows * 10 + row), vocabSize: vocabSize)
        }
        var expected: [[Int]] = []
        for (row, prompt) in prompts.enumerated() {
            expected.append(
                try await baseline(fixture, prompt: prompt, maxTokens: 96, id: UInt64(row + 1))
                    .tokens)
        }
        let engine = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture), maxSpeculativeBatch: 4,
            verificationMode: .automatic, requestProbeDepth: 2, adaptiveMaxDepth: 4,
            probedDepths: table)
        let streams = try (0 ..< rows).map { row in
            try engine.submit(request(id: UInt64(row + 1), prompt: prompts[row], maxTokens: 96))
        }
        for (row, stream) in streams.enumerated() {
            #expect(await cbv2SchedCollect(stream).tokens == expected[row], "B=\(rows) row \(row)")
        }
        let company = try #require(engine.mtpMetricsSnapshot())
        #expect(company.controllerFallbacks["probed_by_rows", default: 0] > 10)
        #expect(
            company.depthSelections[table[rows - 1], default: 0] > 10, "\(company.depthSelections)")
        let probes = company.controllerFallbacks["probe", default: 0]
        let alone = try await run(
            engine, request(id: UInt64(rows + 1), prompt: prompts[rows], maxTokens: 96))
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()
        #expect(alone.tokens == expected[rows])
        #expect(metrics.controllerFallbacks["probe", default: 0] > probes)
        #expect(metrics.depthSelections.keys.allSatisfy { $0 <= 2 }, "\(metrics.depthSelections)")
    }

    @Test func b2AndB4RaggedBatchesMatchSoloTargetDecode() async throws {
        let fixture = try makeFixture()
        for batchSize in [2, 4] {
            let prompts = (0 ..< batchSize).map { row in
                makePromptTokens(
                    length: 9 + row * 7, seed: UInt64(200 + batchSize * 10 + row),
                    vocabSize: vocabSize)
            }
            var expected: [CBv2SchedCollected] = []
            for (row, prompt) in prompts.enumerated() {
                expected.append(
                    try await baseline(
                        fixture, prompt: prompt, maxTokens: 20, id: UInt64(row + 1)))
            }

            let engine = makeEngine(
                target: fixture.target, drafter: try realDrafter(fixture),
                maxSpeculativeBatch: 4)
            let streams = try prompts.enumerated().map { row, prompt in
                try engine.submit(
                    request(id: UInt64(row + 1), prompt: prompt, maxTokens: 20))
            }
            var results: [CBv2SchedCollected] = []
            for stream in streams { results.append(await cbv2SchedCollect(stream)) }
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            for row in prompts.indices {
                #expect(results[row].tokens == expected[row].tokens, "B=\(batchSize), row=\(row)")
            }
            #expect(metrics.rounds > 0)
            expectAccounting(metrics)
        }
    }

    @Test func perfectDrafterHasExactAcceptanceAccounting() async throws {
        let fixture = try makeFixture()
        let prompt = makePromptTokens(length: 14, seed: 401, vocabSize: vocabSize)
        let probe = try await baseline(fixture, prompt: prompt, maxTokens: 20)
        let maxTokens = 14
        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2ParityScriptedDrafter(
                script: probe.tokens, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: fixture.target))
        let on = try await run(engine, request(id: 1, prompt: prompt, maxTokens: maxTokens))
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(on.tokens == Array(probe.tokens.prefix(maxTokens)))
        let expectedRounds = (maxTokens - 2) / (k + 1)
        #expect(metrics.rounds == expectedRounds)
        #expect(metrics.acceptedTokens == metrics.draftedTokens)
        #expect(metrics.emittedTokens == metrics.acceptedTokens + metrics.rounds)
        #expect(metrics.perPositionAccepted == Array(repeating: expectedRounds, count: k))
        expectAccounting(metrics)
    }

    /// `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS`: the stateless draft loop submits
    /// each of its draft steps as soon as built (one submission per drafted
    /// token), off leaves only step zero (one per round), and the emitted
    /// target tokens are identical.
    @Test func statelessEarlyDraftSubmissionOverlapsEveryDraftStepWithExactTokens() async throws {
        let fixture = try makeFixture()
        let prompt = makePromptTokens(length: 14, seed: 431, vocabSize: vocabSize)
        let probe = try await baseline(fixture, prompt: prompt, maxTokens: 20)
        let maxTokens = 14
        func engine(earlySteps: Bool) -> EngineV2 {
            let scripted = CBv2ParityScriptedDrafter(
                script: probe.tokens, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: fixture.target,
                earlyDraftSubmission: true)
            let engine = makeEngine(
                target: fixture.target, drafter: scripted, fixedDepth: k)
            engine.loopForTesting.mtp?.earlyDraftStepsEnabled = earlySteps
            return engine
        }
        let offEngine = engine(earlySteps: false)
        let off = try await run(offEngine, request(id: 1, prompt: prompt, maxTokens: maxTokens))
        let offMetrics = try #require(offEngine.mtpMetricsSnapshot())
        await offEngine.shutdown()
        let onEngine = engine(earlySteps: true)
        let on = try await run(onEngine, request(id: 2, prompt: prompt, maxTokens: maxTokens))
        let onMetrics = try #require(onEngine.mtpMetricsSnapshot())
        await onEngine.shutdown()

        #expect(off.tokens == Array(probe.tokens.prefix(maxTokens)))
        #expect(on.tokens == off.tokens)
        #expect(onMetrics.rounds > 0)
        #expect(onMetrics.rounds == offMetrics.rounds)
        #expect(offMetrics.draftedTokens == onMetrics.draftedTokens)
        #expect(offMetrics.earlyDraftSubmissions == offMetrics.rounds)
        #expect(onMetrics.earlyDraftSubmissions == onMetrics.draftedTokens)
        #expect(onMetrics.draftedTokens > onMetrics.rounds)
    }

    @Test func adversarialDrafterEmitsTargetCorrection() async throws {
        let fixture = try makeFixture()
        let prompt = makePromptTokens(length: 21, seed: 402, vocabSize: vocabSize)
        let probe = try await baseline(fixture, prompt: prompt, maxTokens: 20)
        let maxTokens = 12
        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2ParityScriptedDrafter(
                script: probe.tokens, promptLength: prompt.count, offset: 1,
                vocabSize: vocabSize, target: fixture.target))
        let on = try await run(engine, request(id: 1, prompt: prompt, maxTokens: maxTokens))
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(
            on.tokens == Array(probe.tokens.prefix(maxTokens)),
            "a wrong draft must be replaced by the target correction")
        #expect(metrics.acceptedTokens == 0)
        #expect(metrics.perPositionAccepted == Array(repeating: 0, count: k))
        #expect(metrics.emittedTokens == metrics.rounds)
        expectAccounting(metrics)
    }

    @Test func repeatedPartialRejectionCommitsOnlyCanonicalTargetKV() async throws {
        let fixture = try makeFixture()
        let prompt = makePromptTokens(length: 21, seed: 403, vocabSize: vocabSize)
        let probe = try await baseline(fixture, prompt: prompt, maxTokens: 32)
        let maxTokens = 24
        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2ParityScriptedDrafter(
                script: probe.tokens, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: fixture.target,
                offsetsByStep: [0, 1]))
        let on = try await run(engine, request(id: 1, prompt: prompt, maxTokens: maxTokens))
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(on.tokens == Array(probe.tokens.prefix(maxTokens)))
        #expect(metrics.rounds > 2)
        #expect(metrics.acceptedTokens > 0)
        #expect(metrics.acceptedTokens < metrics.draftedTokens)
        #expect(metrics.perPositionAccepted.first == metrics.acceptedTokens)
        #expect(metrics.perPositionAccepted.dropFirst().allSatisfy { $0 == 0 })
        expectAccounting(metrics)
    }

    @Test func fullAcceptanceTailKeepsWholeB4TargetBatchPlain() async throws {
        let fixture = try makeFixture()
        let prompt = makePromptTokens(length: 18, seed: 490, vocabSize: vocabSize)
        let targetOnly = makeEngine(target: fixture.target, drafter: nil)
        async let offA = run(targetOnly, request(id: 11, prompt: prompt, maxTokens: 16))
        async let offB = run(targetOnly, request(id: 12, prompt: prompt, maxTokens: 16))
        async let offC = run(targetOnly, request(id: 13, prompt: prompt, maxTokens: 16))
        async let offD = run(targetOnly, request(id: 14, prompt: prompt, maxTokens: 16))
        let targetValues = try await (offA, offB, offC, offD)
        await targetOnly.shutdown()
        let script = targetValues.0.tokens
        let engine = makeEngine(
            target: fixture.target,
            drafter: CBv2ParityScriptedDrafter(
                script: script, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: fixture.target),
            fixedDepth: 4)

        async let a = run(engine, request(id: 1, prompt: prompt, maxTokens: 8))
        async let b = run(engine, request(id: 2, prompt: prompt, maxTokens: 8))
        async let c = run(engine, request(id: 3, prompt: prompt, maxTokens: 8))
        async let d = run(engine, request(id: 4, prompt: prompt, maxTokens: 8))
        let values = try await (a, b, c, d)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(values.0.tokens == Array(targetValues.0.tokens.prefix(8)))
        #expect(values.1.tokens == Array(targetValues.1.tokens.prefix(8)))
        #expect(values.2.tokens == Array(targetValues.2.tokens.prefix(8)))
        #expect(values.3.tokens == Array(targetValues.3.tokens.prefix(8)))
        #expect(metrics.controllerFallbacks["tail_depth", default: 0] > 0)
    }

    @Test func customSamplerKeepsTokenAuthorityByDisablingMTP() async throws {
        let fixture = try makeFixture()
        let prompt = makePromptTokens(length: 14, seed: 491, vocabSize: vocabSize)
        let item = request(id: 1, prompt: prompt, maxTokens: 8)

        let targetOnly = makeEngine(
            target: fixture.target, drafter: nil,
            sampler: CBv2ParityConstantSampler())
        let expected = try await run(targetOnly, item)
        await targetOnly.shutdown()

        let requestedMTP = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture),
            sampler: CBv2ParityConstantSampler())
        #expect(requestedMTP.mtpMetricsSnapshot() == nil)
        let actual = try await run(requestedMTP, item)
        await requestedMTP.shutdown()

        #expect(expected.tokens == Array(repeating: 0, count: item.maxTokens))
        #expect(actual.tokens == expected.tokens)
    }

    @Test func automaticVerificationIsSafeDefault() async throws {
        // The default envelope is ZERO: enabling automatic MTP without a
        // certified cap yields canonical target-only decode, never
        // uncertified rectangular work.
        let defaultConfig = CBv2MTPConfig()
        #expect(defaultConfig.verificationMode == .automatic)
        #expect(defaultConfig.maxAutomaticRectangularTokens == 0)
        let fixture = try makeFixture()
        let prompt = makePromptTokens(length: 19, seed: 0xA55, vocabSize: vocabSize)
        let item = request(id: 1, prompt: prompt, maxTokens: 12)
        let targetOnly = makeEngine(target: fixture.target, drafter: nil)
        let expected = try await run(targetOnly, item)
        await targetOnly.shutdown()

        let inert = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture),
            verificationMode: defaultConfig.verificationMode,
            maxAutomaticRectangularTokens: defaultConfig.maxAutomaticRectangularTokens)
        #expect(inert.mtpInactiveReason == nil)
        #expect(inert.loopForTesting.mtp?.config.verificationMode == .automatic)
        let actual = try await run(inert, item)
        let metrics = try #require(inert.mtpMetricsSnapshot())
        await inert.shutdown()

        #expect(actual.tokens == expected.tokens)
        #expect(actual.finishReason == expected.finishReason)
        #expect(metrics.rounds == 0)
        #expect(metrics.seedSteps == 0)
        #expect(metrics.proposedTokens == 0)
        #expect(metrics.rectangularVerificationRounds == 0)
        #expect(metrics.serialVerificationRounds == 0)
        #expect(metrics.controllerFallbacks["automatic_rectangular_limit", default: 0] > 0)
        // Activation with a positive certified envelope is proven by
        // automaticB4L2UsesExactRectangularVerification on the deterministic
        // wide-margin fixture.
    }

    @Test func cappedAutomaticRoundsStillContributeCostSamples() async throws {
        // Regression for the measurement-keying bug: when the automatic cap
        // lowers a fixed depth (here 7 -> 3 at B=2 under cap 8), the round
        // must still commit a controller cost sample at the EXECUTED depth.
        // Carrying the uncapped controller decision made recordFinalizedStep
        // drop every capped sample as depth-mismatched.
        let fixture = try makeFixture(deterministicTarget: true)
        let prompts = (0 ..< 2).map {
            makePromptTokens(length: 16, seed: UInt64(0xC20 + $0), vocabSize: vocabSize)
        }
        let engine = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture),
            maxSpeculativeBatch: 2, maxConcurrent: 2, fixedDepth: 7,
            verificationMode: .automatic, maxAutomaticRectangularTokens: 8)
        let streams = try prompts.enumerated().map { index, prompt in
            try engine.submit(request(id: UInt64(index + 1), prompt: prompt, maxTokens: 16))
        }
        for stream in streams { _ = await cbv2SchedCollect(stream) }
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(metrics.rounds > 0)
        #expect(metrics.controllerFallbacks["automatic_rectangular_limit", default: 0] > 0)
        #expect(metrics.depthSelections[3, default: 0] > 0)
        #expect(
            metrics.costInputs.contains {
                $0.decodeRowBucket == 2 && $0.depth == 3 && $0.samples > 0
            },
            "capped rounds must contribute cost samples at the executed depth")
        #expect(metrics.totalRoundWallTimeNanos > 0)
    }

    @Test func rectangularVerificationRemainsAnExplicitOptimization() async throws {
        // Rectangular target tests use a deterministic wide-margin cycle.
        // Random near-tie logits are intentionally not a cross-kernel parity
        // oracle on Apple GPUs.
        let fixture = try makeFixture(deterministicTarget: true)
        let prompt = makePromptTokens(length: 19, seed: 0xA56, vocabSize: vocabSize)
        let item = request(id: 1, prompt: prompt, maxTokens: 12)
        let targetOnly = makeEngine(target: fixture.target, drafter: nil)
        let expected = try await run(targetOnly, item)
        await targetOnly.shutdown()

        let optimized = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture),
            verificationMode: .rectangular)
        #expect(optimized.loopForTesting.mtp?.config.verificationMode == .rectangular)
        let actual = try await run(optimized, item)
        let metrics = try #require(optimized.mtpMetricsSnapshot())
        await optimized.shutdown()

        #expect(actual.tokens == expected.tokens)
        #expect(metrics.rounds > 0)
    }

    @Test func automaticB4L2UsesExactRectangularVerification() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompts = (0 ..< 4).map {
            makePromptTokens(length: 16, seed: UInt64(0xB40 + $0), vocabSize: vocabSize)
        }

        func collect(_ engine: EngineV2) async throws -> [CBv2SchedCollected] {
            let streams = try prompts.enumerated().map { index, prompt in
                try engine.submit(request(id: UInt64(index + 1), prompt: prompt, maxTokens: 16))
            }
            var results: [CBv2SchedCollected] = []
            for stream in streams { results.append(await cbv2SchedCollect(stream)) }
            return results
        }

        let targetOnly = makeEngine(
            target: fixture.target, drafter: nil,
            maxSpeculativeBatch: 4, maxConcurrent: 4, fixedDepth: 1)
        let expected = try await collect(targetOnly)
        await targetOnly.shutdown()

        let automatic = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture),
            maxSpeculativeBatch: 4, maxConcurrent: 4, fixedDepth: 1,
            verificationMode: .automatic)
        let actual = try await collect(automatic)
        let metrics = try #require(automatic.mtpMetricsSnapshot())
        await automatic.shutdown()

        #expect(actual.map(\.tokens) == expected.map(\.tokens))
        #expect(metrics.rounds > 0)
        #expect(metrics.rectangularVerificationRounds > 0)
        #expect(metrics.serialVerificationRounds == 0)
    }

    @Test func automaticB8ClampsToCanonicalChainedTargetOnly() async throws {
        let fixture = try makeFixture(deterministicTarget: true)
        let prompts = (0 ..< 8).map {
            makePromptTokens(length: 16, seed: UInt64(0xB80 + $0), vocabSize: vocabSize)
        }

        func collect(_ engine: EngineV2) async throws -> [CBv2SchedCollected] {
            let streams = try prompts.enumerated().map { index, prompt in
                try engine.submit(request(id: UInt64(index + 1), prompt: prompt, maxTokens: 16))
            }
            var results: [CBv2SchedCollected] = []
            for stream in streams { results.append(await cbv2SchedCollect(stream)) }
            return results
        }

        let targetOnly = makeEngine(
            target: fixture.target, drafter: nil,
            maxSpeculativeBatch: 8, maxConcurrent: 8, fixedDepth: 1)
        let expected = try await collect(targetOnly)
        await targetOnly.shutdown()

        let automatic = makeEngine(
            target: fixture.target, drafter: try realDrafter(fixture),
            maxSpeculativeBatch: 8, maxConcurrent: 8, fixedDepth: 1,
            verificationMode: .automatic, maxAutomaticRectangularTokens: 0)
        let actual = try await collect(automatic)
        let metrics = try #require(automatic.mtpMetricsSnapshot())
        await automatic.shutdown()

        #expect(actual.map(\.tokens) == expected.map(\.tokens))
        #expect(metrics.rounds == 0)
        #expect(metrics.seedSteps == 0)
        #expect(metrics.proposedTokens == 0)
        #expect(metrics.maxAutomaticRectangularTokens == 0)
        #expect(metrics.rectangularVerificationRounds == 0)
        #expect(metrics.serialVerificationRounds == 0)
        #expect(metrics.controllerFallbacks["automatic_rectangular_limit", default: 0] > 0)
        #expect(automatic.chainedStepCount > 0)
    }
}
