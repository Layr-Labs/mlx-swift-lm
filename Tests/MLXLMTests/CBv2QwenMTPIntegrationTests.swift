import Foundation
import MLX
import Testing

@_spi(Diagnostics) @testable import MLXLMCommon

private final class QwenMTPFixtureState: CBv2MTPRequestState {
    var committedInputCount = 0
    var stagedInputCount = 0
    var materializedBytes = 0
    var stagedSeeds: [MLXArray] = []
    var stagedShortlists: [MLXArray?] = []
    /// Every observed target input and hidden row, in observation order
    /// (kept past release). Fixture hidden is the post-step recurrent count.
    var observedTokens: [MLXArray] = []
    var observedHidden: [MLXArray] = []
}

private final class QwenMTPFixtureDrafter: CBv2MTPPrefixCheckpointDrafter {
    private enum ConfigurationFailure: Error { case forced }
    private final class Prepared: CBv2MTPPreparedCapture {}
    private final class PrefixCheckpoint: CBv2MTPPrefixCheckpoint {
        let targetInputCount: Int
        let materializedBytes = 0
        let evaluationTargets: [MLXArray] = []
        init(_ count: Int) { targetInputCount = count }
    }
    var restoreHook: (() -> Void)?
    var failsConfiguration = false
    var coldBaselineWarmup = false
    /// `copiedDraftCount` result, capped by the caller's limit.
    var copiedDrafts = 0
    func copiedDraftCount(requestState: any CBv2MTPRequestState, limit: Int) -> Int {
        min(copiedDrafts, limit)
    }

    func capturePrefixCheckpoint(
        requestState: any CBv2MTPRequestState, targetInputCount: Int
    ) -> (any CBv2MTPPrefixCheckpoint)? {
        PrefixCheckpoint(targetInputCount)
    }

    func restorePrefixCheckpoint(
        _ checkpoint: any CBv2MTPPrefixCheckpoint
    ) -> (any CBv2MTPRequestState)? {
        let hook = restoreHook
        restoreHook = nil
        hook?()
        let state = makeRequestState() as! QwenMTPFixtureState
        state.committedInputCount = checkpoint.targetInputCount - 1
        return state
    }

    let targetIdentity: ObjectIdentifier
    let correctionOffset: Int
    let verification: CBv2MTPVerificationMode
    let targetPrefix: Bool
    let maxDraft: Int?
    let advanceHiddenPerDraft: Bool
    let ordinaryDecodeHistory: Bool
    let committedObservationFence: Bool
    let speculativeBatch: Int?
    private(set) var states: [QwenMTPFixtureState] = []
    private(set) var created = 0
    private(set) var released = 0
    private(set) var finalized: [Int] = []
    private(set) var committedBeforeDraft: [Int] = []
    private(set) var discarded = 0
    private(set) var observedWidths: [Int] = []
    private(set) var finalizedDraftWidths: [Int] = []

    init(
        target: AnyObject, correctionOffset: Int,
        verification: CBv2MTPVerificationMode = .serialTarget,
        targetPrefix: Bool = false, maxDraft: Int? = 1,
        advanceHiddenPerDraft: Bool = false,
        ordinaryDecodeHistory: Bool = false,
        committedObservationFence: Bool = false,
        speculativeBatch: Int? = 1
    ) {
        self.targetIdentity = ObjectIdentifier(target)
        self.correctionOffset = correctionOffset
        self.verification = verification
        self.targetPrefix = targetPrefix
        self.maxDraft = maxDraft
        self.advanceHiddenPerDraft = advanceHiddenPerDraft
        self.ordinaryDecodeHistory = ordinaryDecodeHistory
        self.committedObservationFence = committedObservationFence
        self.speculativeBatch = speculativeBatch
    }

    var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
    var requiredVerificationMode: CBv2MTPVerificationMode? { verification }
    var maximumDraftTokens: Int? { maxDraft }
    var maximumSpeculativeBatch: Int? { speculativeBatch }
    var supportsTargetPrefixAcceptance: Bool { targetPrefix }
    var supportsOrdinaryDecodeHistory: Bool { ordinaryDecodeHistory }
    var supportsDepthZeroChaining: Bool { ordinaryDecodeHistory }
    var requiresCommittedObservationFence: Bool { committedObservationFence }
    var requestStateBytesPerToken: Int { 8 }
    var requestStateTokenGranularity: Int { 256 }
    var requestStateTokenAllocationPadding: Int { 1 }
    var refreshesColdCostEstimates: Bool { coldBaselineWarmup }
    /// Every token `observeCommittedHostTokens` reported, by position, and
    /// whether any position was reported with two different tokens.
    private(set) var hostTokens: [Int: Int] = [:]
    private(set) var hostTokenConflict = false
    func observeCommittedHostTokens(
        _ tokens: ArraySlice<Int>, startingAt start: Int,
        requestState: any CBv2MTPRequestState
    ) {
        for (offset, token) in tokens.enumerated() {
            if let previous = hostTokens[start + offset], previous != token {
                hostTokenConflict = true
            }
            hostTokens[start + offset] = token
        }
    }

    func makeRequestState() -> any CBv2MTPRequestState {
        created += 1
        let state = QwenMTPFixtureState()
        states.append(state)
        return state
    }

    /// Each request state's observed target inputs and hidden values, in
    /// state creation order.
    var observedHistories: [(tokens: [Int], hidden: [Int])] {
        states.map { state in
            (
                state.observedTokens.flatMap { $0.asArray(Int32.self).map(Int.init) },
                state.observedHidden.flatMap { $0.asArray(Float.self).map { Int($0) } }
            )
        }
    }
    func configureRequestState(
        _ requestState: any CBv2MTPRequestState, maximumSequenceLength: Int
    ) throws {
        if failsConfiguration { throw ConfigurationFailure.forced }
    }
    func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState
    ) {
        observedWidths.append(observation.tokens.dim(1))
        let state = requestState as! QwenMTPFixtureState
        state.observedTokens.append(observation.tokens)
        state.observedHidden.append(observation.hidden)
    }

    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Prepared() }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        preconditionFailure("request-stateful fixture used frozen capture")
    }

    /// Shortlists observed per round (nil ⇒ full-head draft) and the round
    /// seed tokens, for plumbing assertions.
    private(set) var shortlists: [[Int32]?] = []
    private(set) var seeds: [Int32] = []
    var shortlistSize: Int?
    var draftShortlistSize: Int? { shortlistSize }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let state = requestState as! QwenMTPFixtureState
        committedBeforeDraft.append(state.committedInputCount)
        state.stagedSeeds.append(tokens.asType(.int32).reshaped([1]))
        state.stagedShortlists.append(shortlist)
        state.stagedInputCount += 2
        let next =
            (tokens.asType(.int32).reshaped([1])
                + hidden.asType(.int32).reshaped([1])
                + Int32(1 + correctionOffset)) % Int32(32)
        let nextHidden = advanceHiddenPerDraft ? hidden + 1 : hidden
        return (next.reshaped([1]), nextHidden)
    }

    func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] { [] }

    func finalizeRound(
        requestState: any CBv2MTPRequestState,
        confirmedInputTokens: Int,
        committedDraftTokens: MLXArray,
        committedTargetHidden: MLXArray
    ) {
        let state = requestState as! QwenMTPFixtureState
        finalized.append(confirmedInputTokens)
        for (seed, shortlist) in zip(state.stagedSeeds, state.stagedShortlists) {
            seeds.append(seed.asArray(Int32.self)[0])
            shortlists.append(shortlist.map { $0.asArray(Int32.self) })
        }
        finalizedDraftWidths.append(committedDraftTokens.dim(1))
        state.stagedSeeds.removeAll(keepingCapacity: false)
        state.stagedShortlists.removeAll(keepingCapacity: false)
        state.committedInputCount += confirmedInputTokens
        state.stagedInputCount = 0
    }

    func discardRound(requestState: any CBv2MTPRequestState) {
        discarded += 1
        (requestState as! QwenMTPFixtureState).stagedInputCount = 0
        let state = requestState as! QwenMTPFixtureState
        state.stagedSeeds.removeAll(keepingCapacity: false)
        state.stagedShortlists.removeAll(keepingCapacity: false)
    }

    func releaseRequestState(_ requestState: any CBv2MTPRequestState) {
        released += 1
        let state = requestState as! QwenMTPFixtureState
        state.committedInputCount = 0
        state.stagedInputCount = 0
        state.stagedSeeds.removeAll(keepingCapacity: false)
        state.stagedShortlists.removeAll(keepingCapacity: false)
    }
}

private class QwenMTPFixtureModel: CBv2RecurrentMTPSteppableModel,
    CBv2PositionedRecurrentSteppableModel, CBv2PositionedMultimodalSteppableModel,
    CBv2PositionAxisProviding, CBv2MTPPolicyTopTwoProviding,
    CBv2MTPPolicyTopTwoCapabilityProviding
{
    let cbv2Capabilities: CBv2ModelCapabilities
    let recurrentStateSpec: CBv2RecurrentStateSpec? = .init(layers: [
        .init(
            modelLayerIndex: 0,
            convShape: [1, 1, 1], convDType: .float32,
            ssmShape: [1, 1, 1, 1], ssmDType: .float32)
    ])

    func cbv2MTPTopTwo(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray) {
        topTwoCalls += 1
        let vocabulary = logits.dim(-1)
        let first = argMax(logits, axis: -1).asType(.int32)
        let vocabularyIDs = MLXArray(Int32(0) ..< Int32(vocabulary))
            .reshaped([1, 1, vocabulary])
        let masked = MLX.where(
            vocabularyIDs .== first[0..., 0..., .newAxis],
            MLXArray(-Float.infinity),
            logits)
        let second = argMax(masked, axis: -1).asType(.int32)
        let ids = stacked([first, second], axis: -1)
        return (ids, takeAlong(logits, ids, axis: -1))
    }
    let mtpCaptureLayers: CBv2MTPCaptureLayers? = .init(full: 0, sliding: 0)
    /// True: `forwardWithHiddenCaptured` stages per-position captured
    /// stacks (the capture-verify rectangular path).
    let captureWindows: Bool
    /// True: logits are a deterministic moderate-entropy function of
    /// (token, state) instead of a ±10 one-hot — exercises real sampling.
    let spreadLogits: Bool
    let compactReplay: Bool
    let cbv2MTPPolicyTopTwoAvailable: Bool
    var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(self) }
    var supportsRequestStatefulMTP: Bool { true }
    var supportsCapturedVerifyWindow: Bool { captureWindows }
    var cbv2PositionAxisCount: Int? { 3 }
    private(set) var hiddenPositionIDs: [[Int32]] = []
    private(set) var batchPositionScopes: [(hidden: Bool, positions: [Int32], explicit: [Bool?])] =
        []
    private(set) var capturedVerifyWidths: [Int] = []
    private(set) var topTwoCalls = 0

    init(
        captureWindows: Bool = false, spreadLogits: Bool = false,
        compactReplay: Bool = false, policyTopTwoAvailable: Bool = true,
        checkpoints: Bool = false
    ) {
        self.captureWindows = captureWindows
        self.spreadLogits = spreadLogits
        self.compactReplay = compactReplay
        self.cbv2MTPPolicyTopTwoAvailable = policyTopTwoAvailable
        self.cbv2Capabilities = CBv2ModelCapabilities(
            supportsPrefixReuse: false, supportsRecurrentCheckpointReuse: checkpoints,
            supportsPagedKV: false, supportsCompiledDecode: false, supportsPackedPrefill: false,
            supportsMTP: true,
            supportsCompactRecurrentMTPReplay: compactReplay)
    }

    func embedPromptTokens(_ tokens: MLXArray) -> MLXArray {
        tokens.asType(.float32)[0..., 0..., .newAxis]
    }

    func forward(
        tokens: MLXArray, inputEmbeddings: MLXArray,
        caches: [CBv2AttendingLayerCache]
    ) -> MLXArray {
        preconditionFailure("fixture requires recurrent multimodal forward")
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        preconditionFailure("fixture requires recurrent forward")
    }

    func forwardWithHidden(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache]
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        preconditionFailure("fixture requires recurrent hidden forward")
    }

    func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        fixtureForward(
            tokens: tokens, caches: caches, recurrentState: recurrentState,
            positionIds: nil, recordsHiddenPositions: false
        ).logits
    }

    func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        fixtureForward(
            tokens: tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds, recordsHiddenPositions: false
        ).logits
    }

    func forward(
        tokens: MLXArray, inputEmbeddings: MLXArray,
        caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        forward(
            tokens: tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds)
    }

    func forwardWithHidden(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        fixtureForward(
            tokens: tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds, recordsHiddenPositions: true)
    }

    private func fixtureForward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        recordsHiddenPositions: Bool
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        recordPositionScope(
            tokens: tokens, positionIds: positionIds, hidden: recordsHiddenPositions)
        if recordsHiddenPositions, let positionIds {
            hiddenPositionIDs.append(positionIds[0].asArray(Int32.self))
        }
        let batch = tokens.dim(0)
        let length = tokens.dim(1)
        let qkv = tokens.asType(.float32).reshaped([batch, 1, length, 1])
        for cache in caches {
            _ = cache.updateAndAttend(
                queries: qkv, keys: qkv, values: qkv, scale: 1, sinks: nil)
        }
        var stateRows: [MLXArray] = []
        for evaluation in recurrentState {
            let previous =
                evaluation.inputState(modelLayerIndex: 0)?.conv
                ?? MLXArray.zeros([1, 1, 1])
            let next = previous + Float(length)
            try! evaluation.stage(
                modelLayerIndex: 0, conv: next,
                ssm: next.reshaped([1, 1, 1, 1]))
            stateRows.append(next)
        }

        let stateValues = concatenated(stateRows, axis: 0).asType(.int32)
            .reshaped([batch, 1])
        let targetIDs =
            (tokens.asType(.int32)
                + broadcast(stateValues, to: [batch, length])) % Int32(32)
        let logits = fixtureLogits(targetIDs: targetIDs, batch: batch, length: length)
        let hidden = concatenated(stateRows, axis: 0).reshaped([batch, 1, 1])
        return (logits, hidden)
    }

    /// Capture-verify window: per-position states `previous + s + 1` are
    /// staged as `[length, ...]` stacks; per-position logits/hidden use the
    /// per-position state so the rectangular path is semantically identical
    /// to the serial per-column oracle.
    func forwardWithHiddenCaptured(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        recordPositionScope(tokens: tokens, positionIds: positionIds, hidden: true)
        precondition(captureWindows, "fixture built without capture-window support")
        if let positionIds {
            hiddenPositionIDs.append(positionIds[0].asArray(Int32.self))
        }
        let batch = tokens.dim(0)
        let length = tokens.dim(1)
        capturedVerifyWidths.append(length)
        let qkv = tokens.asType(.float32).reshaped([batch, 1, length, 1])
        for cache in caches {
            _ = cache.updateAndAttend(
                queries: qkv, keys: qkv, values: qkv, scale: 1, sinks: nil)
        }
        var perRowStates: [MLXArray] = []
        for evaluation in recurrentState {
            let previous =
                evaluation.inputState(modelLayerIndex: 0)?.conv
                ?? MLXArray.zeros([1, 1, 1])
            let stack = concatenated(
                (0 ..< length).map { previous + Float($0 + 1) }, axis: 0)
            try! evaluation.stageCaptured(
                modelLayerIndex: 0, conv: stack,
                ssm: stack.reshaped([length, 1, 1, 1]), positions: length)
            perRowStates.append(stack.reshaped([1, length]))
        }
        let states = concatenated(perRowStates, axis: 0)
        let targetIDs = (tokens.asType(.int32) + states.asType(.int32)) % Int32(32)
        let logits = fixtureLogits(targetIDs: targetIDs, batch: batch, length: length)
        let hidden = states.reshaped([batch, length, 1])
        return (logits, hidden)
    }

    private func recordPositionScope(tokens: MLXArray, positionIds: MLXArray?, hidden: Bool) {
        guard tokens.dim(0) > 1, let positionIds, positionIds.ndim == 3 else { return }
        let count = tokens.dim(0)
        batchPositionScopes.append(
            (
                hidden: hidden, positions: positionIds[0, 0..., 0].asArray(Int32.self),
                explicit: (0 ..< count).map {
                    CBv2Qwen4PositionScope.explicitPosition(row: $0, batch: count)
                }
            ))
    }

    private func fixtureLogits(
        targetIDs: MLXArray, batch: Int, length: Int
    ) -> MLXArray {
        let vocab = MLXArray(Int32(0) ..< Int32(32)).reshaped([1, 32])
        let targets = targetIDs.reshaped([-1, 1])
        if spreadLogits {
            return ((targets * 7 + vocab * 5) % 13)
                .asType(.float32).reshaped([batch, length, 32]) * 0.5
        }
        return MLX.where(vocab .== targets, 10, -10).reshaped([batch, length, 32])
    }
}

private final class QwenMTPIncompatibleTarget: QwenMTPFixtureModel {
    override var supportsRequestStatefulMTP: Bool { false }
}

@Suite("CBv2 Qwen-style request-stateful MTP", .serialized)
struct CBv2QwenMTPIntegrationTests {
    @Test("stateful target-prefix policy retains its isolated decode baseline")
    func statefulTargetPrefixDoesNotRequireChainedCalibration() throws {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0, targetPrefix: true)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(
                    enabled: true, maxDraftTokens: 1,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil)))
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        let baseline = driver.controllerDecision
        #expect(baseline.reason == "warmup_baseline")
        driver.recordStepCost(
            .init(
                decision: baseline, actualDepth: 0, costEligible: true,
                chained: false, seedOnly: false),
            wallTimeNanos: 12_000_000, finalizedPlainWork: true,
            finalizedSeedIDs: [], finalizedVerification: false, claimedSeedCostNanos: 0)
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        #expect(driver.controllerDecision.depth == 1)
        #expect(driver.controllerDecision.reason == "explore_cost")
    }

    @Test("an opted-in drafter re-measures the plain step after a cold first sample")
    func coldBaselineSampleIsAWarmup() throws {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0, targetPrefix: true, maxDraft: 4)
        drafter.coldBaselineWarmup = true
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(
                    enabled: true, maxDraftTokens: 4,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil)))
        func isolatedPlainStep(_ nanos: UInt64) -> CBv2MTPDepthDecision {
            driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
            let decision = driver.controllerDecision
            driver.recordStepCost(
                .init(
                    decision: decision, actualDepth: 0, costEligible: true,
                    chained: false, seedOnly: false),
                wallTimeNanos: nanos, finalizedPlainWork: true,
                finalizedSeedIDs: [], finalizedVerification: false, claimedSeedCostNanos: 0)
            return decision
        }
        // The engine's first decode: cold kernels, ten times the steady cost.
        #expect(isolatedPlainStep(120_000_000).reason == "warmup_baseline")
        #expect(driver.metricsSnapshot().costInputs.allSatisfy { $0.depth != 0 })
        // The warm-up left the baseline unmeasured, so the next plan probes again.
        #expect(isolatedPlainStep(12_000_000).reason == "warmup_baseline")
        let baseline = try #require(driver.metricsSnapshot().costInputs.first { $0.depth == 0 })
        #expect(baseline.samples == 1 && baseline.ewmaWallTimeNanos == 12_000_000)
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        #expect(driver.controllerDecision.reason == "explore_cost")
        // A third isolated plain step is an ordinary steady-state sample.
        driver.recordStepCost(
            .init(
                decision: CBv2MTPDepthDecision(
                    depth: 0, decodeRowBucket: 1, reason: "unprofitable", isExploration: false),
                actualDepth: 0, costEligible: true, chained: false, seedOnly: false),
            wallTimeNanos: 12_000_000, finalizedPlainWork: true,
            finalizedSeedIDs: [], finalizedVerification: false, claimedSeedCostNanos: 0)
        #expect(driver.metricsSnapshot().costInputs.first { $0.depth == 0 }?.samples == 2)
    }

    @Test("plain-token accounting follows the engine's own setting, else the process switch")
    func plainTokenAccountingIsPerEngine() throws {
        func plainTokens(_ setting: Bool?) throws -> Int {
            let model = QwenMTPFixtureModel()
            let drafter = QwenMTPFixtureDrafter(
                target: model, correctionOffset: 0, targetPrefix: true, maxDraft: 4)
            var config = CBv2MTPConfig(enabled: true, maxDraftTokens: 4, maxSpeculativeBatch: 1)
            config.countsPlainEmissions = setting
            let driver = try #require(
                CBv2MTPRoundDriver.build(model: model, drafter: drafter, config: config))
            driver.recordPlainEmittedToken()
            let metrics = driver.metricsSnapshot()
            #expect(metrics.countsPlainEmissions == (metrics.plainEmittedTokens == 1))
            return metrics.plainEmittedTokens
        }
        #expect(CBv2MTPConfig().countsPlainEmissions == nil)
        #expect(CBv2MTPConfig().defersRecurrentCommits == nil)
        #expect(try plainTokens(true) == 1)
        #expect(try plainTokens(false) == 0)
        #expect(try plainTokens(nil) == (CBv2MTPRoundDriver.envEmittedAccounting ? 1 : 0))
    }

    @Test("a cold positive-depth cost is re-measured instead of parking the policy at zero")
    func coldRoundCostIsRemeasured() throws {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0, targetPrefix: true, maxDraft: 4)
        drafter.coldBaselineWarmup = true
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(
                    enabled: true, maxDraftTokens: 4,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil)))
        // The opt-in refresh alone (the cold-outlier refresh would probe
        // depth 2 sooner).
        driver.coldRefreshEnabled = false
        let id = CBv2RequestID(7)
        func record(depth: Int, nanos: UInt64) {
            let decision = CBv2MTPDepthDecision(
                depth: depth, decodeRowBucket: 1, reason: "marginal_policy", isExploration: false)
            driver.recordStepCost(
                .init(
                    decision: decision, actualDepth: depth, costEligible: true,
                    chained: false, seedOnly: false),
                wallTimeNanos: nanos, finalizedPlainWork: depth == 0,
                finalizedSeedIDs: [], finalizedVerification: depth > 0,
                claimedSeedCostNanos: 0)
        }
        func depth() -> Int {
            driver.marginalDepth(
                for: id, offeredDepth: 4, remainingTokens: 400, verificationLimit: 7,
                decodeRowBucket: 1)
        }
        // Warm-ups, then a warm plain step and depth 1, then a cold depth-2
        // sample (that width's first kernel compiles): the slope says never draft.
        record(depth: 0, nanos: 120_000_000)
        record(depth: 0, nanos: 12_000_000)
        record(depth: 1, nanos: 90_000_000)
        record(depth: 1, nanos: 15_000_000)
        record(depth: 2, nanos: 90_000_000)
        record(depth: 2, nanos: 56_000_000)
        #expect(depth() == 0)
        // Plain steps age the measured depths; the stalest is probed once due.
        // Depth 1 was last run two isolated samples before depth 2.
        let interval = CBv2MTPRawCostEstimator.staleProbeInterval
        for _ in 0 ..< interval - 3 { record(depth: 0, nanos: 12_000_000) }
        #expect(depth() == 0)
        record(depth: 0, nanos: 12_000_000)
        #expect(depth() == 1)
        // A second warm depth-1 sample outweighs the cold depth 2 in the slope.
        record(depth: 1, nanos: 15_000_000)
        #expect(depth() == 1)
        record(depth: 0, nanos: 12_000_000)
        #expect(depth() == 2)
        // The warm re-measurement replaces the cold estimate outright.
        record(depth: 2, nanos: 18_000_000)
        #expect(depth() > 0)
    }

    /// One scripted single-row request on a fresh driver whose drafter has no
    /// opt-in refresh (as Qwen 3.5/3.6). Each plan takes the marginal policy's
    /// depth, except that a plan parked at zero runs the controller's
    /// `explore_deeper` depth-1 round after 8, 16, 32 ... (at most 256)
    /// parked plans. Depth-zero plans chain, as with depth-zero chaining, so
    /// they give no isolated cost sample. Returns every plan's depth.
    private static func scriptedPlanDepths(
        coldRefresh: Bool, plans: Int,
        cost: @escaping (_ plan: Int, _ depth: Int) -> Double,
        accepted: @escaping (_ plan: Int, _ depth: Int) -> Int
    ) throws -> (depths: [Int], fallbacks: [String: Int]) {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0, targetPrefix: true, maxDraft: 4)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(
                    enabled: true, maxDraftTokens: 4,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil)))
        driver.coldRefreshEnabled = coldRefresh
        let id = CBv2RequestID(9)
        let record = { (plan: Int, depth: Int, reason: String) in
            let decision = CBv2MTPDepthDecision(
                depth: depth, decodeRowBucket: 1, reason: reason,
                isExploration: reason != "marginal_policy")
            driver.recordStepCost(
                .init(
                    decision: decision, actualDepth: depth, costEligible: true,
                    chained: depth == 0 && reason == "marginal_policy", seedOnly: false),
                wallTimeNanos: UInt64(cost(plan, depth) * 1e6), finalizedPlainWork: depth == 0,
                finalizedSeedIDs: [], finalizedVerification: depth > 0, claimedSeedCostNanos: 0)
            guard depth > 0 else { return }
            let count = min(max(accepted(plan, depth), 0), depth)
            driver.observeRequestAcceptance(
                id: id, draftedDepth: depth, acceptedDepth: count,
                rejectionObserved: count < depth, endedByTruncation: false)
        }
        record(0, 0, "warmup_baseline")
        var depths: [Int] = []
        var parked = 0
        var exploreInterval = 8
        for plan in 0 ..< plans {
            var depth = driver.marginalDepth(
                for: id, offeredDepth: 4, remainingTokens: 100_000, verificationLimit: 7,
                decodeRowBucket: 1)
            var reason = "marginal_policy"
            if depth == 0 {
                parked += 1
                if parked >= exploreInterval {
                    depth = 1
                    reason = "explore_deeper"
                    parked = 0
                    exploreInterval = min(2 * exploreInterval, 256)
                }
            } else {
                parked = 0
                exploreInterval = 8
            }
            depths.append(depth)
            record(plan, depth, reason)
        }
        return (depths, driver.metricsSnapshot().controllerFallbacks)
    }

    @Test("the cold-outlier refresh leaves warm depth decisions unchanged")
    func coldRefreshKeepsWarmDecisions() throws {
        // Warm round costs (Qwen 3.6 35B, ms) with deterministic jitter and a
        // slowly growing context.
        let jitter: [Double] = [1.0, 0.92, 1.13, 0.86, 1.2, 0.97, 1.05, 0.9, 1.17]
        let warm = { (plan: Int, depth: Int) -> Double in
            let round: Double = 9.1 * (1.0 + 0.27 * Double(depth))
            let context: Double = 1.0 + Double(plan) / 4000.0
            return round * jitter[plan % jitter.count] * context
        }
        // Long accepted stretches with a rejection every fifth round, then a
        // stretch rejected at the first draft (the policy parks at zero),
        // then acceptance again (it drafts again).
        let accepted = { (plan: Int, depth: Int) -> Int in
            switch plan {
            case 150 ..< 200: return 0
            default: return plan % 5 == 0 ? 1 : depth
            }
        }
        let on = try Self.scriptedPlanDepths(
            coldRefresh: true, plans: 500, cost: warm, accepted: accepted)
        let off = try Self.scriptedPlanDepths(
            coldRefresh: false, plans: 500, cost: warm, accepted: accepted)
        #expect(on.depths == off.depths)
        #expect(on.fallbacks["cold_refresh"] == nil)
        // The script covers deep drafting, a parked stretch and its recovery.
        #expect(on.depths[0 ..< 150].contains { $0 >= 3 })
        #expect(on.depths[150 ..< 250].filter { $0 == 0 }.count >= 20)
        #expect(on.depths[400...].contains { $0 > 0 })
    }

    @Test("a cold depth-1 estimate is re-measured while plain steps chain")
    func coldRefreshRecoversAParkedPolicy() throws {
        // Cold Metal pipeline cache: each window width's first rounds
        // compile kernels (Qwen 3.6 35B on an M5 Ultra: depth 1 at 150, 90
        // and 35 ms against a warm 11.6). Plain steps are warm.
        func coldCost() -> (Int, Int) -> Double {
            var seen: [Int: Int] = [:]
            let coldDepthOne: [Double] = [150, 90, 35]
            return { (_: Int, depth: Int) -> Double in
                seen[depth, default: 0] += 1
                let n = seen[depth] ?? 1
                let warm: Double = 9.1 * (1.0 + 0.27 * Double(depth))
                switch depth {
                case 0: return warm
                case 1: return n <= 3 ? coldDepthOne[n - 1] : warm
                default: return n <= 2 ? 4.5 * warm : warm
                }
            }
        }
        let on = try Self.scriptedPlanDepths(
            coldRefresh: true, plans: 400, cost: coldCost(), accepted: { $1 })
        let off = try Self.scriptedPlanDepths(
            coldRefresh: false, plans: 400, cost: coldCost(), accepted: { $1 })
        // Without it the policy stays parked: only the controller's backed-off
        // explorations draft.
        #expect(off.depths[100...].filter { $0 > 0 }.count <= 3)
        #expect(off.fallbacks["cold_refresh"] == nil)
        // With it the outliers are re-measured within the request and the
        // policy drafts again, deeper than depth 1 too.
        #expect(on.depths[100...].filter { $0 > 0 }.count >= 250)
        #expect(on.depths[100...].contains { $0 >= 3 })
        #expect((on.fallbacks["cold_refresh"] ?? 0) >= 2)
    }

    @Test("a context-copy proposal sets the round depth and sees the carry token")
    func copiedDraftsSetTheRoundDepth() throws {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0, targetPrefix: true, maxDraft: 4)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(
                    enabled: true, maxDraftTokens: 4,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil)))
        let id = CBv2RequestID(11)
        func depth(remaining: Int = 400) -> Int {
            driver.marginalDepth(
                for: id, offeredDepth: 4, remainingTokens: remaining, verificationLimit: 7,
                decodeRowBucket: 1)
        }
        // A probe-first policy: with no costs measured it asks for depth 1.
        driver.recordStepCost(
            .init(
                decision: CBv2MTPDepthDecision(
                    depth: 0, decodeRowBucket: 1, reason: "warmup_baseline", isExploration: true),
                actualDepth: 0, costEligible: true, chained: false, seedOnly: false),
            wallTimeNanos: 12_000_000, finalizedPlainWork: true,
            finalizedSeedIDs: [], finalizedVerification: false, claimedSeedCostNanos: 0)
        #expect(depth() == 1)
        // No assistant state or carry: no copy.
        drafter.copiedDrafts = 3
        #expect(depth() == 1)
        let state = try #require(
            try driver.takeOrMakeAssistantState(for: id, maximumSequenceLength: 64))
        driver.restoreAssistantState(state, for: id)
        driver.storeCarry(
            id: id, token: 9, hidden: MLXArray.zeros([1, 1, 1]), tokensCount: 5, kvOffset: 4)
        #expect(depth() == 3)
        #expect(drafter.hostTokens[4] == 9)
        #expect(driver.metricsSnapshot().controllerFallbacks["context_copy", default: 0] == 1)
        // Every ordinary limit still bounds the copy.
        #expect(depth(remaining: 3) == 2)
        drafter.copiedDrafts = 0
        #expect(depth() == 1)
    }

    @Test("without the opt-in the first plain-step sample is the baseline")
    func coldBaselineSampleIsKeptByDefault() throws {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0, targetPrefix: true, maxDraft: 4)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(
                    enabled: true, maxDraftTokens: 4,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil)))
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        let decision = driver.controllerDecision
        #expect(decision.reason == "warmup_baseline")
        driver.recordStepCost(
            .init(
                decision: decision, actualDepth: 0, costEligible: true,
                chained: false, seedOnly: false),
            wallTimeNanos: 120_000_000, finalizedPlainWork: true,
            finalizedSeedIDs: [], finalizedVerification: false, claimedSeedCostNanos: 0)
        let baseline = try #require(driver.metricsSnapshot().costInputs.first { $0.depth == 0 })
        #expect(baseline.samples == 1 && baseline.ewmaWallTimeNanos == 120_000_000)
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        #expect(driver.controllerDecision.reason == "explore_cost")
    }

    @Test("assistant allocation refusal restores ownership for terminal cleanup")
    func assistantConfigurationFailureRestoresOwnership() throws {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(target: model, correctionOffset: 0)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(enabled: true, maxDraftTokens: 1, fixedDraftTokens: 1)))
        let id = CBv2RequestID(899)
        driver.storeCarry(
            id: id, token: 2, hidden: MLXArray.zeros([1, 1, 1]),
            tokensCount: 1, kvOffset: 1)
        drafter.failsConfiguration = true
        do {
            _ = try driver.takeOrMakeAssistantState(for: id, maximumSequenceLength: 8)
            Issue.record("forced assistant configuration failure was accepted")
        } catch {}
        #expect(drafter.created == 1)
        #expect(drafter.released == 0)
        driver.requestDidFinish(id)
        #expect(drafter.released == 1)
        #expect(driver.requestStateCountForTesting == 0)
    }

    private func engine(
        correctionOffset: Int, enabled: Bool = true,
        mtpConfig: CBv2MTPConfig? = nil,
        captureWindows: Bool = false, spreadLogits: Bool = false,
        compactReplay: Bool = false,
        verification: CBv2MTPVerificationMode = .serialTarget,
        targetPrefix: Bool = false, maxDraft: Int? = 1,
        advanceHiddenPerDraft: Bool = false,
        sampler: (any CBv2StepSampler)? = nil,
        qwen4Positions: Bool = false,
        ordinaryDecodeHistory: Bool = false,
        speculativeBatch: Int? = 1,
        loopConfig: CBv2EngineLoopConfig = .init()
    ) -> (EngineV2, QwenMTPFixtureDrafter, QwenMTPFixtureModel) {
        let model = QwenMTPFixtureModel(
            captureWindows: captureWindows, spreadLogits: spreadLogits,
            compactReplay: compactReplay)
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: correctionOffset,
            verification: verification, targetPrefix: targetPrefix,
            maxDraft: maxDraft,
            advanceHiddenPerDraft: advanceHiddenPerDraft,
            ordinaryDecodeHistory: ordinaryDecodeHistory,
            speculativeBatch: speculativeBatch)
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1,
                qwen4IndexerCompressRatio: qwen4Positions ? 4 : nil)
        ]
        return (
            EngineV2(
                model: model, layerKinds: kinds,
                backend: CBv2ContiguousKVBackend(
                    config: .init(bytesCapacity: 1 << 20, kvDType: .float32)),
                cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
                sampler: sampler ?? CBv2GreedySampler(),
                schedulerConfig: .init(
                    maxConcurrentRequests: 2, maxBatchedTokensPerStep: 32,
                    prefillChunkSize: 8, maxWaiting: 4),
                loopConfig: loopConfig,
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: enabled ? drafter : nil,
                mtpConfig: mtpConfig
                    ?? .init(
                        enabled: enabled, maxDraftTokens: 7,
                        maxSpeculativeBatch: 8, fixedDraftTokens: 7,
                        verificationMode: .rectangular,
                        maxAutomaticRectangularTokens: 64)),
            drafter, model
        )
    }

    private func run(
        _ engine: EngineV2, id: UInt64 = 1,
        sampling: CBv2SamplingParams = .init(temperature: 0),
        maxTokens: Int = 10
    ) async throws -> CBv2SchedCollected {
        await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: CBv2RequestID(id), promptTokens: [2, 4, 6],
                    sampling: sampling, maxTokens: maxTokens)))
    }

    @Test("cancellation between hybrid restoration and deadline commit releases every owner")
    func cancellationAfterHybridRestoreBeforeDeadlineCommit() async throws {
        final class RestoreGate: @unchecked Sendable {
            let entered = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)
            func block() {
                entered.signal()
                _ = release.wait(timeout: .now() + 10)
            }
        }
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let model = QwenMTPFixtureModel(checkpoints: true)
        let drafter = QwenMTPFixtureDrafter(target: model, correctionOffset: 0)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxConcurrentPartialPrefills: 1,
                maxWaiting: 2, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 128 << 10, modelID: "fixture",
                promptContractID: "template", buildID: "fixture"),
            mtpDrafter: drafter,
            mtpConfig: .init(
                enabled: true, maxDraftTokens: 1, fixedDraftTokens: 1,
                verificationMode: .serialTarget))
        let cache = try #require(engine.hybridPrefixCache)
        let checkpoint = try #require(
            drafter.capturePrefixCheckpoint(
                requestState: drafter.makeRequestState(), targetInputCount: chunk))
        let roots = cache.capture(
            requestID: .init(900), position: chunk, chunkSize: chunk,
            spec: try #require(model.recurrentStateSpec),
            layers: [
                0: .init(conv: MLXArray.zeros([1, 1, 1]), ssm: MLXArray.zeros([1, 1, 1, 1]))
            ],
            assistant: checkpoint)
        asyncEval(roots)
        let prompt = Array(repeating: 2, count: chunk + 1)
        let kv = MLXArray.zeros([1, 1, chunk + 1, 1])
        asyncEval(kv)
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            cache.publish(
                requestID: .init(900), tokens: prompt, cacheSalt: nil,
                kv: [(keys: kv, values: kv, offset: chunk + 1)], backingBytes: kv.nbytes * 2
            ) { done.resume() }
        }
        #expect(cache.stats.entries == 1)
        let candidate = try #require(
            cache.candidate(
                tokens: prompt, cacheSalt: nil, maximumChunkSize: chunk))
        #expect(candidate.prefillTokensSaved == chunk)
        let gate = RestoreGate()
        drafter.restoreHook = { gate.block() }
        let request = CBv2Request(id: .init(901), promptTokens: prompt, maxTokens: 1)
        let admission = CBv2FirstTokenDeadlineAdmission(
            deadline: ContinuousClock().now.advanced(by: .seconds(60)),
            conservativePrefillTokensPerSecond: 1_000,
            conservativeDecodeTokensPerSecond: 1_000)
        let submission = Task { try await engine.submit(request, firstTokenDeadline: admission) }
        let entered = await cbv2SchedWait { gate.entered.wait(timeout: .now()) == .success }
        #expect(entered)
        submission.cancel()
        gate.release.signal()
        do {
            switch try await submission.value {
            case .admitted:
                Issue.record("cancelled pre-commit admission unexpectedly succeeded")
            case .deadlineUnreachable:
                Issue.record("fixture did not reach the hybrid restoration boundary")
            }
        } catch is CancellationError {
            // The queue acknowledges cancellation only after undoing adoption.
        }
        engine.loopForTesting.onEngineQueueSync {
            #expect(engine.loopForTesting.recurrentStates.isEmpty)
            #expect(engine.loopForTesting.mtp?.requestStateCountForTesting == 0)
            #expect(engine.loopForTesting.scheduler.record(for: request.id) == nil)
        }
        #expect(!cache.hasStagedCheckpoints(requestID: request.id))
        #expect(backend.bytesReserved == 0)
        let retry = await cbv2SchedCollect(try engine.submit(request))
        #expect(retry.finishReason == .length)
        #expect(retry.usage?.prefixCacheTier == .resident)
        #expect(retry.usage?.prefixCachePrefillTokensSaved == chunk)
        await engine.shutdown()
        #expect(cache.stats.retainedBytes == 0)
    }

    @Test("a folded-ahead window counts as a prefold window, never as a controller reason")
    func prefoldWindowIsNotAFallback() throws {
        let model = QwenMTPFixtureModel(captureWindows: true)
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0, verification: .rectangular, maxDraft: 2)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(
                    enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
                    fixedDraftTokens: 2, verificationMode: .rectangular,
                    maxAutomaticRectangularTokens: 4)))
        let before = driver.metricsSnapshot()
        #expect(before.prefoldWindows == 0)
        driver.recordPrefoldWindow()
        driver.recordPrefoldWindow()
        let after = driver.metricsSnapshot()
        #expect(after.prefoldWindows == 2)
        #expect(after.controllerFallbacks == before.controllerFallbacks)
        #expect(after.controllerFallbacks["prefold"] == nil)
    }

    @Test("policy is forced to serial B1 depth one")
    func forcedPolicy() async throws {
        let (engine, _, _) = engine(correctionOffset: 0)
        let driver = try #require(engine.loopForTesting.mtp)
        #expect(driver.config.verificationMode == .serialTarget)
        #expect(driver.config.maxAutomaticRectangularTokens == 0)
        #expect(driver.config.maxDraftTokens == 1)
        #expect(driver.config.fixedDraftTokens == 1)
        #expect(driver.config.maxSpeculativeBatch == 1)
        #expect(engine.admissionForTesting.auxiliaryBytesPerToken == 8)
        #expect(engine.admissionForTesting.auxiliaryTokenGranularity == 256)
        #expect(engine.admissionForTesting.auxiliaryTokenAllocationPadding == 1)
        #expect(engine.admissionForTesting.fixedBytesPerRequest == 24)
        #expect(engine.admissionForTesting.allocatedBytes(forTokens: 1) == 2_076)
        #expect(engine.admissionForTesting.allocatedBytes(forTokens: 256) == 5_144)
        #expect(engine.admissionForTesting.allocatedBytes(forTokens: 257) == 5_148)
        #expect(engine.admissionForTesting.allocatedBytes(forTokens: 511) == 6_164)
        #expect(engine.admissionForTesting.allocatedBytes(forTokens: 512) == 8_216)
        // The driver's request state is engine-thread confined. The engine
        // loop is already running and can read it in `publishGauges`, so the
        // test changes it on the engine queue only.
        engine.loopForTesting.onEngineQueueSync {
            let state = QwenMTPFixtureState()
            state.materializedBytes = 1_234
            driver.restoreAssistantState(state, for: CBv2RequestID(403))
            #expect(driver.materializedAssistantBytes() == 1_234)
            let detached = QwenMTPFixtureState()
            detached.materializedBytes = 321
            #expect(driver.materializedAssistantBytes(detachedStates: [state, detached]) == 1_555)
            driver.invalidateCarry(CBv2RequestID(403))
        }
        let id = CBv2RequestID(404)
        try engine.admissionForTesting.reserve(id: id, additionalTokens: 3)
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.publishGauges()
        }
        #expect(
            engine.capacity().kvBytesReserved
                == engine.admissionForTesting.bytesReserved)
        #expect(engine.capacity().kvBytesReserved > 3 * 8)
        engine.admissionForTesting.releaseAll(id: id)
        await engine.shutdown()
    }

    @Test("request-stateful drafter fails safe without an exact target seam")
    func incompatibleTargetFallback() async {
        let model = QwenMTPIncompatibleTarget()
        let drafter = QwenMTPFixtureDrafter(target: model, correctionOffset: 0)
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        ]
        let engine = EngineV2(
            model: model, layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(
                config: .init(bytesCapacity: 1 << 20, kvDType: .float32)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2GreedySampler(),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: drafter,
            mtpConfig: .init(enabled: true, fixedDraftTokens: 1))
        #expect(engine.mtpMetricsSnapshot() == nil)
        #expect(engine.mtpInactiveReason != nil)
        await engine.shutdown()
    }

    @Test("default and zero caller policies clamp to serial B1 depth <= 1")
    func forcedDefaultAndZeroPolicy() async throws {
        // Contract update (capture-verify): the driver no longer force-pins
        // `fixedDraftTokens = 1` for request-stateful recurrent drafters. A
        // serial-mode drafter still clamps depth/batch to the proven k<=1 /
        // B=1 shape, but a nil fixed depth stays adaptive (the controller
        // works within maxDraftTokens == 1) and an explicit caller 0 stays
        // an explicit target-only probe mode instead of being promoted.
        let configs: [(CBv2MTPConfig, Int?)] = [
            (CBv2MTPConfig(enabled: true), nil),
            (
                CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 7, maxSpeculativeBatch: 8,
                    fixedDraftTokens: 0, verificationMode: .rectangular,
                    maxAutomaticRectangularTokens: 64), 0
            ),
        ]
        for (index, (config, expectedFixed)) in configs.enumerated() {
            let (engine, _, _) = engine(correctionOffset: 0, mtpConfig: config)
            let driver = try #require(engine.loopForTesting.mtp)
            #expect(driver.config.verificationMode == .serialTarget)
            #expect(driver.config.maxAutomaticRectangularTokens == 0)
            #expect(driver.config.maxDraftTokens == 1)
            #expect(driver.config.fixedDraftTokens == expectedFixed)
            #expect(driver.config.maxSpeculativeBatch == 1)
            _ = try await run(engine, id: UInt64(500 + index))
            await engine.shutdown()
        }
    }

    @Test("recurrent targets reject non-stateful drafters")
    func nonStatefulDrafterFallback() {
        final class FrozenDrafter: CBv2MTPDrafter {
            final class Prepared: CBv2MTPPreparedCapture {}
            let target: ObjectIdentifier
            init(_ target: AnyObject) { self.target = ObjectIdentifier(target) }
            var mtpTargetIdentity: ObjectIdentifier? { target }
            func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Prepared() }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
            ) -> (tokens: MLXArray, hidden: MLXArray) { (tokens, hidden) }
        }

        let model = QwenMTPFixtureModel()
        #expect(
            CBv2MTPRoundDriver.build(
                model: model, drafter: FrozenDrafter(model),
                config: .init(enabled: true, fixedDraftTokens: 1)) == nil)
    }

    @Test("incompatible Qwen position axes fail before model execution")
    func incompatiblePositionAxesRejected() async {
        let (engine, _, _) = engine(correctionOffset: 0)
        let positions = CBv2PositionState(
            promptPositionIds: MLXArray.zeros([2, 1, 3], dtype: .int32),
            decodeDeltas: [0])
        let media = CBv2MultimodalInput(
            spans: [CBv2ImageSpan(tokenOffset: 1, length: 1)],
            attention: .causal,
            positionState: positions,
            embeddings: { [MLXArray.zeros([1, 1, 1])] })
        #expect(throws: CBv2MultimodalError.self) {
            _ = try engine.submit(
                CBv2Request(
                    id: CBv2RequestID(506), promptTokens: [1, 2, 3], maxTokens: 1,
                    multimodal: media, positionState: positions))
        }
        await engine.shutdown()
    }

    @Test("accepted and rejected drafts preserve target token authority and state")
    func acceptedRejectedParity() async throws {
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(baseline)
        await baseline.shutdown()

        for correctionOffset in [0, 1] {
            let (mtp, drafter, _) = engine(correctionOffset: correctionOffset)
            let actual = try await run(mtp)
            let metrics = try #require(mtp.mtpMetricsSnapshot())
            await mtp.shutdown()

            #expect(actual.tokens == expected.tokens)
            // Host tokens reach the drafter at their positions: the prompt,
            // every round's seed and kept tokens, exactly as committed.
            let committed = [2, 4, 6] + actual.tokens
            #expect(!drafter.hostTokenConflict)
            #expect((0 ..< 3).allSatisfy { drafter.hostTokens[$0] == committed[$0] })
            #expect(drafter.hostTokens.count > 3)
            #expect(
                drafter.hostTokens.allSatisfy {
                    $0.key < committed.count && committed[$0.key] == $0.value
                })
            #expect(metrics.rectangularVerificationRounds == 0)
            #expect(metrics.serialVerificationRounds > 0)
            #expect(drafter.created > 0)
            #expect(drafter.released == drafter.created)
            if correctionOffset == 0 {
                #expect(drafter.finalized.contains(2))
            } else {
                #expect(drafter.finalized.contains(1))
            }
            #expect(drafter.committedBeforeDraft.count > 1)
            for index in drafter.finalized.indices.dropLast() {
                #expect(
                    drafter.committedBeforeDraft[index + 1]
                        == drafter.committedBeforeDraft[index] + drafter.finalized[index])
            }
            #expect(mtp.loopForTesting.recurrentStates.isEmpty)
            #expect(mtp.loopForTesting.mtp?.requestStateCountForTesting == 0)
        }
    }

    @Test("multimodal history gate preserves stateless Gemma eligibility")
    func statelessMultimodalEligibility() {
        #expect(
            EngineLoopV2.mtpMultimodalHistoryEligible(
                hasSpans: true, tracksPersistentHistory: false))
        #expect(
            !EngineLoopV2.mtpMultimodalHistoryEligible(
                hasSpans: true, tracksPersistentHistory: true))
        #expect(
            EngineLoopV2.mtpMultimodalHistoryEligible(
                hasSpans: false, tracksPersistentHistory: true))
    }

    @Test("multimodal prompt remains target-only without trusted hidden capture")
    func positionedCausalMediaMTP() async throws {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(target: model, correctionOffset: 0)
        let kinds = [
            CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        ]
        let engine = EngineV2(
            model: model, layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(
                config: .init(bytesCapacity: 1 << 20, kvDType: .float32)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: 8,
                prefillChunkSize: 8, maxWaiting: 2),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: drafter,
            mtpConfig: .init(enabled: true, fixedDraftTokens: 1))
        let positions = CBv2PositionState(
            promptPositionIds: MLXArray([
                Int32(0), 1, 2,
                Int32(0), 1, 2,
                Int32(0), 1, 2,
            ]).reshaped([3, 1, 3]),
            decodeDeltas: [100])
        let media = CBv2MultimodalInput(
            spans: [.init(tokenOffset: 1, length: 1)], attention: .causal,
            positionState: positions
        ) { [MLXArray.ones([1, 1, 1])] }

        let result = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: CBv2RequestID(405), promptTokens: [2, 4, 6],
                    sampling: .init(temperature: 0), maxTokens: 6,
                    multimodal: media)))
        let metrics = try #require(engine.mtpMetricsSnapshot())
        #expect(result.finishReason == .length)
        #expect(drafter.created == 0)
        #expect(metrics.rounds == 0)
        #expect(engine.loopForTesting.mtp?.requestStateCountForTesting == 0)
        await engine.shutdown()
    }

    @Test("MTP verification can share a plan with recurrent prompt prefill")
    func mixedVerificationAndPrefill() async throws {
        let (engine, _, _) = engine(correctionOffset: 0)
        let shortStream = try engine.submit(
            CBv2Request(
                id: CBv2RequestID(406), promptTokens: [2],
                sampling: .init(temperature: 0), maxTokens: 12))
        let longStream = try engine.submit(
            CBv2Request(
                id: CBv2RequestID(407),
                promptTokens: Array(repeating: 3, count: 48),
                sampling: .init(temperature: 0), maxTokens: 2))
        async let short = cbv2SchedCollect(shortStream)
        async let long = cbv2SchedCollect(longStream)
        let (shortResult, longResult) = await (short, long)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(shortResult.finishReason == .length)
        #expect(longResult.finishReason == .length)
        #expect(metrics.serialVerificationRounds > 0)
    }

    @Test("cancel releases assistant and recurrent request state")
    func cancellationCleanup() async throws {
        let (engine, drafter, _) = engine(correctionOffset: 0)
        let request = CBv2Request(
            id: CBv2RequestID(99), promptTokens: [1, 3, 5],
            sampling: .init(temperature: 0), maxTokens: 512)
        let stream = try engine.submit(request)
        var finish: CBv2FinishReason?
        for await event in stream {
            switch event {
            case .delta:
                let admission = engine.admissionForTesting
                let target = admission.targetBytesReserved(
                    partitionedBy: Set(engine.loopForTesting.kvStates.keys))
                let expected =
                    max(
                        engine.loopForTesting.backend.bytesReserved, target.materialized)
                    + target.unmaterialized + admission.nonBackendBytesReserved
                #expect(engine.loopForTesting.backend.bytesReserved > target.materialized)
                #expect(engine.capacity().kvBytesReserved == expected)
                engine.cancel(request.id)
            case .finished(let reason, _):
                finish = reason
            }
        }
        #expect(finish == .cancelled)
        await engine.shutdown()
        #expect(drafter.released == drafter.created)
        #expect(engine.loopForTesting.recurrentStates.isEmpty)
        #expect(engine.loopForTesting.mtp?.requestStateCountForTesting == 0)
    }

    @Test("cancellation after captured rounds releases retained stacks and reservations")
    func capturedCancellationCleanup() async throws {
        let (engine, drafter, model) = engine(
            correctionOffset: 1,
            captureWindows: true, verification: .rectangular, maxDraft: 3)
        let request = CBv2Request(
            id: CBv2RequestID(199), promptTokens: [1, 3, 5],
            sampling: .init(temperature: 0), maxTokens: 4096)
        let stream = try engine.submit(request)
        var requestedCancel = false
        var finish: CBv2FinishReason?
        for await event in stream {
            switch event {
            case .delta:
                if !requestedCancel,
                    (engine.mtpMetricsSnapshot()?.rectangularVerificationRounds ?? 0) >= 2
                {
                    requestedCancel = true
                    engine.cancel(request.id)
                }
            case .finished(let reason, _):
                finish = reason
            }
        }
        #expect(requestedCancel && finish == .cancelled)
        await engine.shutdown()
        #expect(model.capturedVerifyWidths.count >= 2)
        #expect(drafter.created > 0 && drafter.released == drafter.created)
        #expect(engine.loopForTesting.recurrentStates.isEmpty)
        #expect(engine.loopForTesting.mtp?.requestStateCountForTesting == 0)
        #expect(engine.loopForTesting.backend.bytesReserved == 0)
        #expect(engine.capacity().kvBytesInUse == 0)
    }

    @Test("preemption invalidation releases assistant history")
    func preemptionCleanup() throws {
        let model = QwenMTPFixtureModel()
        let drafter = QwenMTPFixtureDrafter(target: model, correctionOffset: 0)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(enabled: true, fixedDraftTokens: 1)))
        let id = CBv2RequestID(201)
        driver.storeCarry(
            id: id, token: 7, hidden: MLXArray.zeros([1, 1, 1]),
            tokensCount: 4, kvOffset: 3)
        #expect(drafter.created == 1)
        #expect(driver.requestStateCountForTesting > 0)

        // `EngineLoopV2.handlePreemptions` calls this exact hook before
        // releasing target KV and recurrent state for a full restart.
        driver.invalidateCarry(id)
        #expect(drafter.released == 1)
        #expect(driver.requestStateCountForTesting == 0)
    }

    // MARK: - Capture-verify (rectangular recurrent verification)

    @Test("capture-verify rounds preserve target token authority and state")
    func captureVerifyParity() async throws {
        // Baseline never speculates. Fixture logits are a function of the
        // request-owned recurrent STATE at every position, so token parity
        // with the baseline proves both commit paths restore/select exactly
        // the right captured state: correctionOffset 0 drafts always match
        // (accepted commit selects position 2), offset 1 never matches
        // (rejected commit restores the post-seed snapshot).
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(baseline)
        await baseline.shutdown()

        for correctionOffset in [0, 1] {
            let (mtp, drafter, _) = engine(
                correctionOffset: correctionOffset,
                captureWindows: true, verification: .rectangular)
            let driver = try #require(mtp.loopForTesting.mtp)
            #expect(driver.config.verificationMode == .rectangular)
            #expect(driver.config.maxDraftTokens == 1)
            #expect(driver.config.maxSpeculativeBatch == 1)
            let actual = try await run(mtp)
            let metrics = try #require(mtp.mtpMetricsSnapshot())
            await mtp.shutdown()

            #expect(actual.tokens == expected.tokens)
            #expect(metrics.rectangularVerificationRounds > 0)
            #expect(metrics.serialVerificationRounds == 0)
            if correctionOffset == 0 {
                #expect(metrics.acceptedTokens > 0)
            } else {
                #expect(metrics.acceptedTokens == 0)
                #expect(metrics.rounds > 0)
            }
            #expect(drafter.released == drafter.created)
            #expect(mtp.loopForTesting.recurrentStates.isEmpty)
            #expect(mtp.loopForTesting.mtp?.requestStateCountForTesting == 0)
        }
    }

    @Test("fixed depth zero is target-only with no assistant state")
    func fixedZeroParityAndNoState() async throws {
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(baseline, id: 900, maxTokens: 12)
        await baseline.shutdown()

        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 4, maxSpeculativeBatch: 1,
            fixedDraftTokens: 0, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: 8)
        let (targetOnly, drafter, model) = engine(
            correctionOffset: 0, mtpConfig: config,
            captureWindows: true, verification: .rectangular, maxDraft: 4)
        let actual = try await run(targetOnly, id: 901, maxTokens: 12)
        #expect(actual.tokens == expected.tokens)
        #expect(targetOnly.admissionForTesting.auxiliaryBytesPerToken == 0)
        #expect(drafter.created == 0)
        #expect(drafter.observedWidths.isEmpty)
        #expect(model.capturedVerifyWidths.isEmpty)
        #expect(model.topTwoCalls == 0)
        let metrics = try #require(targetOnly.mtpMetricsSnapshot())
        #expect(metrics.costInputs.isEmpty)
        #expect(targetOnly.chainedStepCount > 0)
        await targetOnly.shutdown()
    }

    @Test("fixed stateful depth does not require adaptive top-two policy")
    func fixedStatefulDepthWithoutTopTwoPolicy() {
        let model = QwenMTPFixtureModel(
            captureWindows: true, policyTopTwoAvailable: false)
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0, verification: .rectangular,
            maxDraft: 2)
        let fixed = CBv2MTPRoundDriver.build(
            model: model, drafter: drafter,
            config: CBv2MTPConfig(
                enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
                fixedDraftTokens: 2, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 4))
        #expect(fixed?.config.fixedDraftTokens == 2)
        #expect(fixed?.config.maxDraftTokens == 2)

        let adaptive = CBv2MTPRoundDriver.build(
            model: model, drafter: drafter,
            config: CBv2MTPConfig(
                enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
                fixedDraftTokens: nil, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 4))
        #expect(adaptive == nil)
    }

    @Test("fixed positive depth captures decode history while batch pressure forces zero")
    func fixedDepthTemporaryZeroCapturesHistory() async throws {
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(baseline, id: 930, maxTokens: 10)
        await baseline.shutdown()

        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 4, maxSpeculativeBatch: 1,
            fixedDraftTokens: 2, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: 8)
        let (mtp, drafter, _) = engine(
            correctionOffset: 0, mtpConfig: config,
            captureWindows: true, verification: .rectangular, maxDraft: 4)
        async let first = run(mtp, id: 931, maxTokens: 10)
        async let second = run(mtp, id: 932, maxTokens: 10)
        let values = try await (first, second)
        #expect(values.0.tokens == expected.tokens)
        #expect(values.1.tokens == expected.tokens)
        #expect(drafter.observedWidths.contains(1))
        await mtp.shutdown()
        #expect(drafter.released == drafter.created)
    }

    // MARK: - Ordinary-decode history and prefill carries

    /// Admit every request atomically before the first step, so the cohort
    /// and therefore the speculative batch gate are deterministic.
    private func runTogether(
        _ engine: EngineV2, _ requests: [CBv2Request]
    ) async throws -> [CBv2SchedCollected] {
        let streams = try engine.loopForTesting.onEngineQueueSync {
            try requests.map { try engine.submit($0) }
        }
        var results: [CBv2SchedCollected] = []
        for stream in streams { results.append(await cbv2SchedCollect(stream)) }
        return results
    }

    @Test("batch-gated history rows chain and observe every committed input once")
    func batchGatedRowsChainWithCompleteHistory() async throws {
        let prompts = [[2, 4, 6], [1, 3, 5, 7, 9]]
        var expected: [[Int]] = []
        for (index, prompt) in prompts.enumerated() {
            let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
            expected.append(
                await cbv2SchedCollect(
                    try baseline.submit(
                        CBv2Request(
                            id: CBv2RequestID(UInt64(1300 + index)), promptTokens: prompt,
                            sampling: .init(temperature: 0), maxTokens: 10))
                ).tokens)
            await baseline.shutdown()
        }

        for ordinary in [true, false] {
            // Adaptive policy: the seed path would pay a policy top-two per row.
            let config = CBv2MTPConfig(
                enabled: true, maxDraftTokens: 4, maxSpeculativeBatch: 1,
                fixedDraftTokens: nil, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 8, ordinaryDecodeHistory: ordinary)
            let (mtp, drafter, model) = engine(
                correctionOffset: 0, mtpConfig: config, captureWindows: true,
                verification: .rectangular, maxDraft: 4, ordinaryDecodeHistory: true)
            let results = try await runTogether(
                mtp,
                prompts.enumerated().map { index, prompt in
                    CBv2Request(
                        id: CBv2RequestID(UInt64(1310 + index)), promptTokens: prompt,
                        sampling: .init(temperature: 0), maxTokens: 10)
                })
            let metrics = try #require(mtp.mtpMetricsSnapshot())
            let chained = mtp.chainedStepCount
            await mtp.shutdown()

            #expect(results.map(\.tokens) == expected)
            #expect(metrics.rounds == 0)
            // Gap-free, duplicate-free history in commit order: every target
            // input except the never-fed final token, each paired with the
            // hidden row of its own position (fixture hidden = position + 1).
            // Ordinary rows feed history at finalize, after the step that
            // finishes a row released it, so that step's input is not fed.
            let unobserved = ordinary ? 2 : 1
            let histories = drafter.observedHistories
            #expect(histories.count == prompts.count)
            for (prompt, tokens) in zip(prompts, expected) {
                let history = histories.first { $0.tokens.starts(with: prompt) }
                #expect(history?.tokens == prompt + tokens.dropLast(unobserved))
                #expect(
                    history?.hidden
                        == Array(prompt.count ... prompt.count + tokens.count - unobserved))
            }
            #expect(drafter.released == drafter.created)
            if ordinary {
                #expect(chained > 0)
                #expect(metrics.seedSteps == 0)
                #expect(model.topTwoCalls == 0)
            } else {
                #expect(chained == 0)
                #expect(metrics.seedSteps > 0)
                #expect(model.topTwoCalls > 0)
            }
        }
    }

    @Test("a batch-gated row resumes speculation from its finalized carry")
    func batchGatedRowResumesFromFinalizedCarry() async throws {
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(baseline, id: 1320, maxTokens: 24)
        await baseline.shutdown()

        for ordinary in [true, false] {
            let config = CBv2MTPConfig(
                enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
                fixedDraftTokens: 2, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 8, ordinaryDecodeHistory: ordinary)
            let (mtp, drafter, _) = engine(
                correctionOffset: 0, mtpConfig: config, captureWindows: true,
                verification: .rectangular, maxDraft: 2, ordinaryDecodeHistory: true)
            let results = try await runTogether(
                mtp,
                [24, 4].enumerated().map { index, maxTokens in
                    CBv2Request(
                        id: CBv2RequestID(UInt64(1321 + index)), promptTokens: [2, 4, 6],
                        sampling: .init(temperature: 0), maxTokens: maxTokens)
                })
            let metrics = try #require(mtp.mtpMetricsSnapshot())
            let chained = mtp.chainedStepCount
            await mtp.shutdown()

            #expect(results[0].tokens == expected.tokens)
            #expect(results[1].tokens == Array(expected.tokens.prefix(4)))
            #expect(metrics.rounds > 0)
            #expect(drafter.released == drafter.created)
            if ordinary {
                // Prefill carries, then batch-gated chained decode, then rounds
                // from the last chained finalize's carry: no row ever lacks a
                // carry, and only the lone row's output-budget tail may seed.
                #expect(chained > 0)
                #expect(metrics.controllerFallbacks["synchronized_seed"] == nil)
                #expect(metrics.seedSteps <= 1)
            } else {
                #expect(chained == 0)
                #expect(metrics.seedSteps > 0)
            }
        }
    }

    @Test("ordinary-decode history requires a drafter without the observation fence")
    func ordinaryHistoryOptInExcludesFencedDrafters() throws {
        for fence in [false, true] {
            let model = QwenMTPFixtureModel(captureWindows: true)
            let drafter = QwenMTPFixtureDrafter(
                target: model, correctionOffset: 0, verification: .rectangular, maxDraft: 2,
                ordinaryDecodeHistory: true, committedObservationFence: fence)
            let driver = try #require(
                CBv2MTPRoundDriver.build(
                    model: model, drafter: drafter,
                    config: .init(
                        enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
                        verificationMode: .rectangular, maxAutomaticRectangularTokens: 8)))
            #expect(driver.tracksPersistentHistory)
            #expect(driver.feedsHistoryFromOrdinaryDecode == !fence)
            #expect(driver.seedsCarryFromPrefill == !fence)
        }
    }

    private func waitUntilSuspended(_ engine: EngineV2, at step: Int) async throws {
        for _ in 0 ..< 200 {
            if engine.loopForTesting.onEngineQueueSync({ engine.loopForTesting.stepCount >= step })
            {
                return
            }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        Issue.record("engine did not reach step \(step)")
    }

    @Test("a speculating row's verify carry primes history once when a row joins")
    func joinAfterRoundsPrimesHistoryOnce() async throws {
        let prompts = [[2, 4, 6], [1, 3, 5, 7, 9]]
        let maxTokens = [24, 6]
        var expected: [[Int]] = []
        for (index, prompt) in prompts.enumerated() {
            let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
            expected.append(
                await cbv2SchedCollect(
                    try baseline.submit(
                        CBv2Request(
                            id: CBv2RequestID(UInt64(1340 + index)), promptTokens: prompt,
                            sampling: .init(temperature: 0), maxTokens: maxTokens[index]))
                ).tokens)
            await baseline.shutdown()
        }

        for ordinary in [true, false] {
            let config = CBv2MTPConfig(
                enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
                fixedDraftTokens: 2, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 8, ordinaryDecodeHistory: ordinary,
                prefillCarry: true)
            let (mtp, drafter, _) = engine(
                correctionOffset: 0, mtpConfig: config, captureWindows: true,
                verification: .rectangular, maxDraft: 2, ordinaryDecodeHistory: true)
            let loop = mtp.loopForTesting
            // The first row prefills and runs two rounds alone; the second
            // joins while the second round's verify carry is pending.
            let first = try loop.onEngineQueueSync {
                loop.suspendStepExecutionAtCountForTesting = 3
                return try mtp.submit(
                    CBv2Request(
                        id: CBv2RequestID(1350), promptTokens: prompts[0],
                        sampling: .init(temperature: 0), maxTokens: maxTokens[0]))
            }
            try await waitUntilSuspended(mtp, at: 3)
            let second = try loop.onEngineQueueSync {
                defer { loop.suspendStepExecutionAtCountForTesting = nil }
                return try mtp.submit(
                    CBv2Request(
                        id: CBv2RequestID(1351), promptTokens: prompts[1],
                        sampling: .init(temperature: 0), maxTokens: maxTokens[1]))
            }
            let results = [await cbv2SchedCollect(first), await cbv2SchedCollect(second)]
            let metrics = try #require(mtp.mtpMetricsSnapshot())
            let chained = mtp.chainedStepCount
            await mtp.shutdown()

            #expect(results.map(\.tokens) == expected)
            #expect(metrics.rounds > 0)
            #expect(drafter.released == drafter.created)
            #expect(ordinary ? chained > 0 : chained == 0)
            // Fixture hidden is the position count, so a carry for the token
            // at index s has hidden s and the step that inputs it has s + 1.
            // After the prompt chunk, the first row's history holds the
            // pending verify carry exactly once, then the steps that decoded
            // beside the joining row from that same token. Round commits go
            // through `finalizeRound`, which the fixture does not record, so
            // later entries may skip positions but never repeat or reorder.
            let sequence = prompts[0] + results[0].tokens
            let history = try #require(
                drafter.observedHistories.first { $0.tokens.starts(with: prompts[0]) })
            let promptLength = prompts[0].count
            #expect(history.hidden.first == promptLength)
            #expect(history.hidden.count == history.tokens.count - promptLength + 1)
            guard history.hidden.count >= 3 else {
                Issue.record("history too short: \(history.hidden)")
                continue
            }
            let carry = history.hidden[1]
            #expect(carry > promptLength)
            #expect(history.tokens[promptLength] == sequence[carry])
            #expect(
                zip(history.hidden.dropFirst(), history.hidden.dropFirst(2)).allSatisfy { $0 < $1 },
                "\(history.hidden)")
            let joined = history.hidden.dropFirst(2).enumerated().prefix {
                $0.element == carry + 1 + $0.offset
            }
            #expect(joined.count >= 1, "\(history.hidden)")
            for (offset, _) in joined {
                #expect(history.tokens[promptLength + 1 + offset] == sequence[carry + offset])
            }
        }
    }

    @Test("the final prompt row seeds the first carry")
    func prefillCarrySeedsFirstRound() async throws {
        final class CarryLog: @unchecked Sendable { var offsets: [Int] = [] }
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(baseline, id: 1330, maxTokens: 12)
        await baseline.shutdown()

        for carry in [true, false] {
            let config = CBv2MTPConfig(
                enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
                fixedDraftTokens: 2, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 8, prefillCarry: carry)
            let (mtp, drafter, _) = engine(
                correctionOffset: 0, mtpConfig: config, captureWindows: true,
                verification: .rectangular, maxDraft: 2, ordinaryDecodeHistory: true)
            let log = CarryLog()
            mtp.loopForTesting.onEngineQueueSync {
                mtp.loopForTesting.mtp?.carryStoredObserverForTesting = {
                    log.offsets.append($0.kvOffset)
                }
            }
            let actual = try await run(mtp, id: 1331, maxTokens: 12)
            let metrics = try #require(mtp.mtpMetricsSnapshot())
            await mtp.shutdown()

            #expect(actual.tokens == expected.tokens)
            #expect(metrics.rounds > 0)
            // With the carry, the first round anchors at the prompt length
            // right after the first token; without it a seed step stores
            // the first carry one position later.
            #expect(log.offsets.first == (carry ? 3 : 4))
            #expect(drafter.released == drafter.created)
        }
    }

    private func checkMixedPositionProvenance(mtpEnabled: Bool) async throws {
        let config = CBv2MTPConfig(
            enabled: mtpEnabled, maxDraftTokens: 1, maxSpeculativeBatch: 1,
            fixedDraftTokens: 1, verificationMode: .serialTarget)
        let (runtime, drafter, observed) = engine(
            correctionOffset: 0, enabled: mtpEnabled, mtpConfig: config,
            qwen4Positions: true)
        let positions = CBv2PositionState(
            promptPositionIds: MLXArray(
                [
                    Int32(1000), 1001, 1002,
                    1000, 1001, 1002, 1000, 1001, 1002,
                ], [3, 1, 3]),
            decodeDeltas: [1000])
        let embedding = MLXArray([Float(4)]).reshaped([1, 1, 1])
        eval(positions.promptPositionIds, embedding)
        let media = CBv2MultimodalInput(
            spans: [CBv2ImageSpan(tokenOffset: 1, length: 1)],
            attention: .causal, positionState: positions,
            embeddings: { [embedding] })
        do {
            let streams = try runtime.loopForTesting.onEngineQueueSync {
                // Atomically admit both ready fixtures before the first step;
                // a timed sleep does not prove that the mixed route executes.
                (
                    try runtime.submit(
                        CBv2Request(
                            id: CBv2RequestID(940), promptTokens: [2, 4, 6],
                            sampling: .init(temperature: 0), maxTokens: 10)),
                    try runtime.submit(
                        CBv2Request(
                            id: CBv2RequestID(941), promptTokens: [2, 4, 6],
                            sampling: .init(temperature: 0), maxTokens: 10,
                            multimodal: media, positionState: positions))
                )
            }
            async let first = cbv2SchedCollect(streams.0)
            async let second = cbv2SchedCollect(streams.1)
            let results = await (first, second)
            await runtime.shutdown()
            #expect(results.0.tokens.count == 10)
            #expect(results.1.tokens.count == 10)
            #expect(results.0.tokens == results.1.tokens)
            #expect(!observed.batchPositionScopes.isEmpty)
            for row in observed.batchPositionScopes {
                #expect(row.positions.count == 2)
                #expect(row.explicit == row.positions.map { Optional($0 >= 1000) })
                #expect(row.hidden == mtpEnabled)
            }
            #expect(drafter.released == drafter.created)
        } catch {
            await runtime.shutdown()
            throw error
        }
    }

    @Test("mixed position provenance reaches ordinary target")
    func mixedPositionProvenanceOrdinary() async throws {
        try await checkMixedPositionProvenance(mtpEnabled: false)
    }

    @Test("mixed position provenance reaches stateful target-only forward")
    func mixedPositionProvenanceStateful() async throws {
        try await checkMixedPositionProvenance(mtpEnabled: true)
    }

    @Test("terminal seed cost is invalidated before same request id reuse")
    func terminalSeedCostDoesNotLeak() async throws {
        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
            fixedDraftTokens: 2, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: 4)
        let (mtp, _, _) = engine(
            correctionOffset: 0, mtpConfig: config,
            captureWindows: true, verification: .rectangular, maxDraft: 2)
        let first = try await run(mtp, id: 940, maxTokens: 1)
        #expect(first.finishReason == .length)
        #expect(mtp.loopForTesting.mtp?.pendingSeedCostCountForTesting == 0)
        #expect(mtp.loopForTesting.mtp?.requestStateCountForTesting == 0)

        let reused = try await run(mtp, id: 940, maxTokens: 1)
        #expect(reused.finishReason == .length)
        #expect(mtp.loopForTesting.mtp?.pendingSeedCostCountForTesting == 0)
        #expect(mtp.loopForTesting.mtp?.requestStateCountForTesting == 0)
        await mtp.shutdown()
    }

    @Test(
        "fixed depths one through five stay target-authoritative with one target window",
        arguments: [1, 2, 3, 4, 5])
    func fixedDepthRectangularParity(_ depth: Int) async throws {
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(
            baseline, id: UInt64(910 + depth), maxTokens: 16)
        await baseline.shutdown()

        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 5, maxSpeculativeBatch: 1,
            fixedDraftTokens: depth, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: 8)
        let (mtp, drafter, model) = engine(
            correctionOffset: depth.isMultiple(of: 2) ? 0 : 1,
            mtpConfig: config, captureWindows: true,
            verification: .rectangular, maxDraft: 5)
        let actual = try await run(
            mtp, id: UInt64(920 + depth), maxTokens: 16)
        let metrics = try #require(mtp.mtpMetricsSnapshot())
        #expect(actual.tokens == expected.tokens)
        #expect(metrics.rounds > 0)
        #expect(model.capturedVerifyWidths.count == metrics.rounds)
        #expect(
            model.capturedVerifyWidths.allSatisfy {
                (2 ... 1 + depth).contains($0)
            })
        #expect(model.capturedVerifyWidths.contains(1 + depth))
        if depth == 5 {
            #expect((metrics.depthSelections[5] ?? 0) > 0)
            #expect(model.capturedVerifyWidths.contains(6))
        }
        // Fixed depth without diagnostics needs only the target argmax.
        #expect(model.topTwoCalls == 0)
        #expect(
            mtp.admissionForTesting.fixedBytesPerRequest
                == 16 * (depth + 1))
        #expect(drafter.finalizedDraftWidths.allSatisfy { (0 ... depth).contains($0) })
        await mtp.shutdown()
        #expect(drafter.released == drafter.created)
    }

    @Test("fixed depth five fully accepts and reuses committed assistant state")
    func fixedDepthFiveFullAcceptanceAcrossRounds() async throws {
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(baseline, id: 975, maxTokens: 32)
        await baseline.shutdown()

        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 5, maxSpeculativeBatch: 1,
            fixedDraftTokens: 5, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: 8)
        let (mtp, drafter, model) = engine(
            correctionOffset: 0, mtpConfig: config, captureWindows: true,
            verification: .rectangular, maxDraft: 5,
            advanceHiddenPerDraft: true)
        let actual = try await run(mtp, id: 976, maxTokens: 32)
        let metrics = try #require(mtp.mtpMetricsSnapshot())
        #expect(actual.tokens == expected.tokens)
        #expect(metrics.rounds > 1)
        #expect(metrics.proposedTokens > 0)
        #expect(metrics.acceptedTokens == metrics.proposedTokens)
        #expect(metrics.perPositionAccepted.count == 5)
        #expect(metrics.perPositionAccepted[4] > 0)
        #expect((metrics.depthSelections[5] ?? 0) > 1)
        #expect(model.capturedVerifyWidths.filter { $0 == 6 }.count > 1)
        #expect(drafter.finalizedDraftWidths.contains(5))
        await mtp.shutdown()
        #expect(drafter.released == drafter.created)
    }

    @Test("only explicit compact replay avoids depth-dependent recurrent admission")
    func compactReplayAdmissionCapability() async throws {
        for depth in [1, 4] {
            let config = CBv2MTPConfig(
                enabled: true, maxDraftTokens: 4, maxSpeculativeBatch: 1,
                fixedDraftTokens: depth, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 8)
            let (captured, _, _) = engine(
                correctionOffset: 0, mtpConfig: config, captureWindows: true,
                compactReplay: false, verification: .rectangular, maxDraft: 4)
            let (compact, _, _) = engine(
                correctionOffset: 0, mtpConfig: config, captureWindows: true,
                compactReplay: true, verification: .rectangular, maxDraft: 4)

            #expect(
                captured.admissionForTesting.fixedBytesPerRequest
                    == 16 * (depth + 1))
            #expect(
                compact.admissionForTesting.fixedBytesPerRequest
                    == (depth >= 2 ? 32 : 24))
            await captured.shutdown()
            await compact.shutdown()
        }

        let serialConfig = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 4, maxSpeculativeBatch: 1,
            fixedDraftTokens: 4, verificationMode: .serialTarget,
            maxAutomaticRectangularTokens: 8)
        let (serial, _, _) = engine(
            correctionOffset: 0, mtpConfig: serialConfig, captureWindows: true,
            compactReplay: true, verification: .serialTarget, maxDraft: 4)
        #expect(
            serial.admissionForTesting.fixedBytesPerRequest == 48,
            "serial verification retains six recurrent generations at k=4")
        await serial.shutdown()
    }

    @Test("capture-verify without the captured seam clamps to target-only")
    func captureVerifyClampsWithoutSeam() async throws {
        // A positive-depth recurrent round must never fall back to serial
        // target columns after draft construction. Missing captured-window
        // support is resolved before planning and owns no assistant state.
        let (engine, drafter, _) = engine(
            correctionOffset: 0, captureWindows: false, verification: .rectangular)
        let driver = try #require(engine.loopForTesting.mtp)
        #expect(driver.config.verificationMode == .rectangular)
        #expect(driver.config.maxDraftTokens == 0)
        #expect(driver.config.fixedDraftTokens == 0)
        #expect(engine.admissionForTesting.auxiliaryBytesPerToken == 0)
        let result = try await run(engine, id: 601)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()
        #expect(result.finishReason == .length)
        #expect(metrics.serialVerificationRounds == 0)
        #expect(metrics.rectangularVerificationRounds == 0)
        #expect(drafter.created == 0)
    }

    @Test("uncertified cache provider clamps captured Qwen to target-only")
    func captureVerifyClampsWithoutCacheCertification() async throws {
        final class UncertifiedCacheProvider: CBv2LayerCacheProvider {
            let bank: CBv2LayerCacheBank

            init(layerKinds: [CBv2LayerKind]) {
                bank = CBv2LayerCacheBank(layerKinds: layerKinds)
            }

            func layerCaches(
                rowStates: [[CBv2SequenceKV?]]
            ) -> [CBv2AttendingLayerCache] {
                bank.layerCaches(rowStates: rowStates)
            }
        }

        let model = QwenMTPFixtureModel(captureWindows: true)
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0,
            verification: .rectangular, maxDraft: 4)
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        ]
        let engine = EngineV2(
            model: model, layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(
                config: .init(bytesCapacity: 1 << 20, kvDType: .float32)),
            cacheProvider: UncertifiedCacheProvider(layerKinds: kinds),
            sampler: CBv2GreedySampler(),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: drafter,
            mtpConfig: .init(
                enabled: true, maxDraftTokens: 4, fixedDraftTokens: 4,
                verificationMode: .rectangular))
        let driver = try #require(engine.loopForTesting.mtp)
        #expect(driver.config.maxDraftTokens == 0)
        #expect(driver.config.fixedDraftTokens == 0)
        #expect(engine.admissionForTesting.auxiliaryBytesPerToken == 0)
        let result = try await run(engine, id: 602)
        #expect(result.finishReason == .length)
        #expect(drafter.created == 0)
        await engine.shutdown()
    }

    @Test("persistent-history planner fallback is a replacement seed")
    func persistentHistoryPlannerFallbackPreservesCarryPipeline() throws {
        let model = QwenMTPFixtureModel(captureWindows: true, compactReplay: true)
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0,
            verification: .rectangular, targetPrefix: true, maxDraft: 2)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: .init(
                    enabled: true, maxDraftTokens: 2,
                    maxSpeculativeBatch: 1, fixedDraftTokens: 2,
                    verificationMode: .rectangular)))
        #expect(driver.tracksPersistentHistory)

        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        ]
        let scheduler = SchedulerV2(
            config: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: 2,
                prefillChunkSize: 2, maxWaiting: 1))
        var request = CBv2SchedFixtures.request(prompt: [1, 2], maxTokens: 8)
        request.sampling.temperature = 0
        try scheduler.enqueue(request)
        CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
        #expect(scheduler.record(for: request.id)?.isDecodeReady == true)

        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let loop = EngineLoopV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2GreedySampler(),
            detokenizerFactory: CBv2NullDetokenizerFactory(),
            scheduler: scheduler, capacity: nil, mtp: driver,
            config: CBv2EngineLoopConfig(),
            gauges: CBv2EngineGauges(kvBytesCapacity: backend.bytesCapacity))

        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        scheduler.speculationPlanner = { rec in
            driver.markRound(rec.id, k: 2)
            return 2
        }
        let plan = scheduler.plan()
        #expect(plan.assignments.map(\.numTokens) == [1])
        #expect(plan.speculationFallbacks[request.id] == .tokenBudget)

        let executed = try loop.executeMTPRound(plan)
        let step = try #require(executed)
        #expect(step.mtpRound?.seedRows.map(\.id) == [request.id])
        #expect(step.mtpRound?.verify == nil)
        let metrics = driver.metricsSnapshot()
        #expect(metrics.skippedRows["token_budget"] == 1)
        #expect(metrics.controllerFallbacks["step_reservation_race"] == nil)

        let host = try #require(step.sampledTokens).asArray(Int32.self)
        #expect(host.count == 1)
        for evaluation in step.recurrentEvaluations.values {
            try evaluation.commit()
        }
        scheduler.recordSampled(id: request.id, token: Int(host[0]))
        loop.finalizeMTPRound(step)

        let advanced = try #require(scheduler.record(for: request.id))
        #expect(driver.hasValidCarry(for: advanced))
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        #expect(loop.mtpPlanSpeculation(for: advanced) == 2)
        #expect(driver.roundMark(for: request.id) == 2)
        #expect(!driver.isSeedMarked(request.id))
    }

    @Test("adaptive cost discards one cold head sample then recovers or rejects")
    func adaptiveColdCostRecovery() throws {
        func driver() throws -> CBv2MTPRoundDriver {
            let model = QwenMTPFixtureModel(captureWindows: true)
            let drafter = QwenMTPFixtureDrafter(
                target: model, correctionOffset: 0,
                verification: .rectangular, maxDraft: 4)
            return try #require(
                CBv2MTPRoundDriver.build(
                    model: model, drafter: drafter,
                    config: .init(
                        enabled: true, maxDraftTokens: 4,
                        fixedDraftTokens: nil,
                        verificationMode: .rectangular)))
        }

        func record(
            _ driver: CBv2MTPRoundDriver, depth: Int, nanos: UInt64
        ) {
            driver.recordStepCost(
                .init(
                    decision: .init(
                        depth: depth, decodeRowBucket: 1,
                        reason: depth == 0 ? "warmup_baseline" : "explore_cost",
                        isExploration: true),
                    actualDepth: depth, costEligible: true,
                    chained: false, seedOnly: false),
                wallTimeNanos: nanos,
                finalizedPlainWork: depth == 0,
                finalizedSeedIDs: [],
                finalizedVerification: depth > 0,
                claimedSeedCostNanos: 0)
        }

        let recovered = try driver()
        record(recovered, depth: 0, nanos: 100)
        recovered.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        #expect(recovered.planDecision.isExploration)
        #expect(!recovered.shouldApplyMarginalPolicyToPlan)

        record(recovered, depth: 1, nanos: 10_000)
        #expect(
            recovered.metricsSnapshot().costInputs.allSatisfy {
                $0.depth != 1
            })
        recovered.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        #expect(recovered.planDecision.depth == 1)
        #expect(recovered.planDecision.isExploration)
        #expect(!recovered.shouldApplyMarginalPolicyToPlan)

        record(recovered, depth: 1, nanos: 120)
        let recoveredCost = try #require(
            recovered.metricsSnapshot().costInputs.first { $0.depth == 1 })
        #expect(recoveredCost.samples == 1)
        #expect(recoveredCost.ewmaWallTimeNanos == 120)
        #expect(
            recovered.marginalDepth(
                for: CBv2RequestID(950), offeredDepth: 4,
                remainingTokens: 5, verificationLimit: 4,
                decodeRowBucket: 1) > 0)

        let expensive = try driver()
        record(expensive, depth: 0, nanos: 100)
        record(expensive, depth: 1, nanos: 50_000)
        record(expensive, depth: 1, nanos: 10_000)
        #expect(
            expensive.marginalDepth(
                for: CBv2RequestID(951), offeredDepth: 4,
                remainingTokens: 5, verificationLimit: 4,
                decodeRowBucket: 1) == 0)
    }

    @Test("adaptive captured-window depth supports the k equals zero through five contract")
    func adaptiveCapturedWindowDepthRange() async throws {
        // A stateful recurrent drafter may chain up to five proposals. The
        // engine's rectangular plan clamps the shared shape to this bound
        // even when the caller and drafter offer more.
        let model = QwenMTPFixtureModel(captureWindows: true)
        let drafter = QwenMTPFixtureDrafter(
            target: model, correctionOffset: 0,
            verification: .rectangular, maxDraft: 5)
        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 7, maxSpeculativeBatch: 8,
            fixedDraftTokens: nil, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: 64)
        let driver = try #require(
            CBv2MTPRoundDriver.build(model: model, drafter: drafter, config: config))
        #expect(driver.config.verificationMode == .rectangular)
        #expect(driver.config.maxDraftTokens == 5)
        #expect(driver.config.fixedDraftTokens == nil)

        // Control: an UNCLAMPED controller under this exact pressure (flat
        // cost curve, perfect acceptance) genuinely prefers k > 1 — the
        // scenario the clamp defends against is real, not hypothetical.
        let unclamped = CBv2MTPDepthController(
            maxDepth: config.maxDraftTokens, fixedDepth: config.fixedDraftTokens)
        for depth in 0 ... 5 {
            unclamped.observeCost(
                decodeRowBucket: 1, depth: depth,
                wallTimeNanos: UInt64(100_000_000 + depth * 1_000_000))
        }
        for _ in 0 ..< 20 {
            unclamped.observeAcceptance(decodeRowBucket: 1, drafted: 5, accepted: 5)
        }
        #expect(unclamped.select(plannedDecodeRows: 1, canSpeculate: true).depth > 1)

        // The driver's request-stateful controller is built after the cap:
        // every warmup, exploration, and marginal offer stays in 0...5.
        for _ in 0 ..< 20 {
            driver.recordStepAcceptance(
                drafted: 5, accepted: 5, observedDrafts: 5, decodeRowBucket: 1)
        }
        for _ in 0 ..< 32 {
            driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
            #expect((0 ... 5).contains(driver.planDecision.depth))
        }

        // End-to-end: adaptive capture-verify reaches completion with one
        // rectangular target window per positive-depth round.
        let (engine, adaptiveDrafter, adaptiveModel) = engine(
            correctionOffset: 0, mtpConfig: config,
            captureWindows: true, verification: .rectangular, maxDraft: 5)
        let result = try await run(engine, id: 650, maxTokens: 20)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        #expect(engine.admissionForTesting.fixedBytesPerRequest == 96)
        await engine.shutdown()
        #expect(result.finishReason == .length)
        #expect(metrics.rounds > 0)
        #expect(metrics.rectangularVerificationRounds > 0)
        #expect(metrics.depthSelections.keys.allSatisfy { (0 ... 5).contains($0) })
        #expect((metrics.depthSelections[0] ?? 0) > 0)
        #expect(adaptiveDrafter.observedWidths.contains(3))
        #expect(adaptiveModel.topTwoCalls > metrics.rounds)
        #expect(adaptiveDrafter.observedWidths.contains(1))
    }

    // MARK: - target-prefix acceptance (temperature > 0)

    @Test("target-prefix keeps MTP-on output token-identical to MTP-off")
    func targetPrefixExactness() async throws {
        // Spread logits give a genuine multi-candidate distribution; the
        // fixture computes them from exact integers, so MTP-off and MTP-on
        // see bitwise-identical logits at equal (token, state) positions.
        // With per-request seeds, target-prefix pre-sampling must reproduce
        // the ordinary keyed draws exactly — greedy AND temp 0.7.
        let samplings: [CBv2SamplingParams] = [
            .init(temperature: 0, seed: 42),
            .init(temperature: 0.7, topP: 0.9, topK: 8, seed: 42),
        ]
        for (index, sampling) in samplings.enumerated() {
            let (baseline, _, _) = engine(
                correctionOffset: 0, enabled: false, spreadLogits: true,
                sampler: CBv2DefaultSampler(fallbackSeed: 1717))
            let expected = try await run(
                baseline, id: UInt64(700 + index), sampling: sampling)
            await baseline.shutdown()

            let (mtp, _, _) = engine(
                correctionOffset: 0, captureWindows: true, spreadLogits: true,
                verification: .rectangular, targetPrefix: true,
                sampler: CBv2DefaultSampler(fallbackSeed: 1717))
            // Same request id as the baseline: the keyed RNG stream is a
            // function of (seed, requestID, per-request step). Separate
            // engines, so the reuse is legal.
            let actual = try await run(
                mtp, id: UInt64(700 + index), sampling: sampling)
            let metrics = try #require(mtp.mtpMetricsSnapshot())
            await mtp.shutdown()

            #expect(actual.tokens == expected.tokens, "sampling \(sampling.temperature)")
            // Eligibility admitted the row (greedy always; temp 0.7 through
            // the lifted gate) and rounds actually ran.
            #expect(metrics.rounds > 0, "sampling \(sampling.temperature)")
        }
    }

    @Test("temperature gate stays without sampler target-prefix support")
    func temperatureGateWithoutSamplerSupport() async throws {
        // Drafter opted in, but CBv2GreedySampler cannot pre-sample verify
        // positions — non-greedy rows must remain ineligible (no rounds).
        let (engine, _, _) = engine(
            correctionOffset: 0, captureWindows: true, spreadLogits: true,
            verification: .rectangular, targetPrefix: true)
        let result = try await run(
            engine, id: 720, sampling: .init(temperature: 0.7, seed: 9))
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()
        #expect(result.finishReason == .length)
        #expect(metrics.rounds == 0)
        #expect(metrics.draftedTokens == 0)
    }
    // MARK: - Draft-head shortlist (draft trim)

    @Test("verify rounds thread coverage-gated shortlists into the next carry")
    func shortlistPlumbing() async throws {
        // One-hot ±10 fixture logits concentrate essentially all probability
        // mass on the argmax, so every verify position clears the coverage
        // gate. The first round's carry comes from a SEED step (no verify
        // shortlist); every chained round after it must receive the target
        // top-K ids captured at the carry position — which by construction
        // contain the very token the target committed there (the next
        // round's seed). Output tokens must be untouched by the plumbing.
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await run(baseline, id: 801)
        await baseline.shutdown()

        let (mtp, drafter, _) = engine(
            correctionOffset: 0, captureWindows: true, verification: .rectangular)
        drafter.shortlistSize = 8
        let actual = try await run(mtp, id: 801)
        let metrics = try #require(mtp.mtpMetricsSnapshot())
        await mtp.shutdown()

        #expect(actual.tokens == expected.tokens)
        #expect(metrics.rectangularVerificationRounds > 0)
        #expect(drafter.shortlists.count == drafter.seeds.count)
        #expect(drafter.shortlists.count > 2)
        #expect(drafter.shortlists[0] == nil)
        for round in 1 ..< drafter.shortlists.count {
            let shortlist = try #require(drafter.shortlists[round])
            #expect(shortlist.count == 8, "round \(round)")
            // Correct column: the carry position's argmax IS this round's
            // seed token. A wrong column would only contain it by tie luck.
            #expect(shortlist.contains(drafter.seeds[round]), "round \(round)")
        }
    }

    @Test("shortlists stay off for drafters that do not opt in")
    func shortlistRequiresOptIn() async throws {
        let (mtp, drafter, _) = engine(
            correctionOffset: 0, captureWindows: true, verification: .rectangular)
        _ = try await run(mtp, id: 802)
        let metrics = try #require(mtp.mtpMetricsSnapshot())
        await mtp.shutdown()
        #expect(metrics.rectangularVerificationRounds > 0)
        #expect(drafter.shortlists.allSatisfy { $0 == nil })
    }

    @Test("shortlist coverage math: ids and parts-per-million mass")
    func shortlistCoverageMath() throws {
        // Column 0: one dominant logit — top-2 mass ≈ (e^10 + 1) / (e^10 + 7)
        // ≈ 0.999728 ⇒ clears the 0.90 gate. Column 1: flat — top-2 mass is
        // exactly 2/8 = 0.25 ⇒ must fall back to the full head.
        var values = [Float](repeating: 0, count: 8)
        values[5] = 10
        let logits = concatenated(
            [
                MLXArray(values).reshaped([1, 1, 8]),
                MLXArray.zeros([1, 1, 8]),
            ], axis: 1)
        let shortlist = try #require(
            EngineLoopV2.mtpDraftShortlist(logits: logits, size: 2))
        #expect(shortlist.ids.shape == [1, 2, 2])
        #expect(shortlist.massScaled.shape == [1, 2])
        let ids = shortlist.ids.asArray(Int32.self)
        #expect(ids[0 ..< 2].contains(5))
        let mass = shortlist.massScaled.asArray(Int32.self)
        #expect(mass[0] >= EngineLoopV2.mtpShortlistMassThresholdPPM)
        #expect(abs(Int(mass[0]) - 999_728) < 200)
        #expect(mass[1] < EngineLoopV2.mtpShortlistMassThresholdPPM)
        #expect(abs(Int(mass[1]) - 250_000) < 200)

        // A shortlist as wide as the vocabulary is refused (no byte win).
        #expect(EngineLoopV2.mtpDraftShortlist(logits: logits, size: 8) == nil)
        #expect(EngineLoopV2.mtpDraftShortlist(logits: logits, size: 0) == nil)
    }
    @Test(
        "actual MTP diagnostic separates rejected history without another target forward",
        arguments: [CBv2MTPVerificationMode.rectangular, .serialTarget])
    func boundedActualMTPDiagnostic(_ mode: CBv2MTPVerificationMode) async throws {
        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 3, maxSpeculativeBatch: 1,
            fixedDraftTokens: 3, verificationMode: mode, maxAutomaticRectangularTokens: 8)
        let (control, _, controlModel) = engine(
            correctionOffset: 1, mtpConfig: config, captureWindows: true,
            verification: mode, maxDraft: 3)
        let expected = try await run(control, id: 881, maxTokens: 12)
        let controlMetrics = try #require(control.mtpMetricsSnapshot())
        await control.shutdown()
        let (observed, drafter, observedModel) = engine(
            correctionOffset: 1, mtpConfig: config, captureWindows: true,
            verification: mode, maxDraft: 3)
        try observed.configureLogitDiagnostic(
            .init(
                requestID: 881, outputIndex: 3, candidateIDs: [1, 2]))
        let actual = try await run(observed, id: 881, maxTokens: 12)
        let snapshot = try #require(try observed.takeLogitDiagnosticSnapshot())
        let metrics = try #require(observed.mtpMetricsSnapshot())
        #expect(actual.tokens == expected.tokens)
        #expect(metrics.rounds == controlMetrics.rounds)
        #expect(observedModel.capturedVerifyWidths == controlModel.capturedVerifyWidths)
        #expect(observedModel.hiddenPositionIDs == controlModel.hiddenPositionIDs)
        if mode == .rectangular {
            withKnownIssue(
                "Rectangular Qwen MTP tracing adds top-two reductions; 0.11.1",
                isIntermittent: false
            ) {
                #expect(
                    observedModel.topTwoCalls == controlModel.topTwoCalls,
                    "rectangular trace must reuse existing policy reductions")
            }
        }
        #expect(snapshot.omittedRecords == 0)
        try withKnownIssue(
            "Rectangular Qwen MTP omits rejected and confirmed logit records; 0.11.1",
            isIntermittent: false
        ) {
            #expect(snapshot.records.contains { $0.outcome == "speculative_suffix" })
            let confirmed = try #require(snapshot.records.first { $0.outcome == "confirmed" })
            #expect(confirmed.outputIndex == 3)
            #expect(confirmed.targetToken == actual.tokens[3])
            #expect(confirmed.argMaxID == actual.tokens[3])
            #expect(confirmed.topTwoIDs[0] == actual.tokens[3])
            #expect(confirmed.seedToken == actual.tokens[confirmed.outputBase - 1])
            #expect(confirmed.cacheOffset == 3 + confirmed.outputBase - 1)
            #expect(
                confirmed.phase == (mode == .rectangular ? "rectangular_verify" : "serial_verify"))
        } when: {
            mode == .rectangular
        } matching: { _ in
            snapshot.records.isEmpty
        }
        #expect(try observed.takeLogitDiagnosticSnapshot()?.records.isEmpty == true)
        try observed.configureLogitDiagnostic(nil)
        #expect(try observed.takeLogitDiagnosticSnapshot() == nil)
        await observed.shutdown()
        #expect(drafter.released == drafter.created)
    }

    @Test("mixed carry rows: a joining row seeds beside an incumbent's round")
    func mixedCarryRowsSeedBesideIncumbentRound() async throws {
        let prompts = [[2, 4, 6], [1, 3, 5, 7, 9]]
        let maxTokens = [24, 6]
        var expected: [[Int]] = []
        for (index, prompt) in prompts.enumerated() {
            let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
            expected.append(
                await cbv2SchedCollect(
                    try baseline.submit(
                        CBv2Request(
                            id: CBv2RequestID(UInt64(1360 + index)), promptTokens: prompt,
                            sampling: .init(temperature: 0), maxTokens: maxTokens[index]))
                ).tokens)
            await baseline.shutdown()
        }

        var offSyncSeeds = 0
        for mixed in [false, true] {
            let config = CBv2MTPConfig(
                enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 2,
                fixedDraftTokens: 2, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 8, ordinaryDecodeHistory: false,
                prefillCarry: false)
            var loopConfig = CBv2EngineLoopConfig()
            loopConfig.mtpMixedCarryRounds = mixed
            let (mtp, drafter, _) = engine(
                correctionOffset: 0, mtpConfig: config, captureWindows: true,
                verification: .rectangular, maxDraft: 2,
                speculativeBatch: 2, loopConfig: loopConfig)
            let loop = mtp.loopForTesting
            let first = try loop.onEngineQueueSync {
                loop.suspendStepExecutionAtCountForTesting = 3
                return try mtp.submit(
                    CBv2Request(
                        id: CBv2RequestID(1360), promptTokens: prompts[0],
                        sampling: .init(temperature: 0), maxTokens: maxTokens[0]))
            }
            try await waitUntilSuspended(mtp, at: 3)
            let second = try loop.onEngineQueueSync {
                defer { loop.suspendStepExecutionAtCountForTesting = nil }
                return try mtp.submit(
                    CBv2Request(
                        id: CBv2RequestID(1361), promptTokens: prompts[1],
                        sampling: .init(temperature: 0), maxTokens: maxTokens[1]))
            }
            let results = [await cbv2SchedCollect(first), await cbv2SchedCollect(second)]
            let metrics = try #require(mtp.mtpMetricsSnapshot())
            await mtp.shutdown()

            #expect(results.map(\.tokens) == expected)
            #expect(metrics.rounds > 0)
            #expect(metrics.seedSteps > 0)
            #expect(drafter.released == drafter.created)
            let syncSeeds = metrics.controllerFallbacks["synchronized_seed"] ?? 0
            if mixed {
                #expect(metrics.mixedCarryCohortPlans >= 1)
                #expect(syncSeeds < offSyncSeeds)
            } else {
                #expect(metrics.mixedCarryCohortPlans == 0)
                #expect(syncSeeds >= 1)
                offSyncSeeds = syncSeeds
            }
        }
    }

    @Test("mixed carry switch keeps all-missing plans on the parent synchronized seed")
    func mixedCarrySwitchKeepsAllMissingSeedPlan() async throws {
        let requests = [
            CBv2Request(
                id: CBv2RequestID(1370), promptTokens: [2, 4, 6],
                sampling: .init(temperature: 0), maxTokens: 12),
            CBv2Request(
                id: CBv2RequestID(1371), promptTokens: [1, 3, 5, 7, 9],
                sampling: .init(temperature: 0), maxTokens: 6),
        ]
        let (baseline, _, _) = engine(correctionOffset: 0, enabled: false)
        let expected = try await runTogether(baseline, requests).map(\.tokens)
        await baseline.shutdown()

        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 2,
            fixedDraftTokens: 2, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: 8, ordinaryDecodeHistory: false,
            prefillCarry: false)
        var loopConfig = CBv2EngineLoopConfig()
        loopConfig.mtpMixedCarryRounds = true
        let (mtp, drafter, _) = engine(
            correctionOffset: 0, mtpConfig: config, captureWindows: true,
            verification: .rectangular, maxDraft: 2,
            speculativeBatch: 2, loopConfig: loopConfig)
        let actual = try await runTogether(mtp, requests).map(\.tokens)
        let metrics = try #require(mtp.mtpMetricsSnapshot())
        await mtp.shutdown()

        #expect(actual == expected)
        #expect(metrics.mixedCarryCohortPlans == 0)
        #expect((metrics.controllerFallbacks["synchronized_seed"] ?? 0) >= 1)
        #expect(drafter.released == drafter.created)
    }

}
