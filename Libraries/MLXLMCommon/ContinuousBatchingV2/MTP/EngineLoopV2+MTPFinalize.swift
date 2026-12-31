// EngineLoopV2+MTPFinalize.swift
//
// Finalize-time target-authoritative acceptance, streaming, and KV rollback.

import Cmlx
import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

extension EngineLoopV2 {
    static let deferRecurrentDropEnabled: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_INKLING2_DEFER_RECURRENT_DROP", default: false)

    /// Runs before ordinary token finalization and any deferred request frees.
    /// Sample-token readback alone need not fence independent assistant roots
    /// submitted later. Only explicitly opted-in drafters pay this extra fence.
    func finishStatefulMTPEvaluation(_ step: CBv2InFlightStep) {
        guard let mtp, let round = step.mtpRound,
            let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
            stateful.requiresCommittedObservationFence
        else { return }
        let observations = round.committedObservationRows.map { ($0.id, $0.assistantState) }
        let verifying = (round.verify?.rows ?? []).compactMap { row in
            row.assistantState.map { (row.id, $0) }
        }
        var seen = Set<ObjectIdentifier>()
        for (id, state) in observations + verifying {
            guard seen.insert(ObjectIdentifier(state)).inserted else { continue }
            var requiredCompletionFinished = false
            var requiredFailureReason: CBv2NativeShutdownFault.Reason = .nativeWorkFailed
            do {
                let roots = stateful.evaluationTargets(for: state)
                if let handle = retainNativeWork(roots, owners: [state]) {
                    step.nativeRootIDs.append(handle)
                }
                try requireNativeWork()
                if !roots.isEmpty {
                    try withError { error in
                        eval(roots)
                        try error.check()
                    }
                    CBv2CoreInstrumentation.recordHostSync()
                }
                if nativeShutdownState != nil {
                    try requireNativeWork()
                    guard let split = stateful as? any CBv2NativeMTPCompletionSplitting else {
                        throw CBv2NativeShutdownError.unsupportedConsumer
                    }
                    // The exact same existing assistant construction fence.
                    // Never hold the first-winner lock while synchronizing.
                    requiredFailureReason = .capturedFenceFailed
                    try nativeRequiredAssistantFenceForTesting?(state)
                    try split.fenceRequestStateForNativeCompletion(state)
                    requiredCompletionFinished = true
                    nativeShutdownState?.afterAssistantFenceForTesting?(state)
                    guard
                        try nativeCommitThrowing({
                            try split.commitRequestStateNativeCompletion(state)
                        })
                    else { return }
                } else {
                    try stateful.requestStateDidFinishEvaluation(state)
                }
            } catch {
                if let tracking = nativeShutdownState {
                    guard tracking.mayExecute else { return }
                    guard requiredCompletionFinished else {
                        // A failed REQUIRED eval/fence cannot be rehabilitated
                        // by a later successful general cleanup fence. Preserve
                        // the original failure and every real owner permanently.
                        failNativeCompletion(requiredFailureReason)
                        return
                    }
                    // Only post-completion metadata/measurement refusal reaches
                    // the existing drained error-cleanup path below.
                    do { try tracking.fenceCapturedStreams() } catch {
                        failNativeCompletion(.capturedFenceFailed)
                        return
                    }
                    guard tracking.beginCommit() else { return }
                }
                defer { nativeShutdownState?.endCommit() }
                // A recoverable graph/ownership failure must not return capacity
                // while earlier submitted work can still reference the state.
                if nativeShutdownState == nil {
                    Stream.gpu.synchronize()
                    Stream.cpu.synchronize()
                }
                step.discard.insert(id)
                finishRequest(id, reason: .error("assistant evaluation ownership: \(error)"))
            }
        }
    }

    /// Minimum target top-K probability mass (parts-per-million) at the
    /// carry position before the next draft may score only the shortlist
    /// rows. Below this the shortlist would too often miss the token the
    /// target actually produces next, costing acceptance for no byte win —
    /// the round simply reads the full head instead. 0.90 keeps greedy
    /// production traffic (mass typically ≥0.99 at K=256) shortlisted while
    /// flat/uncertain positions fall back.
    static let mtpShortlistMassThresholdPPM: Int32 = 900_000

    /// Returns once `array`'s producing work has finished (non-blocking
    /// availability checks with a yield between them), or after 50 ms; the
    /// caller's read then completes (or waits) as before.
    static func pollUntilAvailable(_ array: MLXArray) {
        var available = false
        let deadline = DispatchTime.now().uptimeNanoseconds &+ 50_000_000
        while true {
            _mlx_array_is_available(&available, array.ctx)
            if available || DispatchTime.now().uptimeNanoseconds > deadline { return }
            sched_yield()
        }
    }

    /// Committed drafts of a winning sibling branch: the chain prefix before
    /// the fork (`siblingAt - 1` drafts), then the sibling in slot `k - 1`.
    private static func siblingDraftSlice(
        _ draftIDs: MLXArray, row: Int, siblingAt: Int, k: Int
    ) -> MLXArray {
        let sibling = draftIDs[row ..< (row + 1), (k - 1) ..< k]
        guard siblingAt > 1 else { return sibling }
        return concatenated(
            [draftIDs[row ..< (row + 1), 0 ..< (siblingAt - 1)], sibling], axis: 1)
    }

    private static func mtpCanSkipEagerCompositionStale(
        mtp: CBv2MTPRoundDriver, backend: CBv2KVBackend
    ) -> Bool {
        // Inkling 2 (`CBv2MTPBatchedBlockDrafter` on `PagedKVBackend`) derives
        // query positions directly from each row's host `absoluteOffset` (never
        // `cache.positionOffsets`), so a rejection rollback with unchanged row
        // membership does not require 48x `setRows` + `positionOffsets` rebuilds.
        mtp.drafter is any CBv2MTPBatchedBlockDrafter && backend is PagedKVBackend
    }

    /// `DARKBLOOM_INKLING2_MTP_PREBUILD=1` defers non-blocking depth-controller
    /// accounting on the fast single-stream round (default OFF).
    static let mtpPrebuildEnabled: Bool = {
        guard mtpEarlyEmitEnabled else { return false }
        return CBv2MTPEnv.bool("DARKBLOOM_INKLING2_MTP_PREBUILD", default: false)
    }()
    private static let mtpPostVerifySpeculationFromEnvironment: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_CBV2_MTP_POST_VERIFY_SPEC", default: true)
    @TaskLocal static var mtpPostVerifySpeculationOverride: Bool? = nil
    static var mtpPostVerifySpeculationEnabled: Bool {
        mtpPostVerifySpeculationOverride ?? mtpPostVerifySpeculationFromEnvironment
    }

    static let mtpCertifiedVerifyKey = "DARKBLOOM_CBV2_MTP_CERTIFIED_VERIFY"
    private static let mtpCertifiedVerifyFromEnvironment: Bool = CBv2MTPEnv.bool(
        mtpCertifiedVerifyKey, default: true)
    @TaskLocal static var mtpCertifiedVerifyOverride: Bool? = nil
    static var mtpCertifiedVerifyEnabled: Bool {
        mtpCertifiedVerifyOverride ?? mtpCertifiedVerifyFromEnvironment
    }

    private typealias MTPPrelaunchRow = (
        id: CBv2RequestID, batchIndex: Int, seed: Int32, hidden: MLXArray,
        state: any CBv2MTPRequestState, committedDrafts: Int, remaining: Int
    )

    private func mtpTryPrelaunchNextDraft(
        driver mtp: CBv2MTPRoundDriver, verify: CBv2MTPRoundInFlight.Verify,
        rows: [MTPPrelaunchRow]
    ) -> Bool {
        let batch = rows.count
        guard CBv2MTPPostVerifyOverlap.enabled, CBv2MTPPrelaunchedDraft.enabled, batch > 0,
            batch <= mtp.config.maxSpeculativeBatch,
            let fixedBaseDepth = mtp.config.fixedDraftTokens, fixedBaseDepth > 0,
            mtp.speculativeRoundsSuppression == nil, mtp.planDepthLimitForTesting == nil,
            let blockDrafter = mtp.drafter as? any CBv2MTPBatchedBlockDrafter
        else { return false }
        let limit = mtp.maximumAutomaticDepth(plannedDecodeRows: batch)
        var nextDepth = min(fixedBaseDepth, limit)
        if mtp.usesFastAdaptiveDepth {
            nextDepth =
                batch == 1
                ? mtp.fastAdaptiveDepth(
                    singleRowID: rows[0].id, remainingTokens: rows[0].remaining,
                    offeredDepth: nextDepth, verificationLimit: limit)
                : mtp.fastAdaptiveDepth(
                    rows: rows.map { (id: $0.id, remainingTokens: $0.remaining) },
                    offeredDepth: nextDepth, verificationLimit: limit)
        }
        nextDepth =
            batch == 1
            ? min(nextDepth, rows[0].remaining - 1)
            : Self.mtpDepthWithinOutputBudget(
                offeredDepth: nextDepth, remainingTokens: rows.map(\.remaining))
        guard nextDepth > 0, batch + batch * nextDepth <= scheduler.config.maxBatchedTokensPerStep
        else { return false }
        for row in rows {
            let b = row.batchIndex
            let n = row.committedDrafts
            blockDrafter.finalizeRound(
                requestState: row.state, confirmedInputTokens: 1 + n,
                committedDraftTokens: verify.draftIDs[b ..< (b + 1), 0 ..< n],
                committedTargetHidden: verify.lastHidden[b ..< (b + 1), 0 ..< n, 0...])
        }
        let seedTokens = batch == 1 ? [rows[0].seed] : rows.map(\.seed)
        let seedCol = MLXArray(seedTokens, [batch, 1])
        let seeds: [MLXArray] =
            batch == 1 ? [seedCol] : (0 ..< batch).map { seedCol[$0 ..< ($0 + 1), 0...] }
        let hiddens = batch == 1 ? [rows[0].hidden] : rows.map(\.hidden)
        let states: [any CBv2MTPRequestState] = batch == 1 ? [rows[0].state] : rows.map(\.state)
        let (ids, evalTargets): (MLXArray, [MLXArray]) = withSpeculativeCommandBuffers {
            let ids = blockDrafter.draftBlock(
                tokens: seeds, hidden: hiddens, requestStates: states, depth: nextDepth)
            var targets: [MLXArray] = [ids]
            for st in states { targets.append(contentsOf: blockDrafter.evaluationTargets(for: st)) }
            asyncEval(targets)
            return (ids, targets)
        }
        let draftIDs =
            (ids.ndim == 2 && ids.dim(0) == batch && ids.dim(1) == nextDepth)
            ? ids : stacked((0 ..< nextDepth).map { ids[0..., $0] }, axis: 1)
        let draftColumns = (0 ..< nextDepth).map { draftIDs[0..., $0 ..< ($0 + 1)] }
        mtp.storePrelaunchedDraft(
            CBv2MTPPrelaunchedDraft(
                rowIDs: batch == 1 ? [rows[0].id] : rows.map(\.id),
                seedTokens: seedTokens, k: nextDepth,
                draftIDs: draftIDs, draftColumns: draftColumns, evalTargets: evalTargets))
        return true
    }

    /// Runs at the step's existing host-sync boundary after ordinary sampled
    /// rows finalize and before deferred KV releases.
    /// Returns `true` when non-critical post-finalize bookkeeping was deferred
    /// into `pendingMTPPostFinalize` (for an active single-stream continuing
    /// MTP round), letting `finalize` return immediately so the next round's
    /// `draftBlock` submits with minimal exposed GPU idle time.
    @discardableResult
    func finalizeMTPRound(
        _ step: CBv2InFlightStep, allowDeferPostFinalize: Bool = false
    ) -> Bool {
        guard let mtp, let round = step.mtpRound else { return false }
        var deferredPostFinalize = false
        // Assistant history and carries keep views of these arrays after this
        // finished step; they need not keep its Metal event.
        defer {
            if !deferredPostFinalize {
                releaseMTPHistoryEvents(
                    round.committedObservationArrays + [round.seedHidden].compactMap { $0 }
                        + (round.verify.map { [$0.draftIDs, $0.lastHidden] } ?? []))
            }
        }
        // Write only after releasing the native commit gate, never on a partial return.
        var activationLine: String?
        defer {
            if let activationLine {
                try? FileHandle.standardError.write(contentsOf: Data(activationLine.utf8))
            }
        }
        var nativeCommitHeld = false
        if let tracking = nativeShutdownState {
            guard tracking.beginCommit() else { return false }
            nativeCommitHeld = true
        }
        defer { if nativeCommitHeld { nativeShutdownState?.endCommit() } }

        // Plain prompt/decode observations may own request-state arrays that
        // the just-fenced target graph referenced. Restore or release them
        // only now, never at cancellation time while evaluation is live.
        // A drafter that opts in (`compactsStepObservedHistory`) rewrites
        // their queued history as ordinary-decode history does: these rows'
        // views keep this step's shared decode buffer alive, and a row that
        // never drafts (a protected span beside drafting rows) queues one a
        // step until it does.
        let observationDrafter = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
        let compactsObservations = observationDrafter?.compactsStepObservedHistory == true
        var maintenance: [MLXArray] = []
        var maintained = Set<ObjectIdentifier>()
        for observation in round.committedObservationRows {
            if step.discard.contains(observation.id)
                || scheduler.record(for: observation.id) == nil
            {
                round.deferredAssistantReleases.append(
                    observation.assistantState)
            } else {
                mtp.restoreAssistantState(
                    observation.assistantState, for: observation.id)
                if compactsObservations, let observationDrafter,
                    maintained.insert(ObjectIdentifier(observation.assistantState)).inserted
                {
                    maintenance.append(
                        contentsOf: observationDrafter.historyMaintenanceTargets(
                            requestState: observation.assistantState))
                }
            }
        }
        // Inputs are this and earlier finished steps' arrays: a copy submitted
        // without waiting and without splitting any step's graph.
        if !maintenance.isEmpty {
            let start = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
            asyncEval(maintenance)
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.step.history.maintenance",
                    seconds: lmWallTimeNow() - start)
            }
        }

        // The ordinary finalize loop has confirmed each seed row's bonus.
        if let seedHidden = round.seedHidden {
            if nativeCommitHeld {
                nativeShutdownState?.endCommit()
                nativeCommitHeld = false
            }
            var seedPolicyTopTwo: [Float]?
            guard
                completedNativeReadback({
                    if mtp.usesMarginalPolicy {
                        seedPolicyTopTwo = round.seedPolicyTopTwoValues?.asArray(Float.self)
                    }
                })
            else { return false }
            if seedPolicyTopTwo != nil { CBv2CoreInstrumentation.recordHostSync() }
            if let tracking = nativeShutdownState {
                guard tracking.beginCommit() else { return false }
                nativeCommitHeld = true
            }
            for (id, decodeIndex) in round.seedRows {
                guard !step.discard.contains(id), !step.nonFiniteFailures.contains(id),
                    let rec = scheduler.record(for: id)
                else { continue }
                let margin = seedPolicyTopTwo.map { values in
                    let base = decodeIndex * 2
                    return Double(values[base] - values[base + 1])
                }
                mtp.storeCarry(
                    id: id, token: rec.tokens.last!,
                    hidden: seedHidden[decodeIndex ..< (decodeIndex + 1), 0..., 0...],
                    previousTopTwoMargin: margin,
                    tokensCount: rec.tokens.count,
                    kvOffset: rec.numComputedTokens)
                round.finalizedSeedIDs.insert(id)
            }
        }

        // The ordinary finalize loop has confirmed each finished prompt's
        // first token; its last prompt hidden row is that token's carry.
        // Prefill carries never run under native completion tracking.
        if !round.prefillCarries.isEmpty {
            let prefillTopTwo =
                mtp.usesMarginalPolicy
                ? round.prefillCarryTopTwoValues?.asArray(Float.self) : nil
            if prefillTopTwo != nil { CBv2CoreInstrumentation.recordHostSync() }
            for (index, carry) in round.prefillCarries.enumerated() {
                guard !step.discard.contains(carry.id),
                    let rec = scheduler.record(for: carry.id), rec.pendingSamples == 0
                else { continue }
                mtp.storeCarry(
                    id: carry.id, token: rec.tokens.last!, hidden: carry.hidden,
                    previousTopTwoMargin: prefillTopTwo.map {
                        Double($0[index * 2] - $0[index * 2 + 1])
                    },
                    tokensCount: rec.tokens.count, kvOffset: rec.numComputedTokens)
            }
        }

        guard let verify = round.verify else { return false }
        let k = verify.k
        var activationWindow = verify.hasAcceptMask ? nil : verify.activationWindow
        // Host readbacks of the MTP round, each counted: an MTP-round
        // finalize adds up to three syncs to the step's one (seed policy
        // margin above, acceptance packet, verify policy margin). Serial
        // target verification adds one blocking eval per column at launch
        // (`EngineLoopV2+MTPTargetVerification`); a logprob segment adds
        // three readbacks (`CBv2Logprobs.assemble`); a round whose capture
        // could not be fenced adds one blocking eval (`CBv2MTPCaptureFence`
        // fallback in `EngineLoopV2+MTPExecution`).
        if nativeCommitHeld {
            nativeShutdownState?.endCommit()
            nativeCommitHeld = false
        }
        var host: [Int32] = []
        var policyTopTwoHost: [Float]?
        // Logprob rows: every window position's logprobs, row major, labelled
        // with the target's token there (`EngineLoopV2.mtpWindowLogprobs`).
        var windowLogprobs: [CBv2TokenLogprob?] = []
        let acceptanceStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        defer {
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.finalize.after.acceptance",
                    seconds: lmWallTimeNow() - acceptanceStart)
            }
        }
        guard
            completedNativeReadback({
                CBv2ReadbackSpin.spinUntilAvailable([verify.acceptancePacket])
                host = verify.acceptancePacket.asArray(Int32.self)
                workInterval?.restartPeriod()
                CBv2CoreInstrumentation.recordHostSync()
                if mtp.usesMarginalPolicy {
                    policyTopTwoHost = verify.policyTopTwoValues?.asArray(Float.self)
                }
                if let gathered = verify.logprobs {
                    let width = 1 + k
                    let targetStart = verify.rows.count * k
                    windowLogprobs = CBv2Logprobs.assemble(
                        gathered,
                        sampledTokens: (0 ..< verify.rows.count * width).map {
                            Int(host[targetStart + $0])
                        },
                        topLogprobsPerRow: verify.rows.flatMap { row in
                            Array(
                                repeating: scheduler.record(for: row.id)?.request.sampling
                                    .topLogprobs ?? 0,
                                count: width)
                        })
                }
            })
        else { return false }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.acceptance.readback", seconds: lmWallTimeNow() - acceptanceStart)
        }
        if policyTopTwoHost != nil { CBv2CoreInstrumentation.recordHostSync() }
        if let tracking = nativeShutdownState {
            guard tracking.beginCommit() else { return false }
            nativeCommitHeld = true
        }
        let draftCount = verify.rows.count * k
        let targetWidth = 1 + k
        // Sibling rounds. Flag 1, root fork (k = 2: [carry, d0_top1, d0_top2];
        // k = 3: [carry, d0_top1, d1, d0_top2]): the last draft slot k - 1 is
        // the sibling d0_top2 at logical position 1. Flag 2, depth-1 fork
        // (k = 3: [carry, d0, d1_top1, d1_top2]): slot k - 1 is d1_top2, the
        // second child of d0, at logical position 2. The sibling's target
        // output is row k in both.
        let isSiblingRound =
            verify.hasSiblingFlag && verify.rows.count == 1 && (k == 2 || k == 3)
            && host.count > draftCount + targetWidth && host[draftCount + targetWidth] != 0
        let siblingAt = (isSiblingRound && k == 3 && host[draftCount + targetWidth] == 2) ? 2 : 1

        // Fast path for an active single-stream continuing MTP verify round:
        // scan `host` in-place, commit essential KV/recurrent/drafter/carry
        // state synchronously so the next round launches immediately, and
        // defer non-blocking bookkeeping until after the next round submits.
        if allowDeferPostFinalize,
            CBv2MTPPostVerifyOverlap.enabled,
            mtp.config.fixedDraftTokens != nil,
            mtp.usesRequestStatefulDrafter,
            mtp.drafter is any CBv2MTPDeviceOutcomeSpeculating,
            round.committedObservationRows.isEmpty,
            round.seedHidden == nil,
            round.prefillCarries.isEmpty,
            verify.rows.count == 1,
            !verify.settlesGrammar,
            verify.logprobs == nil,
            verify.diagnostics.isEmpty,
            !verify.hasAcceptMask,
            verify.shortlistIDs == nil,
            policyTopTwoHost == nil
        {
            let metadata = verify.rows[0]
            let id = metadata.id
            if !step.discard.contains(id),
                let rec = scheduler.record(for: id),
                metadata.freeSpan == nil,
                rec.request.tokenConstraint == nil,
                rec.request.stopStrings.isEmpty,
                rec.request.sampling.topLogprobs == 0
            {
                var accepted = 0
                var siblingBranch2 = false
                if isSiblingRound {
                    while accepted < k - 1, host[k + accepted] == host[accepted] {
                        accepted += 1
                    }
                    if accepted == siblingAt - 1, host[k + accepted] == host[k - 1] {
                        accepted = siblingAt
                        siblingBranch2 = true
                    }
                } else {
                    while accepted < k, host[k + accepted] == host[accepted] {
                        accepted += 1
                    }
                }
                let remaining = rec.request.maxTokens - rec.generatedTokenCount
                let confirmed = min(accepted + 1, remaining)
                var canFastCommit =
                    confirmed > 0 && rec.generatedTokenCount + confirmed < rec.request.maxTokens
                if canFastCommit {
                    let invalid = CBv2NonFiniteLogits.invalidTarget
                    let hasStopTokens = !rec.request.stopTokens.isEmpty
                    for i in 0 ..< confirmed {
                        let rawToken = host[k + ((siblingBranch2 && i == siblingAt) ? k : i)]
                        if rawToken == invalid
                            || (hasStopTokens && rec.request.stopTokens.contains(Int(rawToken)))
                        {
                            canFastCommit = false
                            break
                        }
                    }
                }
                if canFastCommit {
                    let observedAccepted = min(accepted, confirmed)
                    let rejectionObserved = accepted < k && confirmed > accepted
                    let acceptanceTruncated =
                        !rejectionObserved && confirmed <= accepted && confirmed < k
                    let copiedRound: Bool =
                        if let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
                            let state = metadata.assistantState
                        {
                            stateful.roundUsesCopiedDrafts(state)
                        } else {
                            false
                        }
                    if !copiedRound {
                        mtp.observeFastAdaptiveAcceptance(
                            id: id, draftedDepth: k, acceptedDepth: observedAccepted,
                            endedByTruncation: acceptanceTruncated)
                    }
                    let committedDraftCount = min(accepted, max(0, confirmed - 1))
                    let hiddenColumn =
                        (siblingBranch2 && confirmed == siblingAt + 1)
                        ? k
                        : CBv2MTPHiddenIndex.carryColumn(
                            targetOutputIndex: confirmed - 1, draftDepth: k)
                    let nextCarryHidden = verify.lastHidden[
                        0 ..< 1, hiddenColumn ..< (hiddenColumn + 1), 0...]
                    let nextRemaining =
                        rec.request.maxTokens - (rec.generatedTokenCount + confirmed)
                    var speculationConfirmed = false
                    if !verify.skippedDrafter || Self.mtpLookupSpecEnabled,
                        let speculator = mtp.drafter as? any CBv2MTPDeviceOutcomeSpeculating,
                        let state = metadata.assistantState
                    {
                        let specSibAware =
                            (mtp.drafter as? any CBv2MTPSiblingFlagProvider)?
                            .speculationSupportsSibling(requestState: state) == true
                        let sibSpecOK =
                            (specSibAware == verify.hasSiblingFlag)
                            || (!isSiblingRound && !specSibAware)
                        let matchesDeviceExact =
                            sibSpecOK
                            && nextRemaining >= 2
                            && confirmed == accepted + 1
                            && committedDraftCount == accepted
                            && ((siblingBranch2 && hiddenColumn == k && accepted == siblingAt)
                                || (!siblingBranch2 && hiddenColumn == accepted))
                            && accepted <= k
                        if matchesDeviceExact {
                            speculator.confirmSpeculation(
                                acceptedDrafts: accepted, carryTokenIsTarget: true,
                                requestState: state)
                            speculationConfirmed = true
                        } else {
                            speculator.dropSpeculation(requestState: state)
                        }
                    }
                    let prelaunchedAssistantFinalized =
                        !speculationConfirmed
                        && !siblingBranch2
                        && !(verify.skippedDrafter && Self.mtpLookupSkipDSparkEnabled)
                        && !verify.includesAssistantPrefill && nextRemaining >= 2
                        && rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon
                        && !rec.isPaused && !rec.cancelRequested
                        && !(mtp.config.maxDraftPromptTokens.map {
                            $0 > 0 && rec.request.promptTokens.count > $0
                        } ?? false)
                        && metadata.assistantState != nil
                        && mtpTryPrelaunchNextDraft(
                            driver: mtp, verify: verify,
                            rows: [
                                (
                                    id: id, batchIndex: 0,
                                    seed: host[
                                        k
                                            + ((siblingBranch2 && confirmed == siblingAt + 1)
                                                ? k : confirmed - 1)],
                                    hidden: nextCarryHidden, state: metadata.assistantState!,
                                    committedDrafts: committedDraftCount, remaining: nextRemaining
                                )
                            ])

                    var kept: [Int] = []
                    kept.reserveCapacity(confirmed)
                    for i in 0 ..< confirmed {
                        let token = Int(host[k + ((siblingBranch2 && i == siblingAt) ? k : i)])
                        scheduler.recordSampled(id: id, token: token)
                        kept.append(token)
                    }
                    let rejected = targetWidth - confirmed

                    if let evaluations = verify.recurrentEvaluations[id] {
                        if evaluations.count == 1, evaluations[0].isCaptured {
                            do {
                                let keepPos =
                                    (siblingBranch2 && confirmed == siblingAt + 1)
                                    ? k + 1 : confirmed
                                try evaluations[0].commit(keepPositions: keepPos)
                            } catch {
                                preconditionFailure(
                                    "CBv2 captured MTP finalization failed for \(id): \(error)")
                            }
                        } else {
                            precondition(
                                evaluations.count == targetWidth,
                                "CBv2 recurrent MTP verification generation count mismatch")
                            do {
                                for evaluation in evaluations.suffix(rejected).reversed() {
                                    try evaluation.rollback()
                                }
                                for evaluation in evaluations.prefix(confirmed) {
                                    try evaluation.commit()
                                }
                            } catch {
                                preconditionFailure(
                                    "CBv2 recurrent MTP finalization failed for \(id): \(error)")
                            }
                        }
                    }
                    let promotedSibling = siblingBranch2 && confirmed == siblingAt + 1
                    if promotedSibling {
                        PagedSequenceKV.promoteSiblingBranch(
                            rows: metadata.storageRows, span: k - siblingAt)
                    } else if rejected > 0 {
                        for sequence in metadata.storageRows { sequence.rollback(rejected) }
                    }
                    for sequence in metadata.storageRows { sequence.commitSpeculativeWrite() }
                    if !prelaunchedAssistantFinalized,
                        let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
                        let state = metadata.assistantState
                    {
                        let draftSlice =
                            (siblingBranch2 && committedDraftCount == siblingAt)
                            ? Self.siblingDraftSlice(
                                verify.draftIDs, row: 0, siblingAt: siblingAt, k: k)
                            : verify.draftIDs[0 ..< 1, 0 ..< committedDraftCount]
                        stateful.finalizeRound(
                            requestState: state,
                            confirmedInputTokens: 1 + committedDraftCount,
                            committedDraftTokens: draftSlice,
                            committedTargetHidden: verify.lastHidden[
                                0 ..< 1, 0 ..< committedDraftCount, 0...])
                        stateful.observeCommittedHostTokens(
                            rec.tokens.suffix(kept.count),
                            startingAt: rec.tokens.count - kept.count,
                            requestState: state)
                    }
                    if rejected > 0 {
                        scheduler.discardPendingSamples(id: id, count: rejected)
                        scheduler.rollbackComputed(id: id, tokens: rejected)
                    }
                    if residentPrefixBackend != nil {
                        // Ensure sibling KV compaction completes before publishing blocks to prefix cache.
                        if promotedSibling {
                            PagedSequenceKV.synchronizeWriteFences(rows: metadata.storageRows)
                        }
                        let launchedEnd =
                            step.computedRanges[id]?.upperBound ?? rec.numComputedTokens
                        publishFinalizedResidentBlocks(
                            requestID: id,
                            safeComputedEnd: min(launchedEnd, rec.numComputedTokens))
                    }

                    rec.recordStepParticipation(step: step, batchRows: step.tokenProducingRows)
                    rec.recordMTPRound(drafted: k, accepted: observedAccepted)
                    rec.stampTokenConfirmation(readbackDoneNanos: step.readbackDoneNanos)
                    step.forwardShapes?.confirmTokens(
                        row: ObjectIdentifier(rec), firstToken: false,
                        count: confirmed, nanos: step.readbackDoneNanos)
                    rec.timing.decodeSteps &+= 1
                    decodeRowsTotal = Self.saturatingAdd(decodeRowsTotal, 1)

                    if let state = metadata.assistantState {
                        mtp.restoreAssistantState(state, for: id)
                    }
                    mtp.storeCarry(
                        id: id, token: kept[confirmed - 1],
                        hidden: nextCarryHidden,
                        shortlist: nil,
                        previousTopTwoMargin: nil,
                        needsHistoryTransition: mtp.tracksPersistentHistory,
                        tokensCount: rec.tokens.count,
                        kvOffset: rec.numComputedTokens)
                    sampler.mtpRoundDidCommit(requestIDs: [id])
                    if rejected > 0
                        && !Self.mtpCanSkipEagerCompositionStale(mtp: mtp, backend: backend)
                    {
                        eagerCompositionStale = true
                    }

                    let completedAtNanos = DispatchTime.now().uptimeNanoseconds
                    let decodeRowBucket = mtp.planDecodeRowBucket
                    let observedDrafts =
                        confirmed <= observedAccepted ? confirmed : min(k, observedAccepted + 1)
                    let streamRef = stream(for: id)
                    let detokRef = detokenizers[id]
                    let historyArrays = [verify.draftIDs, verify.lastHidden]
                    let stepMeasurement = step.mtpMeasurement
                    let sampledRows = step.sampledRows
                    let wallStarted = step.wallStartedNanos
                    let readbackDone = step.readbackDoneNanos
                    let forwardShapes = step.forwardShapes
                    let promptTokens = rec.request.promptTokens.count
                    let confirmedComputed = rec.numComputedTokens
                    let confirmedGenerated = rec.generatedTokenCount
                    let naturalAccepted = accepted
                    let emittedTokens = kept

                    let emitCommittedTokens = { [self] in
                        mtp.recordRound(
                            drafted: k, accepted: observedAccepted, emitted: confirmed,
                            audit: CBv2MTPRoundAuditRecord(
                                requestID: id.raw, drafted: k,
                                accepted: naturalAccepted, committed: confirmed))
                        streamRef?.reserveEmission()
                        enqueueDetokenization(owner: detokRef) {
                            let text =
                                emittedTokens.isEmpty ? "" : (detokRef?.push(emittedTokens) ?? "")
                            streamRef?.emit(
                                .delta(text: text, tokens: emittedTokens, logprobs: nil),
                                consumingReservation: true)
                        }
                    }
                    let recordStepAccounting = { [self] in
                        if !copiedRound {
                            mtp.observeRequestAcceptance(
                                id: id,
                                draftedDepth: k,
                                acceptedDepth: observedAccepted,
                                rejectionObserved: rejectionObserved,
                                endedByTruncation: acceptanceTruncated)
                        }
                        let claimedSeedCost = mtp.claimPendingSeedCost(
                            decodeRowBucket: decodeRowBucket,
                            finalizedVerifyIDs: [id],
                            measurement: stepMeasurement)
                        mtp.recordStepAcceptance(
                            drafted: k, accepted: observedAccepted,
                            observedDrafts: observedDrafts,
                            decodeRowBucket: decodeRowBucket,
                            measurement: stepMeasurement)
                        mtp.recordCommittedDecodeBaseline(
                            measurement: stepMeasurement,
                            completedAtNanos: readbackDone,
                            sampledRows: sampledRows,
                            finalizedPlainRowCount: 0,
                            hasChainedSuccessor: false)
                        if let stepMeasurement {
                            mtp.recordStepCost(
                                stepMeasurement,
                                wallTimeNanos: completedAtNanos &- wallStarted,
                                finalizedPlainWork: false,
                                finalizedSeedIDs: [],
                                finalizedVerification: true,
                                claimedSeedCostNanos: claimedSeedCost,
                                completedAtNanos: completedAtNanos,
                                committedRows: [id],
                                committedTokenCount: confirmed)
                        }
                    }
                    let completePostFinalize = makeDeferredMTPPostFinalizeCompletion(
                        id: id,
                        promptTokens: promptTokens,
                        confirmedComputed: confirmedComputed,
                        confirmedGenerated: confirmedGenerated,
                        historyArrays: historyArrays,
                        forwardShapes: forwardShapes,
                        wallStarted: wallStarted,
                        readbackDone: readbackDone)
                    let deferredStep: AnyObject? = Self.deferRecurrentDropEnabled ? step : nil
                    if Self.mtpPrebuildEnabled && !mtp.usesMarginalPolicy {
                        emitCommittedTokens()
                        pendingMTPPostFinalize = { [deferredStep] in
                            _ = deferredStep
                            recordStepAccounting()
                            completePostFinalize()
                        }
                        deferredPostFinalize = true
                        return true
                    }
                    if Self.mtpEarlyEmitEnabled {
                        emitCommittedTokens()
                        recordStepAccounting()
                        pendingMTPPostFinalize = { [deferredStep] in
                            _ = deferredStep
                            completePostFinalize()
                        }
                    } else {
                        pendingMTPPostFinalize = { [deferredStep] in
                            _ = deferredStep
                            emitCommittedTokens()
                            recordStepAccounting()
                            completePostFinalize()
                        }
                    }
                    deferredPostFinalize = true
                    return true
                }
            }
        }

        // Typical acceptance appends its [B, k] mask after every other part.
        let acceptBase: Int? =
            verify.hasAcceptMask
            ? draftCount + verify.rows.count * targetWidth
                + (verify.shortlistIDs != nil ? verify.rows.count * targetWidth : 0)
            : nil
        var anyRejected = false
        var membershipChanged = false

        struct RowOutcome {
            let batchIndex: Int
            let metadata: CBv2MTPRoundInFlight.VerifyRow
            let rec: CBv2ScheduledRequest
            /// The target's own token at every window position.
            var targets: [Int]
            /// What the row commits: the accepted drafts as proposed, then
            /// the target token at the first rejection or bonus position.
            /// Equals `targets` position-for-position under exact acceptance.
            var committed: [Int]
            var accepted: Int
            /// Accepted drafts plus one, cut at the length bound and a stop token.
            var naturalEmitted: Int
            var constraintFailure: String? = nil
            var nonFiniteAfterPrefix = false
            var siblingBranch2 = false
        }

        // Resolve each row's natural target-authoritative prefix, then choose
        // one committed width for the rectangular step, unless the drafter's
        // target lets every row commit its own prefix.
        let perRowWidth = mtp.drafter.commitsAcceptedPrefixPerRow
        var outcomes: [RowOutcome] = []
        outcomes.reserveCapacity(verify.rows.count)
        var commonEmitted = targetWidth

        func releaseDiscarded(_ metadata: CBv2MTPRoundInFlight.VerifyRow) {
            let id = metadata.id
            if let evaluations = verify.recurrentEvaluations[id] {
                do {
                    for evaluation in evaluations.reversed() { try evaluation.rollback() }
                } catch {
                    preconditionFailure(
                        "CBv2 recurrent MTP discard rollback failed for \(id): \(error)")
                }
            }
            if let state = metadata.assistantState {
                (mtp.drafter as? any CBv2MTPDeviceOutcomeSpeculating)?.dropSpeculation(
                    requestState: state)
                round.deferredAssistantReleases.append(state)
            }
            anyRejected = true
            membershipChanged = true
        }

        for (batchIndex, metadata) in verify.rows.enumerated() {
            let id = metadata.id
            if step.discard.contains(id) || scheduler.record(for: id) == nil {
                releaseDiscarded(metadata)
                continue
            }
            let rec = scheduler.record(for: id)!
            if metadata.freeSpan != nil, let failure = sampler.tokenConstraintFailure(for: id) {
                step.discard.insert(id)
                releaseDiscarded(metadata)
                finishRequest(id, reason: .error(failure))
                continue
            }
            let drafts = (0 ..< k).map { Int(host[batchIndex * k + $0]) }
            let targets = (0 ..< targetWidth).map {
                Int(host[draftCount + batchIndex * targetWidth + $0])
            }

            // Grammar verification owns constrained rows outside an opted-in
            // free span; free-span rows keep their pure same-state previews.
            if rec.request.tokenConstraint != nil, metadata.freeSpan == nil {
                let limit = min(targetWidth, rec.request.maxTokens - rec.generatedTokenCount)
                commonEmitted = min(commonEmitted, limit)
                outcomes.append(
                    RowOutcome(
                        batchIndex: batchIndex, metadata: metadata, rec: rec,
                        targets: targets, committed: [], accepted: 0, naturalEmitted: limit))
                continue
            }

            var accepted = 0
            var siblingBranch2 = false
            if isSiblingRound && batchIndex == 0 {
                while accepted < k - 1, targets[accepted] == drafts[accepted] { accepted += 1 }
                if accepted == siblingAt - 1, targets[accepted] == drafts[k - 1] {
                    accepted = siblingAt
                    siblingBranch2 = true
                }
            } else if let span = metadata.freeSpan {
                let acceptable = span.acceptableDrafts(
                    k, remainingTokens: span.constraint.maxTokens - rec.generatedTokenCount)
                while accepted < acceptable, targets[accepted] == drafts[accepted],
                    span.continues(with: drafts[accepted])
                {
                    accepted += 1
                }
            } else if let acceptBase {
                while accepted < k, host[acceptBase + batchIndex * k + accepted] != 0 {
                    accepted += 1
                }
            } else {
                while accepted < k, targets[accepted] == drafts[accepted] { accepted += 1 }
            }
            let committed: [Int]
            if siblingBranch2 {
                committed =
                    Array(drafts[0 ..< (siblingAt - 1)]) + [drafts[k - 1]]
                    + Array(repeating: targets[k], count: targetWidth - siblingAt)
            } else {
                committed = (0 ..< targetWidth).map { $0 < accepted ? drafts[$0] : targets[$0] }
            }
            var naturalEmitted = accepted + 1
            naturalEmitted = min(
                naturalEmitted,
                rec.request.maxTokens - rec.generatedTokenCount)
            if let stopIndex = committed[..<naturalEmitted].firstIndex(where: {
                rec.request.stopTokens.contains($0)
            }) {
                naturalEmitted = stopIndex + 1
            }
            // A position this row would commit was decided by non-finite
            // target logits: commit nothing and fail the request exactly like
            // any other finalize-time verify failure.
            let hasInvalidTarget: Bool
            if siblingBranch2 {
                hasInvalidTarget =
                    targets[..<min(naturalEmitted, siblingAt)].contains(
                        Int(CBv2NonFiniteLogits.invalidTarget))
                    || (naturalEmitted > siblingAt
                        && targets[k] == Int(CBv2NonFiniteLogits.invalidTarget))
            } else {
                hasInvalidTarget = targets[..<naturalEmitted].contains(
                    Int(CBv2NonFiniteLogits.invalidTarget))
            }
            if hasInvalidTarget {
                nonFiniteVerifyFailures += 1
                step.discard.insert(id)
                releaseDiscarded(metadata)
                finishRequest(id, reason: CBv2NonFiniteLogits.finishReason)
                continue
            }
            commonEmitted = min(commonEmitted, naturalEmitted)
            outcomes.append(
                RowOutcome(
                    batchIndex: batchIndex,
                    metadata: metadata,
                    rec: rec,
                    targets: targets,
                    committed: committed,
                    accepted: accepted,
                    naturalEmitted: naturalEmitted,
                    siblingBranch2: siblingBranch2))
        }

        /// Puts the settled prefixes of the constrained rows into `outcomes`.
        func settleGrammar(_ prefixes: [CBv2RequestID: CBv2MTPGrammarPrefix]) {
            for index in outcomes.indices.reversed() {
                guard let prefix = prefixes[outcomes[index].metadata.id] else { continue }
                if prefix.nonFinite {
                    nonFiniteVerifyFailures += 1
                    if prefix.tokens.isEmpty {
                        let outcome = outcomes.remove(at: index)
                        step.discard.insert(outcome.metadata.id)
                        releaseDiscarded(outcome.metadata)
                        finishRequest(outcome.metadata.id, reason: CBv2NonFiniteLogits.finishReason)
                        continue
                    }
                    outcomes[index].nonFiniteAfterPrefix = true
                }
                outcomes[index].committed = prefix.tokens
                outcomes[index].targets = prefix.tokens
                outcomes[index].accepted = prefix.accepted
                outcomes[index].naturalEmitted = prefix.tokens.count
                outcomes[index].constraintFailure = prefix.failure
            }
            commonEmitted = outcomes.map(\.naturalEmitted).min() ?? 0
        }

        if let logits = verify.constraintLogits {
            let grammarRows = outcomes.filter {
                $0.rec.request.tokenConstraint != nil && $0.metadata.freeSpan == nil
            }
            // Column-by-column grammar sampling: one host read per verified column.
            let sampledPrefixes = CBv2StepProfiler.time("v2.mtp.grammar.columns") {
                mtpSampleAndConfirmConstrainedPrefixes(
                    logits: logits,
                    rows: grammarRows.map {
                        CBv2MTPGrammarRow(
                            batchIndex: $0.batchIndex, context: Self.samplerRow($0.rec),
                            stopTokens: $0.rec.request.stopTokens,
                            nonFinite: $0.targets.map {
                                $0 == Int(CBv2NonFiniteLogits.invalidTarget)
                            })
                    },
                    draftPacket: Array(host.prefix(draftCount)), depth: k,
                    commonLimit: commonEmitted, independentWidths: perRowWidth, step: step,
                    nativeCommitHeld: &nativeCommitHeld)
            }
            guard let prefixes = sampledPrefixes else { return false }
            settleGrammar(prefixes)
        }

        if verify.grammarFollowsTargets {
            if verify.stepGrammarFailures != nil {
                mtp.recordControllerFallback("grammar_drawn_in_step")
            }
            let grammarRows = outcomes.filter {
                $0.rec.request.tokenConstraint != nil && $0.metadata.freeSpan == nil
            }
            let settled = CBv2StepProfiler.time("v2.mtp.grammar.targeted") {
                mtpConfirmTargetedConstrainedPrefixes(
                    verify: verify,
                    rows: grammarRows.map {
                        CBv2MTPGrammarRow(
                            batchIndex: $0.batchIndex, context: Self.samplerRow($0.rec),
                            stopTokens: $0.rec.request.stopTokens,
                            nonFinite: $0.targets.map {
                                $0 == Int(CBv2NonFiniteLogits.invalidTarget)
                            })
                    },
                    targets: grammarRows.map(\.targets),
                    draftPacket: Array(host.prefix(draftCount)), commonLimit: commonEmitted,
                    independentWidths: perRowWidth)
            }
            for id in settled.refused {
                mtp.recordControllerFallback("grammar_refused_target")
                if let state = verify.rows.first(where: { $0.id == id })?.assistantState {
                    verify.naturalGrammar?.dropPrefold(requestState: state)
                }
            }
            settleGrammar(settled.prefixes)
        }

        var prelaunchedAssistantFinalized = false
        mtp.draftsAhead?.accepted = Dictionary(
            uniqueKeysWithValues: outcomes.map { ($0.metadata.id, $0.accepted) })
        var speculationHandledEarly = false
        var fastAdaptiveObserved = false
        if CBv2MTPPostVerifyOverlap.enabled, CBv2MTPPrelaunchedDraft.enabled,
            nativeShutdownState == nil,
            !(verify.skippedDrafter && Self.mtpLookupSkipDSparkEnabled),
            !outcomes.isEmpty, outcomes.count == verify.rows.count,
            !verify.settlesGrammar, verify.logprobs == nil,
            verify.diagnostics.isEmpty, !verify.includesAssistantPrefill,
            scheduler.waiting.isEmpty, scheduler.running.count == outcomes.count,
            mtp.config.fixedDraftTokens.map({ $0 > 0 }) ?? false,
            mtp.drafter is any CBv2MTPBatchedBlockDrafter,
            !mtp.config.cohortExceedsDraftLimit(
                promptTokenCounts: outcomes.map { $0.rec.request.promptTokens.count })
        {
            var prelaunchRows: [MTPPrelaunchRow] = []
            prelaunchRows.reserveCapacity(outcomes.count)
            for outcome in outcomes {
                let rec = outcome.rec
                let emittedCount = perRowWidth ? outcome.naturalEmitted : commonEmitted
                guard emittedCount > 0,
                    !outcome.siblingBranch2,
                    outcome.constraintFailure == nil, !outcome.nonFiniteAfterPrefix,
                    outcome.metadata.freeSpan == nil, rec.request.tokenConstraint == nil,
                    rec.request.stopStrings.isEmpty, rec.request.sampling.topLogprobs == 0,
                    rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
                    !rec.isPaused, !rec.cancelRequested,
                    let state = outcome.metadata.assistantState
                else {
                    prelaunchRows.removeAll()
                    break
                }
                let lastToken = outcome.committed[emittedCount - 1]
                let rem = rec.request.maxTokens - (rec.generatedTokenCount + emittedCount)
                guard !rec.request.stopTokens.contains(lastToken), rem >= 2
                else {
                    prelaunchRows.removeAll()
                    break
                }
                let col =
                    (outcome.siblingBranch2 && emittedCount == siblingAt + 1)
                    ? k
                    : CBv2MTPHiddenIndex.carryColumn(
                        targetOutputIndex: emittedCount - 1, draftDepth: k)
                prelaunchRows.append(
                    (
                        id: outcome.metadata.id, batchIndex: outcome.batchIndex,
                        seed: Int32(lastToken),
                        hidden: verify.lastHidden[
                            outcome.batchIndex ..< (outcome.batchIndex + 1),
                            col ..< (col + 1), 0...],
                        state: state,
                        committedDrafts: min(outcome.accepted, max(0, emittedCount - 1)),
                        remaining: rem
                    ))
            }
            if prelaunchRows.count == outcomes.count {
                if let speculator = mtp.drafter as? any CBv2MTPDeviceOutcomeSpeculating {
                    for (outcome, row) in zip(outcomes, prelaunchRows) {
                        let emittedCount = perRowWidth ? outcome.naturalEmitted : commonEmitted
                        let acc = outcome.accepted
                        let col = CBv2MTPHiddenIndex.carryColumn(
                            targetOutputIndex: emittedCount - 1, draftDepth: k)
                        let specSibAware =
                            (mtp.drafter as? any CBv2MTPSiblingFlagProvider)?
                            .speculationSupportsSibling(requestState: row.state) == true
                        let sibSpecOK =
                            (specSibAware == verify.hasSiblingFlag)
                            || (!isSiblingRound && !specSibAware)
                        let matchesDeviceExact =
                            sibSpecOK
                            && emittedCount == acc + 1 && row.committedDrafts == acc
                            && ((outcome.siblingBranch2 && col == k && acc == siblingAt)
                                || (!outcome.siblingBranch2 && col == acc))
                            && acc <= k && !verify.hasAcceptMask && !verify.settlesGrammar
                            && outcome.metadata.freeSpan == nil
                            && outcome.committed[acc] == outcome.targets[col]
                        if matchesDeviceExact {
                            speculator.confirmSpeculation(
                                acceptedDrafts: acc, carryTokenIsTarget: true,
                                requestState: row.state)
                        } else {
                            speculator.dropSpeculation(requestState: row.state)
                        }
                    }
                    speculationHandledEarly = true
                }
                if mtp.usesFastAdaptiveDepth {
                    for outcome in outcomes {
                        let emittedCount = perRowWidth ? outcome.naturalEmitted : commonEmitted
                        let obs = min(outcome.accepted, emittedCount)
                        let rej = outcome.accepted < k && emittedCount > outcome.accepted
                        mtp.observeFastAdaptiveAcceptance(
                            id: outcome.metadata.id, draftedDepth: k, acceptedDepth: obs,
                            endedByTruncation: !rej && emittedCount <= outcome.accepted
                                && emittedCount < k)
                    }
                    fastAdaptiveObserved = true
                }
                prelaunchedAssistantFinalized = mtpTryPrelaunchNextDraft(
                    driver: mtp, verify: verify, rows: prelaunchRows)
            }
        }

        // One request alone: its drafter settles and its second draft goes out first. Until then
        // the device only has the first one to do, which is over before the tokens are counted
        // and sent and the next round is planned.
        var settledFirst: (id: CBv2RequestID, copied: Bool)?
        if !prelaunchedAssistantFinalized, nativeShutdownState == nil,
            let drafter = mtp.drafter as? any CBv2MTPSecondDraftFirst,
            drafter.submitsSecondDraftFirst, verify.rows.count == 1, outcomes.count == 1,
            scheduler.waiting.isEmpty, scheduler.running.count == 1
        {
            let outcome = outcomes[0]
            let rec = outcome.rec
            let tokens = outcome.committed.prefix(outcome.naturalEmitted)
            // Only where every token stays and the request goes on.
            if let state = outcome.metadata.assistantState,
                outcome.naturalEmitted == outcome.accepted + 1,
                tokens.count == outcome.naturalEmitted, !outcome.siblingBranch2,
                outcome.constraintFailure == nil, !outcome.nonFiniteAfterPrefix,
                !rec.cancelRequested, !rec.isPaused, rec.request.stopStrings.isEmpty,
                rec.generatedTokenCount + tokens.count + 2 < rec.request.maxTokens,
                !tokens.contains(where: { rec.request.stopTokens.contains($0) })
            {
                settledFirst = (outcome.metadata.id, drafter.roundUsesCopiedDrafts(state))
                let row = outcome.batchIndex ..< outcome.batchIndex + 1
                drafter.finalizeRound(
                    requestState: state, confirmedInputTokens: 1 + outcome.accepted,
                    committedDraftTokens: verify.draftIDs[row, 0 ..< outcome.accepted],
                    committedTargetHidden: verify.lastHidden[row, 0 ..< outcome.accepted, 0...])
                drafter.observeCommittedHostTokens(
                    tokens, startingAt: rec.tokens.count, requestState: state)
                if let targets = drafter.secondDraftTargets(requestState: state) {
                    asyncEval(targets)
                    CBv2WayCounts.took(.secondDraftFirst, 1)
                }
            }
        }

        round.finalizedVerifyIDs = Set(outcomes.map { $0.metadata.id })
        round.claimedSeedCostNanos = mtp.claimPendingSeedCost(
            decodeRowBucket: mtp.planDecodeRowBucket,
            finalizedVerifyIDs: round.finalizedVerifyIDs,
            measurement: step.mtpMeasurement)

        if perRowWidth {
            // Each row commits its own prefix, so the controller learns every
            // row's acceptance rather than the step's minimum.
            for outcome in outcomes {
                let accepted = min(outcome.accepted, outcome.naturalEmitted)
                mtp.recordStepAcceptance(
                    drafted: k, accepted: accepted,
                    observedDrafts: outcome.naturalEmitted <= accepted
                        ? outcome.naturalEmitted : min(k, accepted + 1),
                    decodeRowBucket: mtp.planDecodeRowBucket,
                    measurement: step.mtpMeasurement)
            }
        } else if !outcomes.isEmpty {
            let stepAccepted = outcomes.map { min($0.accepted, commonEmitted) }.min() ?? 0
            let observedDrafts =
                commonEmitted <= stepAccepted
                ? commonEmitted : min(k, stepAccepted + 1)
            mtp.recordStepAcceptance(
                drafted: k,
                accepted: stepAccepted,
                observedDrafts: observedDrafts,
                decodeRowBucket: mtp.planDecodeRowBucket,
                measurement: step.mtpMeasurement)
        }

        var keptCounts: [Int] = []
        keptCounts.reserveCapacity(outcomes.count)
        defer {
            // Rows of this step committed different widths (a common width
            // would have cut every row to the shortest).
            if perRowWidth, keptCounts.count > 1, Set(keptCounts).count > 1 {
                mtp.recordRowWidthSplitStep()
            }
        }
        for outcome in outcomes {
            let batchIndex = outcome.batchIndex
            let metadata = outcome.metadata
            let id = metadata.id
            let rec = outcome.rec
            let accepted = outcome.accepted
            let emitted = Array(
                outcome.committed.prefix(perRowWidth ? outcome.naturalEmitted : commonEmitted))

            // Confirm in order with the same stop and length semantics as the
            // ordinary finalize loop.
            let detokenizer = detokenizers[id]
            let hasStopStrings = !rec.request.stopStrings.isEmpty
            var kept: [Int] = []
            var textPieces: [String] = []
            var finishReason: CBv2FinishReason?
            // True only when the loop reached the grammar-failing token.
            var keptFailingToken = false
            for (index, token) in emitted.enumerated() {
                if metadata.freeSpan != nil {
                    sampler.confirmSampledTokens([token], requestIDs: [id])
                    if let failure = sampler.tokenConstraintFailure(for: id) {
                        finishReason = .error(failure)
                        break
                    }
                }
                scheduler.recordSampled(id: id, token: token)
                kept.append(token)
                if index == emitted.count - 1, let failure = outcome.constraintFailure {
                    finishReason = .error(failure)
                    keptFailingToken = true
                    break
                }
                if rec.request.stopTokens.contains(token) {
                    finishReason = .stop
                    break
                }
                if hasStopStrings {
                    var hostLoan: UUID?
                    if let tracking = nativeShutdownState {
                        guard
                            let loan = try? tracking.beginLoan(
                                owner: detokenizer, duringDrain: true)
                        else { return false }
                        hostLoan = loan
                        if nativeCommitHeld {
                            tracking.endCommit()
                            nativeCommitHeld = false
                        }
                    }
                    let text = detokenizer?.push([token]) ?? ""
                    if let tracking = nativeShutdownState {
                        guard tracking.beginCommit() else { return false }
                        nativeCommitHeld = true
                        if let hostLoan { tracking.endLoan(hostLoan) }
                    }
                    textPieces.append(text)
                    if detokenizer?.matchedStopString == true {
                        finishReason = .stop
                        break
                    }
                }
                if rec.generatedTokenCount >= rec.request.maxTokens {
                    finishReason = .length
                    break
                }
            }
            if finishReason == nil && outcome.nonFiniteAfterPrefix {
                finishReason = CBv2NonFiniteLogits.finishReason
            }

            // Correct KV and scheduler state before any terminal release.
            let confirmed = kept.count
            keptCounts.append(confirmed)
            let observedAccepted = min(accepted, confirmed)
            let wantsLogprobs = rec.request.sampling.topLogprobs > 0
            let emittedFinalEarly =
                Self.mtpFinalEmitFirstEnabled
                && finishReason != nil
                && !hasStopStrings
                && !wantsLogprobs
                && outcome.constraintFailure == nil
                && nativeShutdownState == nil
            if emittedFinalEarly {
                mtp.recordRound(
                    drafted: k, accepted: observedAccepted, emitted: confirmed,
                    audit: CBv2MTPRoundAuditRecord(
                        requestID: id.raw, drafted: k,
                        accepted: accepted, committed: confirmed))
                let endsWithStopToken = finishReason == .stop
                let allTokens = kept
                let pushTokens = endsWithStopToken ? Array(allTokens.dropLast()) : allTokens
                let stream = stream(for: id)
                stream?.reserveEmission()
                enqueueDetokenization(owner: detokenizer) {
                    let text = pushTokens.isEmpty ? "" : (detokenizer?.push(pushTokens) ?? "")
                    stream?.emit(
                        .delta(text: text, tokens: allTokens, logprobs: nil),
                        consumingReservation: true)
                }
            }
            round.committedVerifyTokenCount +=
                kept.filter {
                    !rec.request.stopTokens.contains($0)
                }.count
            for packet in verify.diagnostics where packet.requestID == id {
                let drafts = (0 ..< k).map { Int(host[batchIndex * k + $0]) }
                packet.reconcile(
                    accepted: accepted, confirmed: confirmed, drafts: drafts,
                    targets: outcome.targets)
            }
            let rejected = (1 + k) - confirmed
            if let evaluations = verify.recurrentEvaluations[id] {
                if evaluations.count == 1, evaluations[0].isCaptured {
                    // Capture-verify: one transaction spans the window. The
                    // accepted prefix commits by device-side selection of the
                    // captured state at position `confirmed`; zero confirmed
                    // tokens restore the pre-verify snapshot by rollback.
                    do {
                        if confirmed > 0 {
                            let keepPos =
                                (outcome.siblingBranch2 && confirmed == siblingAt + 1)
                                ? k + 1 : confirmed
                            if defersRecurrentCommits,
                                nativeShutdownState == nil, hybridPrefixCache == nil,
                                completeCheckpointCapture == nil
                            {
                                let evaluation = evaluations[0]
                                let keep = keepPos
                                deferredRecurrentCommits.append {
                                    do { try evaluation.commit(keepPositions: keep) } catch {
                                        preconditionFailure(
                                            "CBv2 captured MTP finalization failed for \(id): \(error)"
                                        )
                                    }
                                }
                            } else {
                                try evaluations[0].commit(keepPositions: keepPos)
                            }
                        } else {
                            try evaluations[0].rollback()
                        }
                    } catch {
                        preconditionFailure(
                            "CBv2 captured MTP finalization failed for \(id): \(error)")
                    }
                } else {
                    precondition(
                        evaluations.count == 1 + k,
                        "CBv2 recurrent MTP verification generation count mismatch")
                    do {
                        for evaluation in evaluations.suffix(rejected).reversed() {
                            try evaluation.rollback()
                        }
                        for evaluation in evaluations.prefix(confirmed) {
                            try evaluation.commit()
                        }
                    } catch {
                        preconditionFailure(
                            "CBv2 recurrent MTP finalization failed for \(id): \(error)")
                    }
                }
            }
            let promotedSibling = outcome.siblingBranch2 && confirmed == siblingAt + 1
            if promotedSibling {
                PagedSequenceKV.promoteSiblingBranch(
                    rows: metadata.storageRows, span: k - siblingAt)
                anyRejected = true
            } else if rejected > 0 {
                for sequence in metadata.storageRows { sequence.rollback(rejected) }
                anyRejected = true
            }
            for sequence in metadata.storageRows { sequence.commitSpeculativeWrite() }
            let committedDraftCount = min(accepted, max(0, confirmed - 1))
            // A round whose drafts were copied from the context does not train
            // the depth policy's acceptance estimates.
            var copiedRound = false
            if let settledFirst, settledFirst.id == id {
                copiedRound = settledFirst.copied
            } else if !prelaunchedAssistantFinalized,
                confirmed > 0, let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
                let state = metadata.assistantState
            {
                copiedRound = stateful.roundUsesCopiedDrafts(state)
                // Target KV/recurrent truth is committed first. The assistant
                // receives only accepted draft inputs and their trusted target
                // hidden rows; every speculative head suffix is discarded.
                let draftSlice =
                    (outcome.siblingBranch2 && committedDraftCount == siblingAt)
                    ? Self.siblingDraftSlice(
                        verify.draftIDs, row: batchIndex, siblingAt: siblingAt, k: k)
                    : verify.draftIDs[batchIndex ..< batchIndex + 1, 0 ..< committedDraftCount]
                stateful.finalizeRound(
                    requestState: state,
                    confirmedInputTokens: 1 + committedDraftCount,
                    committedDraftTokens: draftSlice,
                    committedTargetHidden: verify.lastHidden[
                        batchIndex ..< batchIndex + 1,
                        0 ..< committedDraftCount,
                        0...])
                stateful.observeCommittedHostTokens(
                    rec.tokens.suffix(kept.count), startingAt: rec.tokens.count - kept.count,
                    requestState: state)
            }
            if rejected > 0 {
                scheduler.discardPendingSamples(id: id, count: rejected)
                scheduler.rollbackComputed(id: id, tokens: rejected)
            }
            // Ensure sibling KV compaction completes before prefix-cache
            // publication, checkpoint capture, or terminal page release.
            if promotedSibling && (residentPrefixBackend != nil || finishReason != nil) {
                PagedSequenceKV.synchronizeWriteFences(rows: metadata.storageRows)
            }
            // The speculative suffix is now reconciled in BOTH the page tables
            // and scheduler record. Publish only the accepted frontier; doing
            // this before rollback would make a rejected block cache-visible.
            let launchedEnd = step.computedRanges[id]?.upperBound ?? rec.numComputedTokens
            publishFinalizedResidentBlocks(
                requestID: id,
                safeComputedEnd: min(launchedEnd, rec.numComputedTokens))

            // One logprob per emitted token, as ordinary decode emits them.
            // Exact acceptance commits the target's token at every position,
            // so each entry's token is the emitted one. A row that asked for
            // logprobs never receives tokens without them: if the round's
            // gather does not cover them (unreachable under the admission
            // gate), the tokens are withheld and the request ends with an
            // error, counted as `logprob_gather_mismatch`.
            func emittedLogprobs(_ tokens: [Int]) -> (ok: Bool, value: [CBv2TokenLogprob]?) {
                guard wantsLogprobs, !tokens.isEmpty else { return (true, nil) }
                let base = batchIndex * (1 + k)
                let entries =
                    windowLogprobs.isEmpty
                    ? [] : tokens.indices.compactMap { windowLogprobs[base + $0] }
                guard entries.count == tokens.count,
                    zip(entries, tokens).allSatisfy({ $0.token == $1 })
                else {
                    mtp.recordControllerFallback("logprob_gather_mismatch")
                    finishReason = .error(
                        "MTP verify produced no logprobs for \(tokens.count) committed token(s)")
                    return (false, nil)
                }
                return (true, entries)
            }
            if emittedFinalEarly {
                // Already recorded round audit and enqueued delta emission above.
            } else if hasStopStrings {
                // A grammar-failing token is never emitted (ordinary decode
                // finishes with the error before emitting it).
                let visibleTokens = keptFailingToken ? Array(kept.dropLast()) : kept
                let logprobs = emittedLogprobs(visibleTokens)
                if logprobs.ok {
                    stream(for: id)?.emit(
                        .delta(
                            text: textPieces.joined(), tokens: visibleTokens,
                            logprobs: logprobs.value))
                }
            } else {
                let endsWithStopToken = finishReason == .stop
                let visibleTokens = outcome.constraintFailure == nil ? kept : Array(kept.dropLast())
                let pushTokens = endsWithStopToken ? Array(visibleTokens.dropLast()) : visibleTokens
                let allTokens = visibleTokens
                let logprobs = emittedLogprobs(allTokens)
                if logprobs.ok {
                    let stream = stream(for: id)
                    stream?.reserveEmission()
                    let trackedLoop = nativeShutdownState == nil ? nil : self
                    enqueueDetokenization(owner: detokenizer) {
                        let text = pushTokens.isEmpty ? "" : (detokenizer?.push(pushTokens) ?? "")
                        let publish: () -> Void = {
                            stream?.emit(
                                .delta(text: text, tokens: allTokens, logprobs: logprobs.value),
                                consumingReservation: true)
                        }
                        if let trackedLoop {
                            _ = trackedLoop.nativeCommit(publish)
                        } else {
                            publish()
                        }
                    }
                }
            }

            // Per-request timing: this verify row confirmed at the step's
            // readback-done instant (already read by `finalize`).
            rec.recordStepParticipation(step: step, batchRows: step.tokenProducingRows)
            rec.recordMTPRound(drafted: k, accepted: observedAccepted)
            if confirmed > 0 {
                rec.stampTokenConfirmation(readbackDoneNanos: step.readbackDoneNanos)
                step.forwardShapes?.confirmTokens(
                    row: ObjectIdentifier(rec), firstToken: false,
                    count: confirmed, nanos: step.readbackDoneNanos)
                rec.timing.decodeSteps &+= 1
                decodeRowsTotal = Self.saturatingAdd(decodeRowsTotal, 1)
            }
            if !emittedFinalEarly {
                mtp.recordRound(
                    drafted: k, accepted: observedAccepted, emitted: confirmed,
                    audit: CBv2MTPRoundAuditRecord(
                        requestID: id.raw, drafted: k,
                        accepted: accepted, committed: confirmed))
            }
            if activationWindow != nil, confirmed > 0, metadata.assistantState != nil,
                !copiedRound, !rec.cancelRequested,
                finishReason == nil || finishReason == .length || finishReason == .stop
            {
                activationWindow?.record(drafted: k, accepted: observedAccepted)
            }
            let rejectionObserved = accepted < k && confirmed > accepted
            let acceptanceTruncated =
                !rejectionObserved && confirmed <= accepted && confirmed < k
            if !copiedRound {
                mtp.observeRequestAcceptance(
                    id: id,
                    draftedDepth: k,
                    acceptedDepth: observedAccepted,
                    rejectionObserved: rejectionObserved,
                    endedByTruncation: acceptanceTruncated)
                if !fastAdaptiveObserved {
                    mtp.observeFastAdaptiveAcceptance(
                        id: id,
                        draftedDepth: k,
                        acceptedDepth: observedAccepted,
                        endedByTruncation: acceptanceTruncated)
                }
            }

            if let finishReason {
                membershipChanged = true
                if prelaunchedAssistantFinalized {
                    mtp.discardPrelaunchedDraft(
                        detachedStates: outcomes.compactMap { o in
                            o.metadata.assistantState.map { (o.metadata.id, $0) }
                        })
                }
                if let state = metadata.assistantState {
                    (mtp.drafter as? any CBv2MTPDeviceOutcomeSpeculating)?.dropSpeculation(
                        requestState: state)
                    mtp.releaseDetachedAssistantState(state)
                }
                finishRequest(id, reason: finishReason)
            } else {
                if let state = metadata.assistantState {
                    mtp.restoreAssistantState(state, for: id)
                }
                let hiddenColumn =
                    (outcome.siblingBranch2 && confirmed == siblingAt + 1)
                    ? k
                    : CBv2MTPHiddenIndex.carryColumn(
                        targetOutputIndex: confirmed - 1, draftDepth: k)
                if !speculationHandledEarly,
                    let speculator = mtp.drafter as? any CBv2MTPDeviceOutcomeSpeculating,
                    let state = metadata.assistantState
                {
                    let specSibAware =
                        (mtp.drafter as? any CBv2MTPSiblingFlagProvider)?
                        .speculationSupportsSibling(requestState: state) == true
                    let sibSpecOK =
                        (specSibAware == verify.hasSiblingFlag)
                        || (!isSiblingRound && !specSibAware)
                    let matchesDeviceExact =
                        sibSpecOK
                        && confirmed == accepted + 1 && committedDraftCount == accepted
                        && ((outcome.siblingBranch2 && hiddenColumn == k && accepted == siblingAt)
                            || (!outcome.siblingBranch2 && hiddenColumn == accepted))
                        && accepted <= k && !verify.hasAcceptMask
                        && !verify.settlesGrammar && metadata.freeSpan == nil
                        && kept[accepted] == outcome.targets[hiddenColumn]
                    if matchesDeviceExact {
                        speculator.confirmSpeculation(
                            acceptedDrafts: accepted, carryTokenIsTarget: true,
                            requestState: state)
                    } else {
                        speculator.dropSpeculation(requestState: state)
                    }
                }
                // Shortlist coverage gate: hand the accepted position's
                // target top-K ids to the next draft only when their
                // probability mass (packet tail, parts-per-million) clears
                // the threshold; otherwise the draft falls back to the full
                // head for that round.
                var carryShortlist: MLXArray?
                if let shortlistIDs = verify.shortlistIDs {
                    let massBase = draftCount + verify.rows.count * targetWidth
                    let mass = host[massBase + batchIndex * targetWidth + hiddenColumn]
                    if mass >= Self.mtpShortlistMassThresholdPPM {
                        carryShortlist = shortlistIDs[batchIndex, hiddenColumn]
                    }
                }
                let previousTopTwoMargin: Double? = policyTopTwoHost.map { values in
                    let base =
                        (batchIndex * targetWidth + hiddenColumn) * 2
                    return Double(values[base] - values[base + 1])
                }
                mtp.storeCarry(
                    id: id, token: kept[confirmed - 1],
                    hidden: verify.lastHidden[
                        batchIndex ..< (batchIndex + 1),
                        hiddenColumn ..< (hiddenColumn + 1), 0...],
                    shortlist: carryShortlist,
                    previousTopTwoMargin: previousTopTwoMargin,
                    needsHistoryTransition: mtp.tracksPersistentHistory,
                    tokensCount: rec.tokens.count,
                    kvOffset: rec.numComputedTokens)
            }
        }

        // Verify rows emitted tokens without passing through the sampler;
        // drop their configured row state so the next ordinary sample
        // reconfigures from confirmed history (exact penalty counts and
        // per-request RNG step indices).
        if !outcomes.isEmpty {
            sampler.mtpRoundDidCommit(requestIDs: outcomes.map { $0.metadata.id })
            activationLine = activationWindow?.committedLine(
                distinctRows: round.finalizedVerifyIDs.count)
        }

        // Rejected suffixes advanced eager device offsets past host truth.
        if anyRejected
            && (membershipChanged
                || !Self.mtpCanSkipEagerCompositionStale(mtp: mtp, backend: backend))
        {
            eagerCompositionStale = true
        }
        return false
    }

    func mtpAllowsDeviceOutcomeSpeculation(_ verify: CBv2MTPRoundInFlight.Verify) -> Bool {
        guard verify.rows.count == 1,
            verify.k > 0,
            !verify.hasAcceptMask,
            verify.shortlistIDs == nil,
            !verify.settlesGrammar,
            verify.rows[0].freeSpan == nil,
            let rec = scheduler.record(for: verify.rows[0].id),
            rec.request.tokenConstraint == nil,
            rec.request.reasoningBudget == nil,
            rec.request.stopStrings.isEmpty,
            rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            rec.request.maxTokens - rec.generatedTokenCount > verify.k + 1
        else { return false }
        return true
    }

    func mtpSpeculateDeviceOutcomeAfterVerify(
        _ verify: CBv2MTPRoundInFlight.Verify, driver mtp: CBv2MTPRoundDriver,
        earlyContext: MLXArray?
    ) {
        guard CBv2MTPPostVerifyOverlap.enabled,
            Self.mtpPostVerifySpeculationEnabled,
            !(verify.skippedDrafter && Self.mtpLookupSkipDSparkEnabled)
                || Self.mtpLookupSpecEnabled,
            nativeShutdownState == nil,
            mtpAllowsDeviceOutcomeSpeculation(verify),
            let speculator = mtp.drafter as? any CBv2MTPDeviceOutcomeSpeculating,
            let state = verify.rows[0].assistantState
        else { return }
        let k = verify.k
        let draftTokens = verify.acceptancePacket[0 ..< k].reshaped([1, k])
        let targetTokens = verify.acceptancePacket[k ..< (2 * k + 1)].reshaped([1, k + 1])
        let nextDraftDepth =
            mtp.usesBurstDepth
            ? mtp.nextBurstDepth(for: verify.rows[0].id)
            : (mtp.config.fixedDraftTokens ?? mtp.config.maxDraftTokens)
        guard nextDraftDepth > 0 else { return }
        let nextRoundAllowsSibling: Bool = {
            guard nextDraftDepth == 2 || nextDraftDepth == 3,
                mtp.config.acceptance == .exact,
                mtp.config.verificationMode == .rectangularExact,
                PagedAttentionKernel.partitionTargetThreadgroups == 0,
                (model as? any CBv2MTPDynamicTreeVerifying)?
                    .supportsDynamicTreeVerify(rows: nextDraftDepth + 1) == true,
                let rec = scheduler.record(for: verify.rows[0].id),
                rec.request.positionState == nil,
                rec.request.sampling.topLogprobs == 0,
                !CBv2MTPVerifyPenalties.appliesAny(rec.request.sampling),
                rec.request.sampling.logitBias.isEmpty,
                let rows = kvStates[verify.rows[0].id]
            else { return false }
            let liveRows = rows.compactMap { $0 }
            return !liveRows.isEmpty
                && liveRows.allSatisfy {
                    $0.supportsSiblingVerification(appending: nextDraftDepth + 1)
                }
        }()
        let roots = CBv2MTPLookupSpeculation.$exactAfterLookup.withValue(
            verify.skippedDrafter && Self.mtpLookupSpecMode == 2
        ) {
            CBv2MTPSiblingVerifySpeculation.$verifyUsedSiblingFlag.withValue(verify.hasSiblingFlag)
            {
                CBv2MTPSiblingVerifySpeculation.$roundAllowsSiblingDraft.withValue(
                    nextRoundAllowsSibling
                ) {
                    if let earlyContext, let projector = speculator as? any CBv2MTPEarlyProjecting {
                        return projector.speculateNextRound(
                            targetTokens: targetTokens, targetHidden: verify.lastHidden,
                            draftTokens: draftTokens, depth: k, draftDepth: nextDraftDepth,
                            requestState: state, earlyContext: earlyContext)
                    }
                    return speculator.speculateNextRound(
                        targetTokens: targetTokens,
                        targetHidden: verify.lastHidden,
                        draftTokens: draftTokens,
                        depth: k,
                        draftDepth: nextDraftDepth,
                        requestState: state)
                }
            }
        }
        guard !roots.isEmpty else { return }
        do {
            try withSpeculativeCommandBuffers {
                try withError { fault in
                    asyncEval(roots)
                    try fault.check()
                }
            }
        } catch {
            speculator.dropSpeculation(requestState: state)
        }
    }

    func makeDeferredMTPPostFinalizeCompletion(
        id: CBv2RequestID,
        promptTokens: Int,
        confirmedComputed: Int,
        confirmedGenerated: Int,
        historyArrays: [MLXArray],
        forwardShapes: CBv2ForwardShapeStep?,
        wallStarted: UInt64,
        readbackDone: UInt64
    ) -> () -> Void {
        { [self] in
            forwardShapes?.complete(
                wallNanos: readbackDone >= wallStarted ? readbackDone - wallStarted : nil)
            releaseMTPHistoryEvents(historyArrays)
            if kvStates[id] != nil && scheduler.running.contains(where: { $0.id == id }) {
                refreshProgressLease(
                    id: id,
                    promptTokens: promptTokens,
                    computedTokens: confirmedComputed,
                    generatedTokens: confirmedGenerated,
                    now: config.clock.now())
            }
        }
    }
}
