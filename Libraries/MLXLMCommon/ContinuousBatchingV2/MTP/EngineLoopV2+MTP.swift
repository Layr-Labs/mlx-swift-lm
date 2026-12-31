// EngineLoopV2+MTP.swift
//
// Orchestrates one MTP engine step. Eligibility and planning, graph
// construction, finalize-time acceptance, and controller measurement live in
// focused sibling extensions. MTP steps never use compiled decode or chain.

import Foundation
import MLX

/// Only a successful device submission can acknowledge an already computed
/// proposal. The assistant owns that receipt with the ephemeral prefold.
package protocol CBv2SubmittedPrefolds: AnyObject {
    func acknowledgeSubmittedPrefolds(_ states: [any CBv2MTPRequestState])
    func hasSubmittedPrefolds(_ states: [any CBv2MTPRequestState]) -> Bool
}

/// One request's second draft can go to the device as soon as its round is read, before the
/// engine counts and sends the tokens and plans the next round.
package protocol CBv2MTPSecondDraftFirst: CBv2MTPRequestStatefulDrafter {
    var submitsSecondDraftFirst: Bool { get }
    /// The next round's second draft behind its first, for a round just finalized; nil where that
    /// round most likely won't take it. The round takes it over or drops it with its head row.
    func secondDraftTargets(requestState: any CBv2MTPRequestState) -> [MLXArray]?
}

package enum CBv2ThreeRowPrefold {
    package static let enabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_B3_EARLY_MOE"] == "1"
    package struct Scope: Sendable {
        package let graphEvents: CBv2MTPGraphEvents?
    }
    @TaskLocal package static var scope: Scope?
    package static var active: Bool { scope != nil }

    static func permits(
        rows: Int, depth: Int, exact: Bool, serial: Bool, prefill: Bool,
        perRow: Bool, copied: Bool, constrained: Bool
    ) -> Bool {
        rows == 3 && depth == 1 && exact && !serial && !prefill && perRow
            && !copied && !constrained
    }
}

/// Whether a draft step that was already submitted stays out of the target's submission.
///
/// MLX keeps every array handed to `asyncEval` alive until that submission has finished on the
/// GPU, also one that was evaluated before. Handed over with the target, the drafter's stored
/// keys and values are therefore held through all of its layers, and the next draft pass, which
/// is encoded in that time, copies them whole instead of appending in place. The step's own
/// submission has them in flight already, so the target's needs none of them. The same goes for a
/// drafter's caches that nothing was appended to since it last handed them out: the second draft
/// pass is encoded right behind the first step's submission.
package enum CBv2MTPDraftsSubmittedOnce {
    /// `DARKBLOOM_QWEN4_MTP_DRAFTS_SUBMITTED_ONCE=1`; off unless it is exactly `1`.
    static let environmentKey = "DARKBLOOM_QWEN4_MTP_DRAFTS_SUBMITTED_ONCE"
    static let enabledInProcess =
        ProcessInfo.processInfo.environment[environmentKey] == "1"
    /// Tests only (nil: the process's setting).
    nonisolated(unsafe) static var override: Bool?
    package static var active: Bool { override ?? enabledInProcess }
}

enum CBv2PrefoldSubmission {
    static let enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_JOIN_B3_PREFOLD"] == "1"

    // A failure must keep the normal draft submit available. Verification
    // has already been submitted and may not unwind from this optional work.
    static func confirmed(submit: () throws -> Void, record: () throws -> Void) -> Bool {
        do {
            try submit()
            try record()
            return true
        } catch {
            return false
        }
    }

    static func qualifies(
        rows: Int, depth: Int, exact: Bool, serial: Bool, includesPrefill: Bool
    ) -> Bool {
        rows == 3 && depth == 1 && exact && !serial && !includesPrefill
    }

    static func join(
        submitted: Bool, batched: Bool, copied: @autoclosure () -> Bool
    ) -> Bool {
        submitted && batched && !copied()
    }
}

extension EngineLoopV2 {

    /// Whether a one-request round's window may be folded into the head
    /// ahead of finalize: an unconstrained row, or a row inside a free span.
    static func mtpPrefoldsRow(constrained: Bool, freeSpan: Bool) -> Bool {
        !constrained || freeSpan
    }

    /// Whether a round's verify window may be folded ahead: one row, or a
    /// cohort whose rows each commit their own accepted prefix. The fold
    /// picks each row's next proposal at that row's own acceptance; a common
    /// committed width can keep fewer rows, which leaves the proposal off
    /// its position (tokens unchanged, acceptance lost).
    static func mtpPrefoldsWindow(rows: Int, perRowCommit: Bool) -> Bool {
        rows == 1 || perRowCommit
    }

    /// Execute a plan containing MTP work. Graph construction includes seed
    /// decodes, frozen-KV drafting, target-authoritative verification, ordinary
    /// decode neighbors, and per-request prefill chunks.
    func executeMTPRound(_ plan: CBv2StepPlan) throws -> CBv2InFlightStep? {
        try requireNativeWork()
        let nativeMark = nativeShutdownState?.rootMark ?? 0
        guard let mtp else { return try executeMixed(plan) }
        let shapes = beginForwardShapeStep()
        defer { endForwardShapeStep(shapes) }
        let wallStartedNanos = DispatchTime.now().uptimeNanoseconds
        launchClockNanos = wallStartedNanos
        defer { launchClockNanos = 0 }

        // A per-row reserve retry can demote a round after the step-global
        // preflight. Demote all round rows so the target still sees one L=1
        // batch, and refund every speculative suffix before graph build.
        let demoteAllRounds = plan.assignments.contains { assignment in
            guard let k = mtp.roundMark(for: assignment.id) else { return false }
            return assignment.numTokens != 1 + k
        }
        if demoteAllRounds {
            mtpRecordSchedulerDemotions(plan)
        }

        let buildStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        var work = mtpPrepareRoundWork(
            plan, driver: mtp, demoteAllRounds: demoteAllRounds,
            launchNanos: wallStartedNanos)
        if layerSlicingModel != nil, !pendingPrefillSlices.isEmpty {
            let continuations = pendingPrefillSlices.sorted {
                String(describing: $0.key) < String(describing: $1.key)
            }
            for (id, pending) in continuations {
                guard let rec = scheduler.record(for: id), rec.status == .running,
                    scheduler.layerSlicedPrefillPending.contains(id),
                    pending.owns(rec), !rec.isPaused, !rec.cancelRequested,
                    kvStates[id] != nil
                else { continue }
                work.append(
                    CBv2MTPRowWork(
                        rec: rec, start: pending.start, count: pending.count,
                        samples: pending.chunkSamples, isDecode: false, isSeed: false,
                        carry: nil, historyCarry: nil, isSliceContinuation: true))
            }
        }
        guard !work.isEmpty else {
            // Undo optimistic scheduler advances before pending samples can
            // block waiting admission.
            _ = nativeCommit { scheduler.rollback(plan) }
            return nil
        }
        let pagedMTPWork: CBv2NativePagedMTPWork?
        do {
            pagedMTPWork = try CBv2NativePagedMTPWork.make(
                backend: backend, states: kvStates, work: work, driver: mtp)
        } catch let refusal as CBv2StepScratchRefusal {
            // Nothing was built: hand every consumed carry back so the
            // deferred rows resume exactly where they stood.
            _ = nativeCommit {
                for row in work {
                    if let carry = row.carry { mtp.restoreConsumedCarry(carry, for: row.rec.id) }
                }
            }
            throw refusal
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.prepare", seconds: lmWallTimeNow() - buildStart)
        }
        do {
            // Timing stamps mirror `executeMixed`: admission was stamped in
            // `mtpPrepareRoundWork` (before `ensureKVState`); solo prefill
            // chunks are stamped inside `mtpBuildRoundGraph`, where each row's
            // multimodal input is already bound (MTP rounds never pack). Only
            // the decode-shaped one-token prompt chunk is stamped here: one
            // compare per decode row, no lookup, no allocation.
            for row in work where row.isDecode && row.start < row.rec.request.promptTokens.count {
                row.rec.stampPrefillChunkLaunch(
                    tokens: 1, packed: false, vision: false, stripe: false,
                    launchNanos: wallStartedNanos)
            }

            let graphStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
            let adjacent = CBv2MTPCopyPrefixScope.Adjacent()
            // A consumed prefix (including a miss) leaves the next round free
            // to pair again. Untouched models retain their normal prefetch.
            let consumingPair = pendingMTPCopyPrefix?.isAdjacent == true
            let graph = try CBv2MTPCopyPrefixScope.$adjacent.withValue(adjacent) {
                try CBv2NativePagedMTPWork.withConstruction(pagedMTPWork) {
                    try mtpBuildRoundGraph(work, driver: mtp, launchNanos: wallStartedNanos)
                }
            }
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.build", seconds: lmWallTimeNow() - graphStart)
            }
            scheduler.markPendingSamples(ids: graph.sampledRows)
            if let verify = graph.verify {
                scheduler.markPendingSamples(
                    counts: verify.rows.map { (id: $0.id, count: 1 + verify.k) })
            }
            mtp.recordSeedSteps(graph.seedRows.count)

            let completed = work.filter { $0.rec.prefillSlice == nil }
            let step = CBv2InFlightStep(
                assignments: completed.map { (id: $0.rec.id, numTokens: $0.count) },
                participants: Set(work.map(\.rec.id)),
                sampledRows: graph.sampledRows,
                sampledTokens: graph.sampledTokens,
                sampledReadback: graph.sampledReadback,
                evalTargets: graph.prefillEvalTargets,
                computedRanges: Dictionary(
                    uniqueKeysWithValues:
                        completed
                        .filter { !graph.unfinishedSliceIDs.contains($0.rec.id) }
                        .map { ($0.rec.id, $0.start ..< ($0.start + $0.count)) }),
                wallStartedNanos: wallStartedNanos)
            step.logprobSegments = graph.logprobSegments
            step.logitDiagnostics = graph.diagnostics
            step.recurrentEvaluations = graph.recurrentEvaluations
            step.promptPieceBoundaries = graph.promptPieceBoundaries
            if hybridPrefixCache != nil || completeCheckpointCapture != nil {
                step.recurrentCheckpointChunkSizes = Dictionary(
                    uniqueKeysWithValues: work.map { ($0.rec.id, $0.rec.plannedPrefillChunkSize) })
            }
            if graph.verify != nil || !graph.seedRows.isEmpty
                || !graph.committedObservationRows.isEmpty
            {
                step.mtpRound = CBv2MTPRoundInFlight(
                    verify: graph.verify,
                    seedRows: graph.seedRows,
                    seedHidden: graph.seedHidden,
                    seedPolicyTopTwoValues: graph.seedPolicyTopTwoValues,
                    committedObservationRows: graph.committedObservationRows,
                    committedObservationArrays: graph.committedObservationArrays,
                    prefillCarries: graph.prefillCarries,
                    prefillCarryTopTwoValues: graph.prefillCarryTopTwoValues)
            }
            step.forwardShapes = shapes
            step.nativePagedMTPWork = pagedMTPWork
            // Capture historical target windows before any later step can mutate
            // their rings. The settled assistant is attached after its real
            // observation fence; this boundary never snapshots speculative state.
            let historicalRoots = try prepareHistoricalCheckpoints(step)
            var evaluationTargets =
                graph.asyncEvalTargets + historicalRoots + (pagedMTPWork?.evaluationTargets ?? [])
            var owners: [AnyObject] = [step]
            if adjacent.started {
                owners.append(adjacent)
                evaluationTargets.append(contentsOf: adjacent.extraRoots)
                if let prefix = adjacent.prefix {
                    evaluationTargets.append(contentsOf: prefix.evaluationRoots)
                }
            }
            // Co-submit only immutable work. Scope the handle to this verify,
            // including on submission failure, cancellation and fallback.
            var earlyContext: MLXArray?
            if CBv2MTPPostVerifyOverlap.enabled,
                let verify = graph.verify, verify.k == 2 || verify.k == 3, !verify.skippedDrafter,
                Self.mtpPostVerifySpeculationEnabled, nativeShutdownState == nil,
                mtpAllowsDeviceOutcomeSpeculation(verify),
                let state = verify.rows[0].assistantState,
                let projector = mtp.drafter as? any CBv2MTPEarlyProjecting,
                let projected = projector.projectVerifyFeatures(
                    verify.lastHidden, depth: verify.k, requestState: state)
            {
                earlyContext = projected
                evaluationTargets.append(projected)
            }
            retainNativeWork(
                evaluationTargets,
                owners: owners
                    + graph.committedObservationRows.map { $0.assistantState as AnyObject }
                    + (graph.verify?.rows.compactMap { $0.assistantState.map { $0 as AnyObject } }
                        ?? []))
            try requireNativeWork()
            let submitStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
            try withError { fault in
                asyncEval(evaluationTargets)
                try fault.check()
            }
            evaluationTargets.removeAll(keepingCapacity: false)
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.asyncEval.submit", seconds: lmWallTimeNow() - submitStart)
            }
            pagedMTPWork?.publish()
            try nativeWorkSubmitted()
            if let verify = graph.verify {
                mtpSpeculateDeviceOutcomeAfterVerify(
                    verify, driver: mtp, earlyContext: earlyContext)
                mtpDraftAhead(verify, driver: mtp)
            }
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.launch.total", seconds: lmWallTimeNow() - buildStart)
            }
            step.nativeRootIDs = nativeShutdownState?.rootIDs(since: nativeMark) ?? []
            if graph.verify == nil {
                pendingMTPCopyPrefix = nil
            } else if let prefix = adjacent.prefix, let prediction = adjacent.prediction,
                let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                !verify.hasAcceptMask, !verify.settlesGrammar, verify.logprobs == nil,
                verify.diagnostics.isEmpty, verify.rows[0].id == prediction.id,
                prefix.requestID == prediction.id, prefix.expectedTokens == prediction.tokens,
                prefix.expectedPosition == prediction.position,
                let kvState = kvStates[prediction.id],
                Self.positionOffset(kvState) == prediction.position
            {
                pendingMTPCopyPrefix = prefix
            }
            // The round that adopted a paired window hands on the lead behind it.
            if let lead = adjacent.adoptedLead, graph.verify != nil, pendingMTPCopyPrefix == nil {
                pendingMTPCopyPrefix = lead
            }
            adjacent.adoptedLead = nil
            // After the round's own submission and root set: the next round's
            // head fold runs on the GPU behind this verification while the
            // host reads the acceptance back. The head state owns its arrays.
            // Only where the committed tokens are the window's target tokens
            // (`verify.targetTokens`): not under typical acceptance (accepted
            // drafts need not be the target's) nor for a grammar-verified row
            // (its committed prefix is re-sampled under the grammar), unless it
            // follows the targets (`grammarFollowsTargets`); a free span's
            // targets are already masked.
            if let verify = graph.verify, !verify.rows.isEmpty, !verify.hasAcceptMask,
                !verify.hasSiblingFlag,
                let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
                Self.mtpPrefoldsWindow(
                    rows: verify.rows.count, perRowCommit: stateful.commitsAcceptedPrefixPerRow),
                verify.rows.allSatisfy({ row in
                    row.assistantState != nil
                        && Self.mtpPrefoldsRow(
                            constrained: !verify.grammarFollowsTargets
                                && scheduler.record(for: row.id)?.request
                                    .tokenConstraint != nil,
                            freeSpan: row.freeSpan != nil)
                })
            {
                let prefoldStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
                let targets: [MLXArray]?
                if verify.rows.count == 1, let state = verify.rows[0].assistantState {
                    targets = stateful.prefoldVerifyWindow(
                        targetHidden: verify.lastHidden, targetTokens: verify.targetTokens,
                        draftTokens: verify.draftIDs, requestState: state)
                } else {
                    let states = verify.rows.compactMap(\.assistantState)
                    func fold() -> [MLXArray]? {
                        guard states.count == verify.rows.count else { return nil }
                        if verify.k == 1, states.count == 3, verify.usedRectangularTarget,
                            mtp.config.acceptance == .exact,
                            let selection = verify.prefoldSelection,
                            let source = stateful as? any CBv2Accept3Source
                        {
                            return source.prefoldAccept3(
                                targetHidden: verify.lastHidden, targetTokens: verify.targetTokens,
                                draftTokens: verify.draftIDs, requestStates: states,
                                selection: selection)
                        }
                        return stateful.prefoldVerifyWindows(
                            targetHidden: verify.lastHidden, targetTokens: verify.targetTokens,
                            draftTokens: verify.draftIDs, requestStates: states)
                    }
                    if CBv2ThreeRowPrefold.enabled, states.count == 3,
                        verify.logprobs == nil, verify.diagnostics.isEmpty,
                        !verify.settlesGrammar, verify.shortlistIDs == nil,
                        verify.policyTopTwoValues == nil,
                        CBv2ThreeRowPrefold.permits(
                            rows: verify.rows.count, depth: verify.k,
                            exact: mtp.config.acceptance == .exact,
                            serial: !verify.usedRectangularTarget,
                            prefill: verify.includesAssistantPrefill,
                            perRow: stateful.commitsAcceptedPrefixPerRow,
                            copied: states.contains { stateful.roundUsesCopiedDrafts($0) },
                            constrained: verify.rows.contains { row in
                                guard let r = scheduler.record(for: row.id)?.request else {
                                    return true
                                }
                                return r.tokenConstraint != nil || row.freeSpan != nil
                                    || r.multimodal != nil || r.positionState != nil
                                    || r.sampling.temperature != 0 || r.sampling.topLogprobs != 0
                                    || !r.sampling.logitBias.isEmpty
                                    || CBv2MTPVerifyPenalties.appliesAny(r.sampling)
                            })
                    {
                        let scope = CBv2ThreeRowPrefold.Scope(
                            graphEvents: verify.activationWindow?.graphEvents)
                        targets = CBv2ThreeRowPrefold.$scope.withValue(scope) { fold() }
                    } else {
                        targets = fold()
                    }
                }
                if let targets {
                    // The round is already submitted: never unwind it from
                    // here. Unsubmitted, the fold runs with the next round.
                    if (try? requireNativeWork()) != nil {
                        if CBv2PrefoldSubmission.enabled, verify.rows.count == 3,
                            let source = stateful as? any CBv2SubmittedPrefolds
                        {
                            if let handle = retainNativeWork(targets, owners: []) {
                                step.nativeRootIDs.append(handle)
                            }
                            let confirmed = CBv2PrefoldSubmission.confirmed(
                                submit: {
                                    try withError { fault in
                                        asyncEval(targets)
                                        try fault.check()
                                    }
                                },
                                record: { try self.nativeWorkSubmitted() })
                            if confirmed {
                                source.acknowledgeSubmittedPrefolds(
                                    verify.rows.compactMap(\.assistantState))
                            } else {
                                let line = "CBV2_B3_PREFOLD_SUBMIT_FAILED_V1 rows=3\n"
                                try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
                            }
                        } else {
                            asyncEval(targets)
                            _ = try? nativeWorkSubmitted()
                        }
                    }
                    mtp.recordPrefoldWindow()
                }
                if CBv2StepProfiler.enabled {
                    CBv2StepProfiler.record(
                        "v2.mtp.prefold", seconds: lmWallTimeNow() - prefoldStart)
                }
            }
            // The paired window's last layer runs behind this round's result, in
            // the time the host needs to read it back, not beside the round. It
            // is the same window, so nothing further ahead is started.
            let pairTail = adjacent.tail
            adjacent.tail = nil
            // What the pair lead below waits for: this round's result, or the
            // paired window's last layer where that runs in the same gap.
            var leadAfter = graph.verify?.targetTokens
            if let pairTail, let prediction = adjacent.prediction,
                let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                !verify.hasAcceptMask, !verify.settlesGrammar, verify.logprobs == nil,
                verify.diagnostics.isEmpty, verify.rows[0].id == prediction.id,
                let kvState = kvStates[prediction.id],
                Self.positionOffset(kvState) == prediction.position,
                (try? requireNativeWork()) != nil,
                let built = pairTail(verify.targetTokens),
                built.prefix.requestID == prediction.id,
                built.prefix.expectedTokens == prediction.tokens,
                built.prefix.expectedPosition == prediction.position
            {
                if let handle = retainNativeWork(built.roots, owners: [built.prefix]) {
                    step.nativeRootIDs.append(handle)
                }
                do {
                    try withError { fault in
                        asyncEval(built.roots)
                        try fault.check()
                    }
                    _ = try? nativeWorkSubmitted()
                    pendingMTPCopyPrefix = built.prefix
                    leadAfter = built.roots.first ?? leadAfter
                } catch {
                    // Not adopted: the next round runs the whole window itself.
                }
            }
            // A lead handed on above may still lack its last layers
            // (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_LATE`). Only now is it known that
            // the window before it was adopted, so a lead that was dropped never
            // gets here. They run behind this round's result. Without them the
            // lead is dropped: nothing is staged, so the next round pairs from
            // layer 0 and no miss is counted.
            if let lead = pendingMTPCopyPrefix, lead.awaitsLateLayers {
                pendingMTPCopyPrefix = nil
                if let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                    !verify.hasAcceptMask, verify.rows[0].id == lead.requestID,
                    let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                    (try? requireNativeWork()) != nil,
                    let whole = targetProvider.cbv2FinishMTPPairLead(
                        lead, after: verify.targetTokens)
                {
                    if let handle = retainNativeWork(whole.evaluationRoots, owners: [whole]) {
                        step.nativeRootIDs.append(handle)
                    }
                    do {
                        try withError { fault in
                            asyncEval(whole.evaluationRoots)
                            try fault.check()
                        }
                        _ = try? nativeWorkSubmitted()
                        pendingMTPCopyPrefix = whole
                    } catch {
                        // Dropped, as above.
                    }
                }
            }
            // Pair lead (ArthurOstapenko, 948da374 and 2e3b1fe9): the first
            // recurrent layers of the two copied windows after the paired one, for
            // the pass after next, which then starts behind them with both
            // windows. They read the paired window's states only, write no K/V,
            // and never run a last layer or a head. The next round needs the
            // paired window's layer 38 first, so the lead waits for it here.
            let pairLeadLayers =
                (mtp.model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPPairLeadLayers ?? 0
            if pairLeadLayers > 0, adjacent.started, let source = pendingMTPCopyPrefix,
                source.isAdjacent, let leadAfter,
                let prediction = adjacent.prediction, source.requestID == prediction.id,
                let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                verify.rows[0].id == prediction.id,
                let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                let assistantState = verify.rows[0].assistantState,
                let record = scheduler.record(for: prediction.id),
                // This round's four tokens, the paired window's and the lead's eight.
                record.generatedTokenCount + 16 <= record.request.maxTokens,
                let first = predictor.predictCopyVerifyWindow(
                    requestState: assistantState, depth: 3, ahead: 2),
                let second = predictor.predictCopyVerifyWindow(
                    requestState: assistantState, depth: 3, ahead: 3),
                first.count == 4, second.count == 4,
                !(source.expectedTokens + first + second).contains(where: {
                    record.request.stopTokens.contains($0)
                }),
                (try? requireNativeWork()) != nil,
                let lead = targetProvider.cbv2BuildMTPPairLead(
                    requestID: prediction.id, first: first, second: second, source: source,
                    sortMinimumAssignments: mtp.drafter.verifySortMinimumAssignments,
                    after: leadAfter)
            {
                if let handle = retainNativeWork(lead.evaluationRoots, owners: [lead]) {
                    step.nativeRootIDs.append(handle)
                }
                do {
                    try withError { fault in
                        asyncEval(lead.evaluationRoots)
                        try fault.check()
                    }
                    _ = try? nativeWorkSubmitted()
                    source.pairLead = lead
                } catch {
                    // Not handed on: the pass after next starts at layer 0.
                }
            }
            // If the next round is expected to pair, start only its first
            // recurrent layers: it can adopt those and still pair. Nothing is
            // started in a round that computed a paired window itself, so at most
            // one window is ever ahead of the one being verified.
            let pairFill: Int? = {
                // The pair lead takes the filler's place.
                guard pairLeadLayers == 0,
                    !adjacent.started, CBv2MTPCopyPrefixScope.pairFillLayers > 0,
                    let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                    let state = verify.rows[0].assistantState,
                    let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                    predictor.copyPairingArmsNext(requestState: state),
                    let record = scheduler.record(for: verify.rows[0].id),
                    // This round's four tokens, then the paired round's eight.
                    record.generatedTokenCount + 12 <= record.request.maxTokens
                else { return nil }
                return CBv2MTPCopyPrefixScope.pairFillLayers
            }()
            // Speculatively pre-run target leading recurrent layers (0..1,
            // including layer 1's resident PLE recurrent state) of the
            // predicted next long-match copy window while the host reads
            // acceptance back and plans. With more than three layers
            // (`DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LAYERS`) attention layers are
            // included: they write K/V past the frontier of the window in
            // flight, through views that leave every row cursor where it is.
            // On any mismatch the next round discards it with zero rollback.
            if let verify = graph.verify, verify.rows.count == 1, !verify.hasAcceptMask,
                !adjacent.started, pairFill != nil || !consumingPair,
                !verify.settlesGrammar, verify.logprobs == nil,
                verify.diagnostics.isEmpty,
                CBv2DeferredHostFill.current == nil,
                mtp.config.acceptance == .exact,
                mtp.config.verificationMode != .serialTarget,
                logitDiagnostic == nil,
                let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                targetProvider.cbv2MTPCopyPrefixEnabled,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                let assistantState = verify.rows[0].assistantState,
                // A staged single prefix would keep the next round from pairing,
                // except the short one (`pairFill`).
                pairFill != nil || !predictor.copyPairingArmsNext(requestState: assistantState),
                let record = scheduler.record(for: verify.rows[0].id),
                record.generatedTokenCount + 1 + verify.k < record.request.maxTokens,
                record.request.tokenConstraint == nil,
                record.request.multimodal == nil,
                record.request.positionState == nil,
                record.request.sampling.temperature == 0,
                record.request.sampling.topLogprobs == 0,
                record.request.sampling.logitBias.isEmpty,
                !CBv2MTPVerifyPenalties.appliesAny(record.request.sampling),
                let nextTokens = predictor.predictNextCopyVerifyWindow(
                    requestState: assistantState, depth: verify.k),
                nextTokens.count == 1 + verify.k,
                !record.request.stopTokens.contains(nextTokens[0]),
                let kvState = kvStates[verify.rows[0].id],
                let recurrentState = recurrentStates[verify.rows[0].id],
                let stateIndices = Optional(
                    CBv2MTPCopyPrefixScope.$fillLayers.withValue(pairFill) {
                        targetProvider.cbv2MTPCopyPrefixStateIndices
                    }),
                !stateIndices.isEmpty,
                let detachedEvaluation = recurrentState.makeDetachedFullAcceptPrefixEvaluation(
                    layerIndices: stateIndices)
            {
                let expectedPosition = Self.positionOffset(kvState)
                // The bank is still bound to this round's rows.
                let prefixCaches: [any CBv2AttendingLayerCache] =
                    pairFill == nil && targetProvider.cbv2MTPCopyPrefixAttends
                        && !eagerCompositionStale && (try? requireNativeWork()) != nil
                    ? eagerCaches(rowStates: [kvState]) : []
                let built = CBv2MTPCopyPrefixScope.$fillLayers.withValue(pairFill) {
                    targetProvider.cbv2BuildMTPCopyVerifyPrefix(
                        requestID: verify.rows[0].id,
                        tokens: nextTokens,
                        expectedPosition: expectedPosition,
                        detachedEvaluation: detachedEvaluation,
                        sortMinimumAssignments: mtp.drafter.verifySortMinimumAssignments,
                        after: verify.targetTokens,
                        caches: prefixCaches)
                }
                if let prefix = built {
                    if (try? requireNativeWork()) != nil {
                        if let handle = retainNativeWork(
                            prefix.evaluationRoots, owners: [prefix])
                        {
                            step.nativeRootIDs.append(handle)
                        }
                        var submitted = false
                        do {
                            try withError { fault in
                                asyncEval(prefix.evaluationRoots)
                                try fault.check()
                            }
                            submitted = true
                        } catch {
                            submitted = false
                        }
                        if submitted {
                            _ = try? nativeWorkSubmitted()
                            pendingMTPCopyPrefix = prefix
                        }
                    }
                }
            }
            shapes?.attach()
            return step
        } catch {
            // The graph-build/submission scope has unwound. Retire only after
            // actual drain; a failed required fence keeps all native owners.
            pagedMTPWork?.discardAfterBuildFailure()
            throw error
        }
    }
}
