// EngineLoopV2+MTP.swift
//
// Orchestrates one MTP engine step. Eligibility and planning, graph
// construction, finalize-time acceptance, and controller measurement live in
// focused sibling extensions. MTP steps never use compiled decode or chain.

import Foundation
import MLX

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

        let buildStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        let work = mtpPrepareRoundWork(
            plan, driver: mtp, demoteAllRounds: demoteAllRounds,
            launchNanos: wallStartedNanos)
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
                "v2.mtp.prepare", seconds: CFAbsoluteTimeGetCurrent() - buildStart)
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

            let graphStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            let graph = try CBv2NativePagedMTPWork.withConstruction(pagedMTPWork) {
                try mtpBuildRoundGraph(work, driver: mtp, launchNanos: wallStartedNanos)
            }
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.build", seconds: CFAbsoluteTimeGetCurrent() - graphStart)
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
                    uniqueKeysWithValues: completed.map {
                        ($0.rec.id, $0.start ..< ($0.start + $0.count))
                    }),
                wallStartedNanos: wallStartedNanos)
            step.logprobSegments = graph.logprobSegments
            step.logitDiagnostics = graph.diagnostics
            step.recurrentEvaluations = graph.recurrentEvaluations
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
            // Co-submit only immutable work. Scope the handle to this verify,
            // including on submission failure, cancellation and fallback.
            var earlyContext: MLXArray?
            if CBv2MTPPostVerifyOverlap.enabled,
                let verify = graph.verify, verify.k == 2 || verify.k == 3, !verify.skippedDrafter,
                Self.mtpPostVerifySpeculationEnabled, nativeShutdownState == nil,
                verify.rows.count == 1, !verify.hasAcceptMask,
                verify.shortlistIDs == nil, verify.constraintLogits == nil,
                verify.rows[0].freeSpan == nil, let state = verify.rows[0].assistantState,
                let projector = mtp.drafter as? any CBv2MTPEarlyProjecting,
                let projected = projector.projectVerifyFeatures(
                    verify.lastHidden, depth: verify.k, requestState: state)
            {
                earlyContext = projected
                evaluationTargets.append(projected)
            }
            retainNativeWork(
                evaluationTargets,
                owners: [step]
                    + graph.committedObservationRows.map { $0.assistantState as AnyObject }
                    + (graph.verify?.rows.compactMap { $0.assistantState.map { $0 as AnyObject } }
                        ?? []))
            try requireNativeWork()
            let submitStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            try withError { fault in
                asyncEval(evaluationTargets)
                try fault.check()
            }
            evaluationTargets.removeAll(keepingCapacity: false)
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.asyncEval.submit", seconds: CFAbsoluteTimeGetCurrent() - submitStart)
            }
            pagedMTPWork?.publish()
            try nativeWorkSubmitted()
            if let verify = graph.verify {
                mtpSpeculateDeviceOutcomeAfterVerify(
                    verify, driver: mtp, earlyContext: earlyContext)
            }
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.launch.total", seconds: CFAbsoluteTimeGetCurrent() - buildStart)
            }
            step.nativeRootIDs = nativeShutdownState?.rootIDs(since: nativeMark) ?? []
            // After the round's own submission and root set: the next round's
            // head fold runs on the GPU behind this verification while the
            // host reads the acceptance back. The head state owns its arrays.
            // Only where the committed tokens are the window's target tokens
            // (`verify.targetTokens`): not under typical acceptance (accepted
            // drafts need not be the target's) nor for a grammar-verified row
            // (its committed prefix is re-sampled under the grammar); a free
            // span's targets are already masked.
            if let verify = graph.verify, !verify.rows.isEmpty, !verify.hasAcceptMask,
                let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
                Self.mtpPrefoldsWindow(
                    rows: verify.rows.count, perRowCommit: stateful.commitsAcceptedPrefixPerRow),
                verify.rows.allSatisfy({ row in
                    row.assistantState != nil
                        && Self.mtpPrefoldsRow(
                            constrained: scheduler.record(for: row.id)?.request
                                .tokenConstraint != nil,
                            freeSpan: row.freeSpan != nil)
                })
            {
                let prefoldStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
                let targets: [MLXArray]?
                if verify.rows.count == 1, let state = verify.rows[0].assistantState {
                    targets = stateful.prefoldVerifyWindow(
                        targetHidden: verify.lastHidden, targetTokens: verify.targetTokens,
                        draftTokens: verify.draftIDs, requestState: state)
                } else {
                    let states = verify.rows.compactMap(\.assistantState)
                    targets =
                        states.count == verify.rows.count
                        ? stateful.prefoldVerifyWindows(
                            targetHidden: verify.lastHidden, targetTokens: verify.targetTokens,
                            draftTokens: verify.draftIDs, requestStates: states)
                        : nil
                }
                if let targets {
                    // The round is already submitted: never unwind it from
                    // here. Unsubmitted, the fold runs with the next round.
                    if (try? requireNativeWork()) != nil {
                        asyncEval(targets)
                        _ = try? nativeWorkSubmitted()
                    }
                    mtp.recordPrefoldWindow()
                }
                if CBv2StepProfiler.enabled {
                    CBv2StepProfiler.record(
                        "v2.mtp.prefold", seconds: CFAbsoluteTimeGetCurrent() - prefoldStart)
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
