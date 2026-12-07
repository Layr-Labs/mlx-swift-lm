// EngineLoopV2+MTPFinalize.swift
//
// Finalize-time target-authoritative acceptance, streaming, and KV rollback.

import Foundation
import MLX

extension EngineLoopV2 {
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

    /// Runs at the step's existing host-sync boundary after ordinary sampled
    /// rows finalize and before deferred KV releases.
    func finalizeMTPRound(_ step: CBv2InFlightStep) {
        guard let mtp, let round = step.mtpRound else { return }
        // Assistant history and carries keep views of these arrays after this
        // finished step; they need not keep its Metal event.
        defer {
            releaseMTPHistoryEvents(
                round.committedObservationArrays + [round.seedHidden].compactMap { $0 }
                    + (round.verify.map { [$0.draftIDs, $0.lastHidden] } ?? []))
        }
        var nativeCommitHeld = false
        if let tracking = nativeShutdownState {
            guard tracking.beginCommit() else { return }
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
            let start = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            asyncEval(maintenance)
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.step.history.maintenance",
                    seconds: CFAbsoluteTimeGetCurrent() - start)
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
                    seedPolicyTopTwo = round.seedPolicyTopTwoValues?.asArray(Float.self)
                })
            else { return }
            if seedPolicyTopTwo != nil { CBv2CoreInstrumentation.recordHostSync() }
            if let tracking = nativeShutdownState {
                guard tracking.beginCommit() else { return }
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
            let prefillTopTwo = round.prefillCarryTopTwoValues?.asArray(Float.self)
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

        guard let verify = round.verify else { return }
        let k = verify.k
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
        let acceptanceStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        defer {
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.finalize.after.acceptance",
                    seconds: CFAbsoluteTimeGetCurrent() - acceptanceStart)
            }
        }
        guard
            completedNativeReadback({
                host = verify.acceptancePacket.asArray(Int32.self)
                CBv2CoreInstrumentation.recordHostSync()
                policyTopTwoHost = verify.policyTopTwoValues?.asArray(Float.self)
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
        else { return }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.acceptance.readback", seconds: CFAbsoluteTimeGetCurrent() - acceptanceStart)
        }
        if policyTopTwoHost != nil { CBv2CoreInstrumentation.recordHostSync() }
        if let tracking = nativeShutdownState {
            guard tracking.beginCommit() else { return }
            nativeCommitHeld = true
        }
        let draftCount = verify.rows.count * k
        let targetWidth = 1 + k
        // Typical acceptance appends its [B, k] mask after every other part.
        let acceptBase: Int? =
            verify.hasAcceptMask
            ? draftCount + verify.rows.count * targetWidth
                + (verify.shortlistIDs != nil ? verify.rows.count * targetWidth : 0)
            : nil
        var anyRejected = false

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
                round.deferredAssistantReleases.append(state)
            }
            anyRejected = true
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
            if let span = metadata.freeSpan {
                while accepted < k, targets[accepted] == drafts[accepted],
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
            let committed = (0 ..< targetWidth).map { $0 < accepted ? drafts[$0] : targets[$0] }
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
            if targets[..<naturalEmitted].contains(Int(CBv2NonFiniteLogits.invalidTarget)) {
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
                    naturalEmitted: naturalEmitted))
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
            guard let prefixes = sampledPrefixes else { return }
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
                        else { return }
                        hostLoan = loan
                        if nativeCommitHeld {
                            tracking.endCommit()
                            nativeCommitHeld = false
                        }
                    }
                    let text = detokenizer?.push([token]) ?? ""
                    if let tracking = nativeShutdownState {
                        guard tracking.beginCommit() else { return }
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
                            try evaluations[0].commit(keepPositions: confirmed)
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
            if rejected > 0 {
                for sequence in metadata.storageRows { sequence.rollback(rejected) }
                anyRejected = true
            }
            for sequence in metadata.storageRows { sequence.commitSpeculativeWrite() }
            let committedDraftCount = min(accepted, max(0, confirmed - 1))
            // A round whose drafts were copied from the context does not train
            // the depth policy's acceptance estimates.
            var copiedRound = false
            if confirmed > 0, let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
                let state = metadata.assistantState
            {
                copiedRound = stateful.roundUsesCopiedDrafts(state)
                // Target KV/recurrent truth is committed first. The assistant
                // receives only accepted draft inputs and their trusted target
                // hidden rows; every speculative head suffix is discarded.
                stateful.finalizeRound(
                    requestState: state,
                    confirmedInputTokens: 1 + committedDraftCount,
                    committedDraftTokens: verify.draftIDs[
                        batchIndex ..< batchIndex + 1,
                        0 ..< committedDraftCount],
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
            let wantsLogprobs = rec.request.sampling.topLogprobs > 0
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
            if hasStopStrings {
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

            let observedAccepted = min(accepted, confirmed)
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
            mtp.recordRound(
                drafted: k, accepted: observedAccepted, emitted: confirmed)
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
            }

            if let finishReason {
                if let state = metadata.assistantState {
                    mtp.releaseDetachedAssistantState(state)
                }
                finishRequest(id, reason: finishReason)
            } else {
                if let state = metadata.assistantState {
                    mtp.restoreAssistantState(state, for: id)
                }
                // No inline deadline check: an MTP row that just confirmed
                // tokens is making progress and its decode lease is refreshed
                // in `refreshProgressLeases` (run at the end of the enclosing
                // `finalize`, after this round). Lease expiry is evaluated
                // centrally in `processLeaseExpiry` — identical typed-terminal
                // semantics to the ordinary decode path.
                let hiddenColumn = CBv2MTPHiddenIndex.carryColumn(
                    targetOutputIndex: confirmed - 1, draftDepth: k)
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
        }

        // Rejected suffixes advanced eager device offsets past host truth.
        if anyRejected {
            eagerCompositionStale = true
        }
    }
}
