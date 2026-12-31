// EngineLoopV2+MTPExecution.swift
//
// MTP row classification and lazy MLX graph construction.

import Cmlx
import Foundation
import MLX
import MLXFast

/// Fuses non-finite target invalidation (`flags[j] != 0 ? -1 : targets[j]`) and
/// `[drafts, targets]` concatenation into one op so the acceptance packet rides
/// the final target command buffer instead of splitting a tiny trailing CB.
private let cbv2MTPAcceptancePacketKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_acceptance_packet",
    inputNames: ["drafts", "targets", "flags"],
    outputNames: ["packet"],
    source: """
        const uint i = thread_position_in_grid.x;
        const uint d = uint(drafts_shape[0]) * uint(drafts_shape[1]);
        const uint t = uint(targets_shape[0]);
        if (i < d) {
            packet[i] = drafts[i];
        } else if (i < d + t) {
            const uint j = i - d;
            packet[i] = flags[j] != 0 ? -1 : targets[j];
        }
        """)

/// The impossible proposal is acceptance-only; the actual draft tensor is unchanged.
private let cbv2MTPRowLimitedPacketKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_row_limited_packet",
    inputNames: ["drafts", "targets", "flags", "rowLimit"],
    outputNames: ["packet"],
    source: """
        const uint i = thread_position_in_grid.x;
        const uint d = uint(drafts_shape[0]) * uint(drafts_shape[1]);
        const uint t = uint(targets_shape[0]);
        if (i < d) {
            const int limit = max(rowLimit[0], 1);
            packet[i] = int(i) + 1 >= limit ? -2 : drafts[i];
        } else if (i < d + t) {
            const uint j = i - d;
            packet[i] = flags[j] != 0 ? -1 : targets[j];
        }
        """)

private let cbv2MTPRowLimitedSiblingPacketKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_row_limited_sib_packet",
    inputNames: ["drafts", "targets", "flags", "rowLimit", "sibFlag"],
    outputNames: ["packet"],
    source: """
        const uint i = thread_position_in_grid.x;
        const uint d = uint(drafts_shape[0]) * uint(drafts_shape[1]);
        const uint t = uint(targets_shape[0]);
        if (i < d) {
            const int limit = max(rowLimit[0], 1);
            packet[i] = int(i) + 1 >= limit ? -2 : drafts[i];
        } else if (i < d + t) {
            const uint j = i - d;
            packet[i] = flags[j] != 0 ? -1 : targets[j];
        } else if (i == d + t) {
            packet[i] = sibFlag[0];
        }
        """)

private let cbv2MTPRowLimitedDraftsKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_row_limited_drafts", inputNames: ["drafts", "rowLimit"],
    outputNames: ["out"],
    source: """
        const uint i = thread_position_in_grid.x;
        const int limit = max(rowLimit[0], 1);
        out[i] = int(i) + 1 >= limit ? -2 : drafts[i];
        """)

private let cbv2MTPSkipDoubleSubmitEnabled: Bool = CBv2MTPEnv.bool(
    "DARKBLOOM_CBV2_MTP_SKIP_DOUBLE_SUBMIT", default: false)

/// One reserved cell. Only the final slice advances the prompt frontier.
package final class CBv2PrefillLayerSlice {
    // Count all target layers, not just the attention layers with KV caches.
    package static let a3bLayerCount = 40

    // On both A3B grids 320 stayed under 60 ms; 352 crossed it on the 2K grid.
    // Suffixes may also gather restored history.
    static func exceedsBudget(start: Int, width: Int) -> Bool {
        start == 0 ? width > 320 : width >= 128
    }

    let width: Int
    let diagnosticOffset: Int
    var inputs: MLXArray?
    var states: [Int: CBv2RecurrentLayerState] = [:]
    package var limit = 0
    package var next = 0
    package var attention = 0
    package var pending: (MLXArray, MLXArray, MLXArray)?

    init(width: Int, diagnosticOffset: Int = 0) {
        self.width = width
        self.diagnosticOffset = diagnosticOffset
    }

    func appendSubmissionRoots(
        _ residual: (MLXArray, MLXArray, MLXArray), recurrent: [MLXArray],
        caches: [CBv2AttendingLayerCache], to roots: inout [MLXArray]
    ) {
        roots += [residual.0, residual.1, residual.2]
        roots += recurrent
        // A seed-only neighbor won't collect the prompt's later write fence or sidecars.
        for cache in caches {
            if let paged = cache as? PagedLayerCache {
                roots += paged.innerState(suspendedPrefill: true)
            } else if let kv = cache as? KVCache {
                roots += kv.innerState()
            }
        }
    }
}

/// An assistant may omit a chain hidden only when every planned step copies.
/// The engine supplies the actual bound for a single greedy text row. Nil
/// keeps the ordinary chain, including when a request joins a cohort.
package protocol CBv2MTPCopyWindowState: CBv2MTPRequestState {
    var singleRequestCopyDepth: Int? { get set }
}

/// Only the exact, already-built singleton window can opt into an earlier
/// first layer. No token, request or MLX object survives the synchronous call.
package enum CBv2CopiedVerify {
    /// Opt-in only: `DARKBLOOM_QWEN4_MTP_COPY_PACK=1`; unset keeps the parent path.
    static let enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_PACK"] == "1"
    /// Opt-in only: `DARKBLOOM_QWEN4_VERIFY_FIRST_MIXER_SUBMIT=1`; unset keeps
    /// the parent submit order.
    private static let earlyMixer =
        ProcessInfo.processInfo.environment[
            "DARKBLOOM_QWEN4_VERIFY_FIRST_MIXER_SUBMIT"] == "1"
    @TaskLocal private static var window: ObjectIdentifier?

    package static func matches(_ tokens: MLXArray) -> Bool {
        window == ObjectIdentifier(tokens)
    }

    static func withWindow<R>(
        _ tokens: MLXArray?, roots: [MLXArray], _ body: () throws -> R
    ) throws -> R {
        // A missing or pending K buffer keeps the ordinary schedule.
        // A thrown error may consume a failed GPU event, so propagate it.
        guard let tokens, earlyMixer, let prior = roots.first(where: { $0.ndim == 4 }),
            try prior.evaluatedBufferInfo() != nil
        else { return try body() }
        return try $window.withValue(ObjectIdentifier(tokens), operation: body)
    }

    /// Direct-copy draft steps already returned one host-created Int32 each.
    /// Read only available backing, never evaluate a lazy view or wait on a
    /// proposal. A miss keeps the original concatenation and submission order.
    static func pack(seed: Int32, drafts: [MLXArray]) throws -> MLXArray? {
        guard (1 ... 3).contains(drafts.count) else { return nil }
        return try withError { fault -> MLXArray? in
            var ids = [seed]
            ids.reserveCapacity(1 + drafts.count)
            for token in drafts {
                guard token.dtype == .int32, token.ndim == 1, token.dim(0) == 1,
                    let info = try token.evaluatedBufferInfo(), info.isRowContiguous,
                    info.dataOffset == 0, info.dataElements == 1, info.allocatedBytes >= 4,
                    let data = mlx_array_data_int32(token.ctx)
                else { return nil }
                ids.append(withExtendedLifetime(token) { data.pointee })
            }
            let packed = MLXArray(ids, [1, ids.count])
            try fault.check()
            guard packed.ndim == 2, packed.dim(0) == 1, packed.dim(1) == ids.count,
                packed.dtype == .int32
            else { return nil }
            return packed
        }
    }
}

struct CBv2MTPRowWork {
    let rec: CBv2ScheduledRequest
    let start: Int
    let count: Int
    let samples: Bool
    let isDecode: Bool
    let isSeed: Bool
    /// Non-nil for verify rows: the consumed carry.
    let carry: CBv2MTPCarry?
    /// Verify-produced carry transition that must prime assistant history
    /// before this target-only row processes the carry token.
    let historyCarry: CBv2MTPCarry?
    /// Synthetic continuation row for a layer-sliced prompt chunk (Q14).
    var isSliceContinuation: Bool = false
    /// The row reads two prompt pieces, the first this long
    /// (`CBv2StepPlan.firstPromptPieceTokens`).
    var firstPieceTokens: Int? = nil
}

struct CBv2MTPGraphBuild {
    let sampledRows: [CBv2RequestID]
    let sampledTokens: MLXArray?
    /// `sampledTokens` plus their non-finite flags (`CBv2NonFiniteLogits`).
    let sampledReadback: MLXArray?
    /// Non-sampling prefill handles retained by the in-flight step.
    let prefillEvalTargets: [MLXArray]
    let asyncEvalTargets: [MLXArray]
    let diagnostics: [CBv2LogitDiagnosticPacket]
    let logprobSegments: [CBv2StepLogprobs]
    let verify: CBv2MTPRoundInFlight.Verify?
    let seedRows: [(id: CBv2RequestID, decodeIndex: Int)]
    let seedHidden: MLXArray?
    let seedPolicyTopTwoValues: MLXArray?
    let recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation]
    let promptPieceBoundaries: [CBv2RequestID: CBv2PromptPieceBoundary]
    /// Prompt chunks still mid-slice after this step (no computed-range
    /// publication yet).
    let unfinishedSliceIDs: Set<CBv2RequestID>
    let committedObservationRows: [CBv2MTPRoundInFlight.CommittedObservationRow]
    /// The observed token and hidden arrays (and carries), all evaluation
    /// targets of this step.
    let committedObservationArrays: [MLXArray]
    let prefillCarries: [(id: CBv2RequestID, hidden: MLXArray)]
    let prefillCarryTopTwoValues: MLXArray?
}

extension EngineLoopV2 {

    /// Record only the assignments the scheduler demoted. Known capacity
    /// reasons retain their provenance; an unclassified width mismatch means
    /// the reservation changed after MTP planning and is one step-level race.
    func mtpRecordSchedulerDemotions(_ plan: CBv2StepPlan) {
        guard let mtp else { return }
        var sawReservationRace = false
        for assignment in plan.assignments {
            guard let k = mtp.roundMark(for: assignment.id),
                assignment.numTokens != 1 + k
            else { continue }
            switch plan.speculationFallbacks[assignment.id] {
            case .tokenBudget: mtp.recordSkip("token_budget")
            case .kvHeadroom: mtp.recordSkip("kv_headroom")
            case nil: sawReservationRace = true
            }
        }
        if sawReservationRace {
            mtp.recordControllerFallback("step_reservation_race")
        }
    }

    func mtpPrepareRoundWork(
        _ plan: CBv2StepPlan,
        driver mtp: CBv2MTPRoundDriver,
        demoteAllRounds: Bool,
        launchNanos: UInt64
    ) -> [CBv2MTPRowWork] {
        if demoteAllRounds { mtp.discardPrelaunchedDraft() }
        // Native page growth evaluates real buffers. Resolve it BEFORE the
        // metadata commit, then classify only successful rows under that lock.
        var preparedNativeRows: Set<CBv2RequestID>?
        if (backend as? PagedKVBackend)?.nativeModelBinding != nil {
            var ready = Set<CBv2RequestID>()
            for (id, _) in plan.assignments {
                guard let rec = scheduler.record(for: id) else { continue }
                rec.stampAdmission(launchNanos: launchNanos)
                if ensureKVState(rec) != nil { ready.insert(id) }
            }
            preparedNativeRows = ready
        }
        if let tracking = nativeShutdownState { guard tracking.beginCommit() else { return [] } }
        defer { nativeShutdownState?.endCommit() }
        var work: [CBv2MTPRowWork] = []
        work.reserveCapacity(plan.assignments.count)

        for (id, assignedTokens) in plan.assignments {
            if let preparedNativeRows, !preparedNativeRows.contains(id) { continue }
            guard let rec = scheduler.record(for: id) else { continue }
            mtp.registerTargetOnlyMedia(rec.request)
            // Admission stamp BEFORE `ensureKVState`, mirroring
            // `executeMixed`: a capacity-requeued row is then already
            // stamped, so its next waiting→running crossing counts as a
            // re-admission on both launch paths (same `readmissions`).
            rec.stampAdmission(launchNanos: launchNanos)
            guard CBv2StepProfiler.time("v2.mtp.prepare.kv", { ensureKVState(rec) }) != nil
            else { continue }
            var count = assignedTokens
            var preserveHistorySeed = false

            if let k = mtp.roundMark(for: id) {
                if demoteAllRounds {
                    if count == 1 + k { scheduler.rollbackComputed(id: id, tokens: k) }
                    count = 1
                    if mtp.tracksPersistentHistory {
                        preserveHistorySeed = true
                    } else {
                        mtp.invalidateCarry(id)
                    }
                } else if count == 1 + k, let carry = mtp.consumeCarry(for: id) {
                    work.append(
                        CBv2MTPRowWork(
                            rec: rec, start: rec.numComputedTokens - count, count: count,
                            samples: true, isDecode: false, isSeed: false,
                            carry: carry, historyCarry: nil, isSliceContinuation: false))
                    continue
                } else if count == 1 + k {
                    // A marked assignment without a consumable carry demotes
                    // exactly like the scheduler's headroom retry.
                    scheduler.rollbackComputed(id: id, tokens: k)
                    count = 1
                    preserveHistorySeed = mtp.tracksPersistentHistory
                }
            }

            // Mirror executeMixed's row classification. MTP decode-shaped
            // work stays eager; final-token image spans remain prefill work.
            let start = rec.numComputedTokens - count
            let samples = rec.numComputedTokens == rec.effectiveTokenCount
            let finalTokenIsImageSpan =
                multimodalByID[id]?.containsSpan(at: rec.tokens.count - 1) ?? false
            let isDecode =
                count == 1 && samples && start == rec.tokens.count - 1 && !finalTokenIsImageSpan
            work.append(
                CBv2MTPRowWork(
                    rec: rec, start: start, count: count, samples: samples,
                    isDecode: isDecode,
                    isSeed:
                        isDecode && (mtp.isSeedMarked(id) || preserveHistorySeed),
                    carry: nil,
                    historyCarry: mtp.pendingHistoryCarry(for: id),
                    isSliceContinuation: false,
                    firstPieceTokens: plan.firstPromptPieceTokens.flatMap {
                        count > $0 ? $0 : nil
                    }))
        }
        return work
    }

    func mtpBuildRoundGraph(
        _ work: [CBv2MTPRowWork], driver mtp: CBv2MTPRoundDriver, launchNanos: UInt64
    ) throws -> CBv2MTPGraphBuild {
        var cacheInnerState: [MLXArray] = []
        var logprobSegments: [CBv2StepLogprobs] = []
        var diagnostics: [CBv2LogitDiagnosticPacket] = []
        var unfinishedSliceIDs = Set<CBv2RequestID>()

        // Plain and seed rows share one eager [B, 1] target batch. Seed rows
        // retain the pre-norm hidden; logits remain identical to plain eager.
        let singleVerify = work.count == 1 && work[0].carry != nil
        let decodeRows: [CBv2MTPRowWork] = singleVerify ? [] : work.filter(\.isDecode)
        let hasDecodeCompany = !decodeRows.isEmpty || work.contains { $0.carry != nil }
        var decodeSampled: MLXArray?
        var decodeNonFinite: MLXArray?
        var seedRows: [(id: CBv2RequestID, decodeIndex: Int)] = []
        var seedHidden: MLXArray?
        var seedPolicyTopTwoValues: MLXArray?
        var recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation] = [:]
        var promptPieceBoundaries: [CBv2RequestID: CBv2PromptPieceBoundary] = [:]
        var committedObservationRows: [CBv2MTPRoundInFlight.CommittedObservationRow] = []
        var committedObservationEvalTargets: [MLXArray] = []
        var observationsTransferred = false
        defer {
            if !observationsTransferred {
                // Keep detached owners alive until the engine fences already
                // submitted work, then retires the failed cohort explicitly.
                _ = nativeCommit {
                    for observation in committedObservationRows {
                        mtp.restoreAssistantState(observation.assistantState, for: observation.id)
                    }
                }
            }
        }

        @discardableResult
        func observeCommittedTarget(
            row: CBv2MTPRowWork, tokens: MLXArray, hidden: MLXArray,
            firstPiece: (tokens: MLXArray, hidden: MLXArray)? = nil
        ) throws -> Bool {
            guard
                let state = try mtpTakeHistoryState(
                    for: row.rec, range: row.start ..< row.start + row.count)
            else { return false }
            retainNativeWork([], owners: [state])
            let observationDrafter = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
            func retainObservationFence() {
                if let observationDrafter,
                    observationDrafter.requiresCommittedObservationFence
                {
                    committedObservationEvalTargets.append(
                        contentsOf: observationDrafter.evaluationTargets(for: state))
                }
            }
            if let carry = row.historyCarry {
                // The carry's hidden row is the position before this row's first.
                mtp.observeCommittedTarget(
                    id: row.rec.id,
                    observation: CBv2MTPCommittedTargetObservation(
                        tokens: MLXArray([Int32(carry.token)]).reshaped([1, 1]),
                        hidden: carry.hidden),
                    startingAt: row.start - 1,
                    detachedState: state)
                retainObservationFence()
                committedObservationEvalTargets.append(carry.hidden)
            }
            func observe(_ tokens: MLXArray, _ hidden: MLXArray, _ range: Range<Int>) {
                mtp.observeCommittedTarget(
                    id: row.rec.id,
                    observation: CBv2MTPCommittedTargetObservation(
                        tokens: tokens, hidden: hidden),
                    startingAt: range.lowerBound,
                    detachedState: state)
                observationDrafter?.observeCommittedHostTokens(
                    row.rec.tokens[range], startingAt: range.lowerBound,
                    requestState: state)
                retainObservationFence()
                // Both arrays are evaluated with this step, so history's views of
                // them drop the step's Metal event at finalize.
                committedObservationEvalTargets.append(contentsOf: [tokens, hidden])
            }
            var start = row.start
            if let firstPiece {
                let end = start + firstPiece.tokens.dim(1)
                observe(firstPiece.tokens, firstPiece.hidden, start ..< end)
                // The second piece moves the history on, so the first one's
                // checkpoint takes its (lazy) copy here.
                if promptPieceBoundaries[row.rec.id] != nil {
                    promptPieceBoundaries[row.rec.id]!.assistant =
                        (observationDrafter as? any CBv2MTPPrefixCheckpointDrafter)?
                        .capturePrefixCheckpoint(requestState: state, targetInputCount: end)
                }
                start = end
            }
            observe(tokens, hidden, start ..< row.start + row.count)
            committedObservationRows.append(
                .init(id: row.rec.id, assistantState: state))
            return true
        }
        if !decodeRows.isEmpty {
            let inputs = MLXArray(decodeRows.map { Int32($0.rec.tokens[$0.start]) })
                .reshaped([decodeRows.count, 1])
            var caches = eagerCaches(rowStates: decodeRows.map { kvStates[$0.rec.id]! })
            let diagnosticOffsets =
                logitDiagnostic == nil
                ? nil
                : decodeRows.map {
                    Self.positionOffset(kvStates[$0.rec.id]!)
                }
            var diagnosticTopTwo: (ids: MLXArray, values: MLXArray)?
            let logits: MLXArray
            let hidden: MLXArray?
            // Real hidden rows only. In the opt-in mixed path media uses the
            // ordinary target forward, then logits return to ORIGINAL sampler
            // row order. No zero/duplicate media hidden-state placeholders.
            let hiddenSourceIndices = decodeRows.indices.filter {
                !mtp.requiresTargetOnlyMedia(decodeRows[$0].rec.request)
            }
            let hiddenIndex = Dictionary(
                uniqueKeysWithValues:
                    hiddenSourceIndices.enumerated().map { ($0.element, $0.offset) })
            let recurrentTarget = (mtp.model as? any CBv2RecurrentMTPSteppableModel).flatMap {
                $0.recurrentStateSpec == nil ? nil : $0
            }
            if hiddenSourceIndices.count != decodeRows.count {
                var rowLogits = [MLXArray?](repeating: nil, count: decodeRows.count)
                if !hiddenSourceIndices.isEmpty {
                    let rows = hiddenSourceIndices.map { decodeRows[$0] }
                    let selected = inputs[MLXArray(hiddenSourceIndices.map(Int32.init))]
                    let groupCaches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
                    let output: (logits: MLXArray, lastHidden: MLXArray)
                    if let recurrentTarget {
                        output = try mtpRecurrentForwardWithHidden(
                            rows: rows, tokens: selected, caches: groupCaches,
                            model: recurrentTarget, cacheInnerState: &cacheInnerState,
                            recurrentEvaluations: &recurrentEvaluations)
                    } else {
                        output = try checkedModelForward(phase: Self.mtpDecodePhase(rows)) {
                            mtp.model.forwardWithHidden(tokens: selected, caches: groupCaches)
                        }
                    }
                    hidden = output.lastHidden
                    for (index, source) in hiddenSourceIndices.enumerated() {
                        rowLogits[source] = output.logits[index ..< index + 1, 0..., 0...]
                    }
                    cacheInnerState.append(contentsOf: eagerCacheInnerState(groupCaches))
                } else {
                    hidden = nil
                }
                let mediaIndices = decodeRows.indices.filter { hiddenIndex[$0] == nil }
                let rows = mediaIndices.map { decodeRows[$0] }
                let selected = inputs[MLXArray(mediaIndices.map(Int32.init))]
                let groupCaches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
                let output =
                    recurrentTarget == nil
                    ? try checkedModelForward(phase: Self.mtpDecodePhase(rows)) {
                        model.forward(tokens: selected, caches: groupCaches)
                    }
                    : try mtpRecurrentTargetOnlyDecode(
                        rows: rows, tokens: selected, caches: groupCaches,
                        cacheInnerState: &cacheInnerState,
                        recurrentEvaluations: &recurrentEvaluations)
                for (index, source) in mediaIndices.enumerated() {
                    rowLogits[source] = output[index ..< index + 1, 0..., 0...]
                }
                cacheInnerState.append(contentsOf: eagerCacheInnerState(groupCaches))
                let ordered = rowLogits.map { value -> MLXArray in
                    guard let value else {
                        preconditionFailure("missing target-only media sampler row")
                    }
                    return value
                }
                logits = ordered.count == 1 ? ordered[0] : concatenated(ordered, axis: 0)
                // Providers may vend different views per call. Rebind the full
                // cohort only after retaining both groups' actual state roots.
                caches = eagerCaches(rowStates: decodeRows.map { kvStates[$0.rec.id]! })
            } else if let recurrentTarget {
                let output = try mtpRecurrentForwardWithHidden(
                    rows: decodeRows, tokens: inputs, caches: caches, model: recurrentTarget,
                    cacheInnerState: &cacheInnerState,
                    recurrentEvaluations: &recurrentEvaluations)
                logits = output.logits
                hidden = output.lastHidden
            } else {
                let output = try checkedModelForward(phase: Self.mtpDecodePhase(decodeRows)) {
                    mtp.model.forwardWithHidden(tokens: inputs, caches: caches)
                }
                logits = output.logits
                hidden = output.lastHidden
            }
            cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))
            if let capture = prefillFrontierCapture() {
                for (index, row) in decodeRows.enumerated()
                where row.start < row.rec.request.promptTokens.count {
                    capture(row.rec.id, logits[index, -1])
                }
            }
            let lastLogits = logits[0..., -1, 0...]
            // Flag the model's logits before a host sampler can mask them in place.
            decodeNonFinite = stepNonFiniteFlags(lastLogits)
            decodeSampled = sampler.sample(
                logits: lastLogits,
                params: decodeRows.map(\.rec.request.sampling),
                requestIDs: decodeRows.map(\.rec.id),
                stepIndex: stepCount,
                pendingSampledTokens: nil,
                rowContext: { decodeRows.map { Self.samplerRow($0.rec) } })
            if let stepLogprobs = sampler.takeStepLogprobs() {
                logprobSegments.append(stepLogprobs)
            }
            for (index, row) in decodeRows.enumerated() where row.isSeed {
                guard let source = hiddenIndex[index] else {
                    preconditionFailure("target-only media was incorrectly seed-marked")
                }
                seedRows.append((id: row.rec.id, decodeIndex: source))
            }
            if !seedRows.isEmpty { seedHidden = hidden }
            // The policy margin informs only a round that this plan's rows
            // could run; a batch-gated seed keeps its carry margin-free.
            if mtp.usesMarginalPolicy, !seedRows.isEmpty,
                mtp.planCanSpeculate || !mtpFeedsHistoryFromOrdinaryDecode
            {
                guard let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding else {
                    preconditionFailure("CBv2 adaptive seed target lacks top-two provider")
                }
                let vocabulary = logits.dim(-1)
                let topTwo = provider.cbv2MTPTopTwo(
                    logits.reshaped([1, decodeRows.count, vocabulary]))
                if logitDiagnostic != nil {
                    diagnosticTopTwo = (
                        topTwo.ids.reshaped([decodeRows.count, 2]),
                        topTwo.values.reshaped([decodeRows.count, 2])
                    )
                }
                let values = topTwo.values.reshaped([decodeRows.count, 1, 2]).asType(.float32)
                seedPolicyTopTwoValues =
                    hiddenSourceIndices.count == decodeRows.count
                    ? values : values[MLXArray(hiddenSourceIndices.map(Int32.init))]
            }
            if let diagnosticOffsets, let diagnostic = logitDiagnostic {
                for (index, row) in decodeRows.enumerated()
                where row.rec.id.raw == diagnostic.configuration.requestID
                    && row.rec.generatedTokenCount == diagnostic.configuration.outputIndex
                {
                    let retainedTopTwo = diagnosticTopTwo.map {
                        (ids: $0.ids[index], values: $0.values[index])
                    }
                    if let packet = makeLogitDiagnostic(
                        logits: logits[index, -1], requestID: row.rec.id,
                        outputIndex: row.rec.generatedTokenCount,
                        phase: row.start < row.rec.request.promptTokens.count
                            ? "prefill"
                            : row.isSeed ? "seed" : "plain",
                        batchIndex: index, batchSize: decodeRows.count,
                        seedToken: row.rec.tokens[row.start], cacheOffset: diagnosticOffsets[index],
                        policyTopTwo: retainedTopTwo)
                    {
                        diagnostics.append(packet)
                    }
                }
            }
            // A drafter that opts in (`stepHistoryRequiresSpeculativeStorage`)
            // takes decode rows' history only where it would take it from
            // ordinary decode (`mtpOrdinaryHistoryRows`): KV that takes
            // speculative writes, so a row that can never draft queues none.
            let storageGated =
                (mtp.drafter as? any CBv2MTPRequestStatefulDrafter)?
                .stepHistoryRequiresSpeculativeStorage == true
            for (index, row) in decodeRows.enumerated() {
                guard let hidden, let source = hiddenIndex[index] else { continue }
                if storageGated, let state = kvStates[row.rec.id],
                    !Self.mtpStorageEligible(state)
                {
                    continue
                }
                try observeCommittedTarget(
                    row: row,
                    tokens: inputs[index ..< index + 1, 0...],
                    hidden: hidden[source ..< source + 1, 0..., 0...])
            }
        }

        // Chunked prefills remain per-request [1, chunk], matching executeMixed.
        var prefillSampled: [CBv2RequestID: MLXArray] = [:]
        var prefillNonFinite: [CBv2RequestID: MLXArray] = [:]
        var prefillEvalTargets: [MLXArray] = []
        let recurrentPrefill =
            (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec != nil
        var prefillCarries: [(id: CBv2RequestID, hidden: MLXArray)] = []
        var prefillCarryTopTwo: [MLXArray] = []
        // A prompt finishing with no other row decoding decodes alone next
        // plan, where its first round's depth policy reads this margin.
        let prefillCarryMargins =
            !singleVerify && mtp.usesMarginalPolicy && decodeRows.isEmpty
            && work.filter { !$0.isDecode && $0.samples }.count == 1
        for row in work where !singleVerify && !row.isDecode && row.carry == nil {
            let rec = row.rec
            let inputs =
                rec.prefillSlice?.inputs
                ?? MLXArray(
                    rec.tokens[row.start ..< row.start + row.count].map(Int32.init)
                ).reshaped([1, row.count])
            let caches = eagerCaches(rowStates: [kvStates[rec.id]!])
            let diagnosticOffset =
                rec.prefillSlice?.diagnosticOffset
                ?? (logitDiagnostic == nil ? 0 : Self.positionOffset(kvStates[rec.id]!))
            let requirement: CBv2PrefillRequirement =
                row.samples ? .lastPositionLogits : .evaluationOnly
            let output: MLXArray
            var observedHidden: MLXArray?
            var pieces: (first: MLXArray, second: MLXArray, firstHidden: MLXArray)?
            // ONE `multimodalByID` lookup per prefill row; the span test
            // iterates spans without allocating and runs only for rows that
            // carry multimodal input. The row's prefill-chunk timing stamp
            // rides the same binding (mirrors `executeMixed`).
            let multimodal = multimodalByID[rec.id]
            let visionChunk = multimodal?.hasSpans(start: row.start, count: row.count) ?? false
            let positions = rec.request.positionState?.promptSlice(
                row.start ..< row.start + row.count)
            let sliceContinuation = pendingPrefillSlices[rec.id] != nil
            if rec.prefillSlice == nil, !sliceContinuation {
                rec.stampPrefillChunkLaunch(
                    tokens: row.count, packed: false, vision: visionChunk,
                    stripe: !visionChunk && row.count > scheduler.config.prefillChunkSize,
                    launchNanos: launchNanos)
            }
            var certified: CBv2CertifiedTokenRequest? =
                row.samples && !visionChunk && rec.prefillSlice == nil
                    && !(prefillCarryMargins && !mtp.requiresTargetOnlyMedia(rec.request))
                ? prefillCertifiedTokenRequest(for: rec)
                : nil
            var sliceFinished = true
            if let firstTokens = row.firstPieceTokens {
                flushDeferredRecurrentCommits()
                guard let model = mtp.model as? any CBv2PromptPiecesSteppableModel,
                    let evaluation = try? recurrentStates[rec.id]?.bind(),
                    let leading = evaluation.makeLeadingWindow()
                else { preconditionFailure("CBv2 prompt pieces planned for a row that has none") }
                let split = row.start + firstTokens
                func window(_ range: Range<Int>) -> MLXArray {
                    MLXArray(rec.tokens[range].map(Int32.init)).reshaped([1, range.count])
                }
                let first = window(row.start ..< split)
                let second = window(split ..< row.start + row.count)
                let firstPooledIndexBlocks: Int
                if multimodal != nil {
                    let front = mediaPromptPiece(first, start: row.start, id: rec.id)
                    let back = mediaPromptPiece(second, start: split, id: rec.id)
                    // As for that piece alone: no certified token over image rows.
                    let offered =
                        multimodal?.hasSpans(start: split, count: second.dim(1)) == true
                        ? nil
                        : certified ?? (row.samples ? prefillCertifiedTokenRequest(for: rec) : nil)
                    let forward = try CBv2CertifiedTokenRequest.$current.withValue(offered) {
                        try checkedModelForward(phase: .prefill) {
                            model.prefillPromptPieces(
                                first: front, second: back, caches: caches, leading: leading,
                                recurrentState: evaluation, requirement: requirement)
                        }
                    }
                    output = forward.output
                    certified = offered
                    firstPooledIndexBlocks = forward.firstPooledIndexBlocks
                } else {
                    let forward = try withQwen4PositionScope(ids: [rec.id], positionIds: nil) {
                        try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                            try checkedModelForward(phase: .prefill) {
                                model.forwardPromptPieces(
                                    first: first, second: second, caches: caches, leading: leading,
                                    recurrentState: evaluation, requirement: requirement)
                            }
                        }
                    }
                    output = narrowPrefillOutput(forward.logits, requirement: requirement)
                    observedHidden = forward.lastHidden
                    pieces = (first, second, forward.firstHidden)
                    firstPooledIndexBlocks = forward.firstPooledIndexBlocks
                }
                // By the requests in the step: one alone, more beside writers.
                CBv2WayCounts.took(.promptPairs, work.count)
                if multimodal != nil { CBv2WayCounts.took(.imagePromptPairs, work.count) }
                do {
                    cacheInnerState.append(contentsOf: try evaluation.evaluate())
                } catch {
                    preconditionFailure("CBv2 prompt pieces evaluation failed: \(error)")
                }
                recurrentEvaluations[rec.id] = evaluation
                if hybridPrefixCache != nil || completeCheckpointCapture != nil,
                    let layers = leading.leadingWindowStates
                {
                    promptPieceBoundaries[rec.id] = .init(
                        position: split, layers: layers,
                        pooledIndexBlocks: firstPooledIndexBlocks)
                    cacheInnerState.append(
                        contentsOf: layers.values.flatMap { [$0.conv, $0.ssm].compactMap { $0 } })
                }
            } else if row.isSliceContinuation
                || (rec.prefillSlice == nil
                    && layerSliceEligible(
                        rec: rec, hasMultimodal: visionChunk, hasPositions: positions != nil,
                        count: row.count, hasDecodeCompany: hasDecodeCompany)
                    && !mtp.requiresTargetOnlyMedia(rec.request))
            {
                let sliced = try runLayerSliceForward(
                    rec: rec, inputs: inputs, caches: caches, positionIds: positions,
                    requirement: requirement, forMTPHistory: mtp.tracksPersistentHistory,
                    start: row.start, count: row.count, chunkSamples: row.samples)
                output = sliced.output
                observedHidden = sliced.lastHidden
                cacheInnerState.append(contentsOf: sliced.roots)
                recurrentEvaluations[rec.id] = sliced.evaluation
                sliceFinished = sliced.finished
                if !sliceFinished { unfinishedSliceIDs.insert(rec.id) }
            } else if visionChunk, let multimodal {
                let forward = try multimodalChunkForward(
                    tokens: inputs, start: row.start, count: row.count,
                    id: rec.id, multimodal: multimodal, caches: caches,
                    requirement: requirement)
                output = forward.output
                cacheInnerState.append(contentsOf: forward.innerState)
                recurrentEvaluations.merge(forward.recurrent) { _, _ in
                    preconditionFailure("duplicate recurrent evaluation")
                }
            } else if mtp.requiresTargetOnlyMedia(rec.request) {
                // Text chunks/tails of a media request are ordinary target
                // work too; they cannot start a partial assistant history.
                if recurrentPrefill {
                    // Exactly `executeMixed`'s recurrent prompt chunk.
                    let forward = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                        try targetForward(
                            tokens: inputs, caches: caches, ids: [rec.id],
                            positionIds: rec.request.positionState?.promptSlice(
                                row.start ..< row.start + row.count),
                            requirement: requirement)
                    }
                    output = forward.logits
                    cacheInnerState.append(contentsOf: forward.innerState)
                    recurrentEvaluations.merge(forward.recurrent) { _, _ in
                        preconditionFailure("duplicate recurrent evaluation")
                    }
                } else {
                    output = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                        try prefillOutput(
                            tokens: inputs, inputEmbeddings: nil, caches: caches,
                            requirement: requirement)
                    }
                }
            } else if mtp.tracksPersistentHistory,
                let recurrentModel = mtp.model as? any CBv2RecurrentMTPSteppableModel,
                recurrentModel.recurrentStateSpec != nil
            {
                flushDeferredRecurrentCommits()
                guard let recurrentState = recurrentStates[rec.id] else {
                    preconditionFailure("CBv2 recurrent MTP prefill state missing")
                }
                let evaluation: CBv2RecurrentStateEvaluation
                do { evaluation = try recurrentState.bind() } catch {
                    preconditionFailure("CBv2 recurrent MTP prefill bind failed: \(error)")
                }
                let stride = scheduler.mixedPrefillLayers
                let sharing = stride > 0 && work.contains { $0.isDecode || $0.carry != nil }
                if rec.prefillSlice != nil
                    || (scheduler.canSlicePrefill(
                        rec, start: row.start, width: row.count, sharing: sharing)
                        && multimodal == nil
                        && CBv2NativePagedMTPWork.current == nil)
                {
                    let slice =
                        rec.prefillSlice
                        ?? CBv2PrefillLayerSlice(
                            width: row.count, diagnosticOffset: diagnosticOffset)
                    slice.limit = sharing ? stride : Int.max
                    evaluation.resume(slice)
                }
                let forward = try withQwen4PositionScope(ids: [rec.id], positionIds: positions) {
                    try CBv2CertifiedTokenRequest.$current.withValue(
                        evaluation.layerSlice == nil ? certified : nil
                    ) {
                        try checkedModelForward(phase: .prefill) {
                            recurrentModel.forwardWithHiddenForPrefill(
                                tokens: inputs, caches: caches, recurrentState: [evaluation],
                                positionIds: positions, requirement: requirement)
                        }
                    }
                }
                if let slice = evaluation.layerSlice, let pending = slice.pending {
                    slice.inputs = inputs
                    rec.prefillSlice = slice
                    rec.timing.prefillLayerSuspensions &+= 1
                    rec.numComputedTokens = row.start
                    // Submit with this turn's decode. Its readback is the fence;
                    // don't also synchronously eval the suspended prompt.
                    slice.appendSubmissionRoots(
                        pending, recurrent: evaluation.suspend(slice), caches: caches,
                        to: &cacheInnerState)
                    continue
                }
                rec.prefillSlice = nil
                output = narrowPrefillOutput(forward.logits, requirement: requirement)
                observedHidden = forward.lastHidden
                do {
                    cacheInnerState.append(contentsOf: try evaluation.evaluate())
                } catch {
                    preconditionFailure(
                        "CBv2 recurrent MTP prefill evaluation failed: \(error)")
                }
                recurrentEvaluations[rec.id] = evaluation
            } else if recurrentPrefill {
                let forward = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                    try targetForward(
                        tokens: inputs, caches: caches, ids: [rec.id],
                        positionIds: positions, phase: .prefill)
                }
                output = narrowPrefillOutput(forward.logits, requirement: requirement)
                cacheInnerState.append(contentsOf: forward.innerState)
                recurrentEvaluations.merge(forward.recurrent) { _, _ in
                    preconditionFailure("duplicate recurrent evaluation")
                }
            } else if mtp.tracksPersistentHistory {
                let prefill = mtp.model as? any CBv2MTPPrefillSteppableModel
                let forward = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                    try checkedModelForward(phase: .prefill) {
                        if let prefill {
                            return prefill.forwardWithHiddenForPrefill(
                                tokens: inputs, caches: caches, requirement: requirement)
                        }
                        return mtp.model.forwardWithHidden(tokens: inputs, caches: caches)
                    }
                }
                // The opt-in seam projects only the required rows already.
                // Legacy targets still return full [B,L,vocab] logits.
                output =
                    prefill == nil
                    ? narrowPrefillOutput(forward.logits, requirement: requirement)
                    : forward.logits
                observedHidden = forward.lastHidden
            } else {
                output = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                    try prefillOutput(
                        tokens: inputs, inputEmbeddings: nil, caches: caches,
                        requirement: requirement)
                }
            }
            if !sliceFinished {
                cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))
                prefillEvalTargets.append(output)
                continue
            }
            let observedPrompt =
                try observedHidden.map {
                    try observeCommittedTarget(
                        row: row, tokens: pieces?.second ?? inputs, hidden: $0,
                        firstPiece: pieces.map { ($0.first, $0.firstHidden) })
                } ?? false
            if observedPrompt, row.samples,
                let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
                let observed = committedObservationRows.last(where: { $0.id == rec.id })
            {
                // The final prompt chunk: let the drafter fold the prompt
                // history now, inside this step's evaluation (before the first
                // token is read back) rather than in the first draft round.
                committedObservationEvalTargets.append(
                    contentsOf: stateful.primeObservedPromptHistory(
                        requestState: observed.assistantState))
            }
            if let observedHidden, observedPrompt,
                row.samples, mtpSeedsCarryFromPrefill, mtpHistoryEligible(rec)
            {
                // The final prompt row's hidden produced the first token: the
                // exact pair a seed step would otherwise recompute.
                let last = observedHidden.dim(1) - 1
                prefillCarries.append(
                    (id: rec.id, hidden: observedHidden[0..., last ..< last + 1, 0...]))
                if prefillCarryMargins, certified?.isFulfilled != true,
                    let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding
                {
                    prefillCarryTopTwo.append(
                        provider.cbv2MTPTopTwo(output.reshaped([1, 1, output.dim(-1)]))
                            .values.asType(.float32))
                }
            }
            cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))
            if row.samples {
                if let certified, let tokens = certified.tokens, let flags = certified.nonFinite {
                    prefillSampled[rec.id] = tokens
                    prefillNonFinite[rec.id] = flags
                    noteCertifiedStep(certified)
                    continue
                }
                if logitDiagnostic != nil,
                    let packet = makeLogitDiagnostic(
                        logits: output[0], requestID: rec.id, outputIndex: rec.generatedTokenCount,
                        phase: "prefill", batchIndex: 0, batchSize: 1,
                        seedToken: rec.tokens[row.start + row.count - 1],
                        cacheOffset: diagnosticOffset)
                {
                    diagnostics.append(packet)
                }
                if let capture = prefillFrontierCapture() {
                    capture(rec.id, output[0])
                }
                prefillNonFinite[rec.id] = CBv2NonFiniteLogits.flags(output)
                prefillSampled[rec.id] = sampler.sample(
                    logits: output,
                    params: [rec.request.sampling],
                    requestIDs: [rec.id],
                    stepIndex: stepCount,
                    pendingSampledTokens: nil,
                    rowContext: { [Self.samplerRow(rec)] })
                if let stepLogprobs = sampler.takeStepLogprobs() {
                    logprobSegments.append(stepLogprobs)
                }
            } else {
                prefillEvalTargets.append(output)
            }
        }

        try CBv2NativePagedMTPWork.current?.finishOrdinaryConstruction()
        let verifyRows = singleVerify ? work : work.filter { $0.carry != nil }
        if verifyRows.isEmpty {
            mtp.discardPrelaunchedDraft()
            mtp.draftsAhead = nil
        }
        let verify = try mtpBuildVerifyGraph(
            verifyRows, driver: mtp, singleton: work.count == 1,
            cacheInnerState: &cacheInnerState)

        // Plain sampled tokens stay in plan order. Verify rows are finalized
        // from the target-authoritative acceptance packet instead.
        var pieces: [MLXArray] = []
        var flagPieces: [MLXArray] = []
        var sampledRows: [CBv2RequestID] = []
        var decodeIndex = 0
        if !singleVerify {
            for row in work {
                if row.isDecode {
                    pieces.append(decodeSampled![decodeIndex ..< decodeIndex + 1])
                    flagPieces.append(decodeNonFinite![decodeIndex ..< decodeIndex + 1])
                    decodeIndex += 1
                    sampledRows.append(row.rec.id)
                } else if let sampled = prefillSampled[row.rec.id] {
                    pieces.append(sampled)
                    flagPieces.append(prefillNonFinite[row.rec.id]!)
                    sampledRows.append(row.rec.id)
                }
            }
        }
        let sampledTokens: MLXArray? =
            pieces.isEmpty ? nil : (pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0))
        let sampledReadback = sampledTokens.map {
            CBv2NonFiniteLogits.readback(
                tokens: $0,
                flags: flagPieces.count == 1 ? flagPieces[0] : concatenated(flagPieces, axis: 0))
        }

        if let verify { diagnostics.append(contentsOf: verify.diagnostics) }
        var asyncEvalTargets = prefillEvalTargets
        for packet in diagnostics { asyncEvalTargets.append(contentsOf: packet.evaluationTargets) }
        if let sampledTokens { asyncEvalTargets.append(sampledTokens) }
        if let sampledReadback { asyncEvalTargets.append(sampledReadback) }
        for segment in logprobSegments {
            asyncEvalTargets.append(contentsOf: segment.evalTargets)
        }
        if let verify {
            asyncEvalTargets.append(verify.acceptancePacket)
            // The joined kernel reads the parent directly. Schedule its
            // draft view too, so it cannot retain the parent's event.
            if verify.prefoldSelection != nil { asyncEvalTargets.append(verify.draftIDs) }
            asyncEvalTargets.append(verify.lastHidden)
            if let logits = verify.constraintLogits { asyncEvalTargets.append(logits) }
            if let logprobs = verify.logprobs {
                asyncEvalTargets.append(
                    contentsOf: [logprobs.chosen, logprobs.topValues, logprobs.topIndices])
            }
            if let shortlistIDs = verify.shortlistIDs {
                asyncEvalTargets.append(shortlistIDs)
            }
            if let policyTopTwoValues = verify.policyTopTwoValues {
                asyncEvalTargets.append(policyTopTwoValues)
            }
        }
        if let seedHidden { asyncEvalTargets.append(seedHidden) }
        if let seedPolicyTopTwoValues {
            asyncEvalTargets.append(seedPolicyTopTwoValues)
        }
        let prefillCarryTopTwoValues =
            prefillCarryTopTwo.isEmpty ? nil : concatenated(prefillCarryTopTwo, axis: 0)
        if let prefillCarryTopTwoValues { asyncEvalTargets.append(prefillCarryTopTwoValues) }
        asyncEvalTargets.append(contentsOf: committedObservationEvalTargets)
        if !cacheInnerState.isEmpty {
            asyncEvalTargets.append(contentsOf: cacheInnerState)
            offsetChainEvalSteps += 1
        }

        observationsTransferred = true
        return CBv2MTPGraphBuild(
            sampledRows: sampledRows,
            sampledTokens: sampledTokens,
            sampledReadback: sampledReadback,
            prefillEvalTargets: prefillEvalTargets,
            asyncEvalTargets: asyncEvalTargets,
            diagnostics: diagnostics,
            logprobSegments: logprobSegments,
            verify: verify,
            seedRows: seedRows,
            seedHidden: seedHidden,
            seedPolicyTopTwoValues: seedPolicyTopTwoValues,
            recurrentEvaluations: recurrentEvaluations,
            promptPieceBoundaries: promptPieceBoundaries,
            unfinishedSliceIDs: unfinishedSliceIDs,
            committedObservationRows: committedObservationRows,
            committedObservationArrays: committedObservationEvalTargets,
            prefillCarries: prefillCarries,
            prefillCarryTopTwoValues: prefillCarryTopTwoValues)
    }

    /// Detach (or create) the request's persistent assistant state for one
    /// committed target observation; nil when the row owns no history. A row
    /// temporarily in a protected span retains its history. Other ineligible
    /// rows only record a prompt `range` that can leave a prefix checkpoint.
    func mtpTakeHistoryState(
        for rec: CBv2ScheduledRequest, range: Range<Int>? = nil
    ) throws -> (any CBv2MTPRequestState)? {
        guard let mtp, mtp.tracksPersistentHistory,
            mtpHistoryEligible(rec)
                || range.map({ mtpRecordsPromptHistory(rec, range: $0) }) == true
        else { return nil }
        return try mtp.takeOrMakeAssistantState(
            for: rec.id,
            maximumSequenceLength: rec.request.promptTokens.count
                + max(rec.request.maxTokens, 1),
            historicalPrefixPromptTokens: rec.request.allowsSharedPrefixCache
                && completeCheckpointCapture?.codec.assistant
                    is any CBv2HistoricalMTPPrefixCheckpointCoding
                ? rec.request.promptTokens : nil)
    }

    /// `DARKBLOOM_INKLING2_PROMPT_LOOKUP=1` enables n-gram prompt-lookup drafting (default OFF).
    private static let mtpPromptLookupFromEnvironment: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_INKLING2_PROMPT_LOOKUP", default: false)
    @TaskLocal static var mtpPromptLookupOverride: Bool? = nil
    static var mtpPromptLookupEnabled: Bool {
        mtpPromptLookupOverride ?? mtpPromptLookupFromEnvironment
    }
    /// Emit a fast-path round's committed tokens at finalize instead of after the
    /// next round is built (`DARKBLOOM_INKLING2_EARLY_EMIT`, default OFF).
    static let mtpEarlyEmitEnabled: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_INKLING2_EARLY_EMIT", default: false)
    /// Emit a terminal round's tokens and audit record before KV rollback/cleanup
    /// on the general finalize path (`DARKBLOOM_INKLING2_FINAL_EMIT_FIRST`, default OFF).
    static let mtpFinalEmitFirstEnabled: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_INKLING2_FINAL_EMIT_FIRST", default: false)

    /// `DARKBLOOM_INKLING2_PL_SPEC` (default 0 = OFF; 1/2 = opt-in) launches the drafter's
    /// post-verify speculation behind a prompt-lookup verify.
    static let mtpLookupSpecMode: Int = {
        guard let v = CBv2MTPEnv.int("DARKBLOOM_INKLING2_PL_SPEC"), (0 ... 2).contains(v) else {
            return 0
        }
        return v
    }()
    static var mtpLookupSpecEnabled: Bool { mtpLookupSpecMode > 0 }

    /// `DARKBLOOM_INKLING2_PL_SKIP_DSPARK=1` skips running DSpark on lookup hits (default OFF).
    static let mtpLookupSkipDSparkEnabled: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_INKLING2_PL_SKIP_DSPARK", default: false)
    static let mtpLookupMinN: Int = {
        if let v = CBv2MTPEnv.int("DARKBLOOM_INKLING2_PL_MIN_N") {
            return max(0, v)
        }
        return 4
    }()
    static let mtpLookupMaxN: Int = {
        guard mtpLookupMinN > 0 else { return 0 }
        if let v = CBv2MTPEnv.int("DARKBLOOM_INKLING2_PL_MAX_N") {
            return max(mtpLookupMinN, v)
        }
        return max(mtpLookupMinN, 16)
    }()
    static let mtpLookupExtendK: Int = {
        let raw = CBv2MTPEnv.int("DARKBLOOM_INKLING2_PL_EXTEND_K") ?? 3
        guard raw > 0 else { return 0 }
        return min(raw, min(7, CBv2PagedSpeculation.maxSpeculativeSpan - 1))
    }()
    static let mtpLookupExtendMinN: Int = max(
        3, CBv2MTPEnv.int("DARKBLOOM_INKLING2_PL_EXTEND_MIN_N") ?? 8)
    static let mtpLookupAgreeModeEnv: Int = {
        guard let v = CBv2MTPEnv.int("DARKBLOOM_INKLING2_PL_AGREE"), (0 ... 2).contains(v) else {
            return 0
        }
        return v
    }()
    @TaskLocal public static var mtpLookupAgreeOverride: Int? = nil
    public static var mtpLookupAgreeActive: Int { mtpLookupAgreeOverride ?? mtpLookupAgreeModeEnv }
    static let mtpLookupAgreeMinN: Int = max(
        4, CBv2MTPEnv.int("DARKBLOOM_INKLING2_PL_AGREE_MIN_N") ?? 5)
    private static let mtpSAMLookupFromEnvironment: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_INKLING2_SAM_LOOKUP", default: false)
    @TaskLocal static var mtpSAMLookupOverride: Bool? = nil
    static var mtpSAMLookupEnabled: Bool { mtpSAMLookupOverride ?? mtpSAMLookupFromEnvironment }
    nonisolated(unsafe) static let mtpLookupRowLimit = MLXArray([Int32(1 << 20)])

    /// O(1) recency-indexed intra-request suffix lookup (`CBv2PromptSuffixStore`, up to 16-gram
    /// longest match) gated by `CBv2PromptSAM.enabled` (`DARKBLOOM_INKLING2_PROMPT_SAM`), with
    /// fallback to multi-N recency-first scan when `SAM_LOOKUP=0`, `minN < 4`, or no store is
    /// passed. Strictly intra-request: never shares tokens across request IDs.
    static func mtpPromptLookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int = mtpLookupMinN, maxN: Int = mtpLookupMaxN,
        requestID: CBv2RequestID? = nil,
        store: CBv2PromptSuffixStore? = nil
    ) -> [Int]? {
        guard CBv2PromptSAM.enabled, mtpPromptLookupEnabled,
            minK > 0, maxK >= minK, minN > 0, maxN >= minN
        else {
            return nil
        }
        let agreeMode = mtpLookupAgreeActive
        let agreeMinN = mtpLookupAgreeMinN
        if mtpSAMLookupEnabled, minN >= 4, let rid = requestID, let store {
            return store.lookup(
                requestID: rid, confirmed: confirmed, carry: carry,
                minK: minK, maxK: maxK, minN: minN, maxN: maxN,
                extendMinN: mtpLookupExtendMinN,
                agreeMode: agreeMode, agreeMinUncheckedN: agreeMinN)
        }
        let confirmedCount = confirmed.count
        let needsCarry = confirmed.last != carry
        let end = confirmedCount + (needsCarry ? 1 : 0)
        let hiN = min(maxN, end - minK - 1)
        guard hiN >= minN else { return nil }
        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }
            let lastTok = tokenAt(end - 1)
            let agreeCheck2 = agreeMode >= 2 && minK >= 2
            for n in stride(from: hiN, through: minN, by: -1) {
                let firstTok = tokenAt(end - n)
                var start = end - n - minK
                var foundStart = -1
                var next0 = -1
                var next1 = -1
                var ambiguous = false
                let checkAgree = agreeMode > 0 && n < agreeMinN
                while start >= 0 {
                    if tokenAt(start + n - 1) == lastTok && tokenAt(start) == firstTok {
                        var ok = true
                        if n > 2 {
                            var j = 1
                            while j < n - 1 {
                                if tokenAt(start + j) != tokenAt(end - n + j) {
                                    ok = false
                                    break
                                }
                                j += 1
                            }
                        }
                        if ok {
                            if foundStart < 0 {
                                foundStart = start
                                if !checkAgree { break }
                                next0 = tokenAt(start + n)
                                next1 = agreeCheck2 ? tokenAt(start + n + 1) : -1
                            } else {
                                if tokenAt(start + n) != next0
                                    || (agreeCheck2 && tokenAt(start + n + 1) != next1)
                                {
                                    ambiguous = true
                                    break
                                }
                            }
                        }
                    }
                    start -= 1
                }
                if foundStart >= 0 {
                    if ambiguous { return nil }
                    let avail = end - (foundStart + n)
                    let take =
                        (n >= mtpLookupExtendMinN && maxK > minK && avail >= maxK) ? maxK : minK
                    var out: [Int] = []
                    out.reserveCapacity(take)
                    for i in 0 ..< take {
                        out.append(tokenAt(foundStart + n + i))
                    }
                    return out
                }
            }
            return nil
        }
    }

    static func mtpPromptLookup(_ confirmed: [Int], carry: Int, k: Int) -> [Int]? {
        mtpPromptLookup(confirmed, carry: carry, minK: k, maxK: k)
    }

    /// Whether a row's block proposals may be coupled: a sampled row outside
    /// any grammar. The round must also use exact target-prefix acceptance
    /// (`mtpCoupledBlockSelection`), where the emitted token is the target's
    /// draw whatever is proposed.
    static func mtpCouplesProposals(
        _ params: CBv2SamplingParams, freeSpan: Bool, constrained: Bool
    ) -> Bool {
        params.temperature >= LogitsPipelineV2.greedyEpsilon && !freeSpan && !constrained
    }

    /// The round's coupled proposals, or nil to keep the drafter's own rule
    /// (coupling off, typical acceptance, no target-prefix verify, or no row
    /// that couples). Draft index j of row r is verified against the target's
    /// draw at output index `generatedTokenCount + j`, the verify path's own
    /// step base, so the race uses exactly that draw's noise. Rows that do
    /// not couple race as greedy rows: their argmax.
    func mtpCoupledBlockSelection(
        _ rows: [CBv2MTPRowWork], rowMetadata: [CBv2MTPRoundInFlight.VerifyRow],
        driver mtp: CBv2MTPRoundDriver
    ) -> CBv2MTPBlockProposalSelection? {
        guard mtp.config.coupledProposals, mtp.targetPrefixAcceptance,
            sampler.supportsMTPTargetPrefix, mtp.config.acceptance == .exact
        else { return nil }
        var params: [CBv2SamplingParams] = []
        params.reserveCapacity(rows.count)
        var anyCoupled = false
        for (index, row) in rows.enumerated() {
            var rowParams = row.rec.request.sampling
            if Self.mtpCouplesProposals(
                rowParams, freeSpan: rowMetadata[index].freeSpan != nil,
                constrained: row.rec.request.tokenConstraint != nil)
            {
                anyCoupled = true
            } else {
                rowParams.temperature = 0
            }
            params.append(rowParams)
        }
        guard anyCoupled else { return nil }
        let sampler = self.sampler
        let requestIDs = rows.map(\.rec.id)
        let bases = rows.map(\.rec.generatedTokenCount)
        return CBv2MTPBlockProposalSelection { logits, step in
            guard logits.ndim == 2, logits.dim(0) == requestIDs.count else { return nil }
            let n = logits.dim(0)
            return sampler.mtpCoupledDraftProposal(
                logits: logits.reshaped([n, 1, logits.dim(1)]), params: params,
                requestIDs: requestIDs, stepBases: bases.map { $0 + step }
            )?.reshaped([n])
        }
    }

    private func mtpBuildVerifyGraph(
        _ verifyRows: [CBv2MTPRowWork],
        driver mtp: CBv2MTPRoundDriver,
        singleton: Bool,
        cacheInnerState: inout [MLXArray]
    ) throws -> CBv2MTPRoundInFlight.Verify? {
        guard !verifyRows.isEmpty else { return nil }
        let draftStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        let depths = Set(verifyRows.compactMap { mtp.roundMark(for: $0.rec.id) })
        precondition(depths.count == 1, "CBv2 MTP: one plan must use one uniform depth")
        var k = depths.first!
        let plannedDepth = k
        let batch = verifyRows.count
        var captures: [CBv2MTPRowCapture] = []
        var rowMetadata: [CBv2MTPRoundInFlight.VerifyRow] = []
        rowMetadata.reserveCapacity(batch)
        var assistantOwnersTransferred = false
        var stagedDraftStates: [any CBv2MTPRequestState] = []
        var consumedPrelaunched: CBv2MTPPrelaunchedDraft?
        defer {
            if !assistantOwnersTransferred {
                if let prelaunched = consumedPrelaunched, !prelaunched.evalTargets.isEmpty {
                    eval(prelaunched.evalTargets)
                }
                if !stagedDraftStates.isEmpty,
                    let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
                {
                    var discarded = Set<ObjectIdentifier>()
                    for st in stagedDraftStates
                    where discarded.insert(ObjectIdentifier(st as AnyObject)).inserted {
                        stateful.discardRound(requestState: st)
                    }
                }
                // Draft column zero may already be evaluating. Restore its
                // owner before unwinding; request retirement synchronizes and
                // calls releaseRequestState before returning capacity.
                _ = nativeCommit {
                    for row in rowMetadata {
                        if let state = row.assistantState {
                            mtp.restoreAssistantState(state, for: row.id)
                        }
                    }
                }
            }
        }
        var seedTokens: [Int32] = []
        seedTokens.reserveCapacity(batch)
        var carryHiddens: [MLXArray] = []
        carryHiddens.reserveCapacity(batch)
        // Each capture paired with the row it was gathered from, so
        // `mtpFreezeCaptures` can fence it against that row's own storage.
        var captured: [(row: CBv2SequenceKV, keys: MLXArray, values: MLXArray)] = []
        if mtp.captureLayers != nil && !mtp.usesRequestStatefulDrafter {
            captures.reserveCapacity(batch)
            captured.reserveCapacity(2 * batch)
        }

        let ahead = mtp.takeDraftsAhead(for: verifyRows, k: plannedDepth)
        for row in verifyRows {
            let state = kvStates[row.rec.id]!
            let carry = row.carry!
            let storageRows = state.compactMap { $0 }
            if let captureLayers = mtp.captureLayers, !mtp.usesRequestStatefulDrafter, ahead == nil
            {
                // Capture before target verification writes the speculative
                // columns; paged storage is fenced below before those writes.
                let fullRow = state[captureLayers.full]!
                let slidingRow = state[captureLayers.sliding]!
                precondition(
                    fullRow.absoluteOffset == carry.kvOffset,
                    "CBv2 MTP: verify row anchor \(fullRow.absoluteOffset) != carry \(carry.kvOffset)"
                )
                let fullSnapshot = fullRow.snapshot()
                let slidingSnapshot = slidingRow.snapshot()
                captures.append(
                    CBv2MTPRowCapture(
                        fullKeys: fullSnapshot.keys,
                        fullValues: fullSnapshot.values,
                        slidingKeys: slidingSnapshot.keys,
                        slidingValues: slidingSnapshot.values,
                        slidingStart: slidingRow.absoluteOffset - slidingRow.retainedCount,
                        anchor: fullRow.absoluteOffset))
                captured.append((fullRow, fullSnapshot.keys, fullSnapshot.values))
                captured.append((slidingRow, slidingSnapshot.keys, slidingSnapshot.values))
            } else {
                precondition(
                    storageRows.allSatisfy { $0.absoluteOffset == carry.kvOffset },
                    "CBv2 request-stateful MTP target KV is not aligned with its carry")
            }
            rowMetadata.append(
                CBv2MTPRoundInFlight.VerifyRow(
                    id: row.rec.id, storageRows: storageRows,
                    assistantState:
                        mtp.usesRequestStatefulDrafter
                        ? mtp.takeAssistantState(for: row.rec.id) : nil,
                    freeSpan: mtpFreeSpan(row.rec)))
            if let assistantState = rowMetadata.last?.assistantState,
                let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
            {
                retainNativeWork([], owners: [assistantState])
                try mtp.configureAssistantState(
                    assistantState, id: row.rec.id,
                    maximumSequenceLength: row.rec.request.promptTokens.count
                        + max(row.rec.request.maxTokens, 1))
                stateful.observeCommittedHostTokens(
                    [carry.token][...], startingAt: carry.kvOffset, requestState: assistantState)
            }
            seedTokens.append(Int32(carry.token))
            carryHiddens.append(carry.hidden)
        }

        let includesAssistantPrefill = rowMetadata.contains {
            $0.assistantState?.hasPendingPrefillForCostAccounting == true
        }
        if !captured.isEmpty { try mtpFreezeCaptures(captured) }
        let seedColumn = MLXArray(seedTokens, [batch, 1])
        var draftSteps: [MLXArray] = []
        draftSteps.reserveCapacity(k)
        var copiedWindow: MLXArray?
        var blockDraftIDs: MLXArray?
        var assistantEvalTargets: [MLXArray] = []
        // Draft steps submitted on their own, left out of the target's submission.
        var submittedDraftTargets: [MLXArray] = []
        var lookupHit = false
        var skippedDrafter = false
        var externalBypassRefused = false
        var lookupProposal: [Int]?
        if batch == 1, mtp.drafter is any CBv2MTPExternalDraftBypassing,
            CBv2PromptSAM.enabled,
            mtp.config.acceptance == .exact,
            verifyRows[0].rec.request.tokenConstraint == nil,
            verifyRows[0].rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            let carry = verifyRows[0].carry
        {
            if let cached = mtp.takePlannedLookup(
                id: verifyRows[0].rec.id, tokensCount: verifyRows[0].rec.tokens.count,
                carryToken: carry.token, k: k)
            {
                lookupProposal = cached
            } else {
                lookupProposal = Self.mtpPromptLookup(
                    verifyRows[0].rec.tokens, carry: carry.token, minK: k, maxK: k,
                    requestID: verifyRows[0].rec.id, store: mtp.promptSuffixStore)
            }
        }
        let roundAllowsSiblingVerify: Bool =
            batch == 1 && (k == 2 || k == 3)
            && mtp.config.acceptance == .exact
            && mtp.config.verificationMode == .rectangularExact
            && PagedAttentionKernel.partitionTargetThreadgroups == 0
            && (model as? any CBv2MTPDynamicTreeVerifying)?.supportsDynamicTreeVerify(rows: k + 1)
                == true
            && logitDiagnostic == nil
            && verifyRows[0].rec.request.sampling.topLogprobs == 0
            && verifyRows[0].rec.request.tokenConstraint == nil
            && rowMetadata[0].freeSpan == nil
            && verifyRows[0].rec.request.positionState == nil
            && verifyRows[0].rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon
            && !CBv2MTPVerifyPenalties.appliesAny(verifyRows[0].rec.request.sampling)
            && verifyRows[0].rec.request.sampling.logitBias.isEmpty
            && rowMetadata[0].storageRows.allSatisfy({
                $0.supportsSiblingVerification(appending: k + 1)
            })
        if let blockDrafter = mtp.drafter as? any CBv2MTPBatchedBlockDrafter {
            let states: [any CBv2MTPRequestState] =
                batch == 1
                ? [rowMetadata[0].assistantState!]
                : rowMetadata.map {
                    guard let st = $0.assistantState else {
                        preconditionFailure("CBv2 block MTP assistant state missing for \($0.id)")
                    }
                    return st
                }
            let rowIDs = batch == 1 ? [rowMetadata[0].id] : rowMetadata.map(\.id)
            let detached: [(CBv2RequestID, any CBv2MTPRequestState)] =
                batch == 1
                ? [(rowMetadata[0].id, states[0])]
                : zip(rowMetadata, states).map { ($0.id, $1) }
            if Self.mtpLookupSkipDSparkEnabled, let proposal = lookupProposal,
                let bypassing = blockDrafter as? any CBv2MTPExternalDraftBypassing
            {
                mtp.discardPrelaunchedDraft(detachedStates: detached)
                if bypassing.stageExternalDraftRound(
                    seedHidden: carryHiddens[0], depth: k, requestState: states[0])
                {
                    stagedDraftStates.append(states[0])
                    lookupHit = true
                    skippedDrafter = true
                    blockDraftIDs = MLXArray(proposal.map(Int32.init), [1, k])
                } else {
                    externalBypassRefused = true
                }
            }
            if !skippedDrafter {
                if let prelaunched = mtp.takePrelaunchedDraft(
                    rowIDs: rowIDs, seedTokens: seedTokens, k: k, detachedStates: detached)
                {
                    consumedPrelaunched = prelaunched
                    stagedDraftStates.append(contentsOf: states)
                    blockDraftIDs = prelaunched.draftIDs
                    assistantEvalTargets.append(contentsOf: prelaunched.evalTargets)
                    mtp.recordEarlyDraftSubmission()
                } else {
                    let seeds =
                        batch == 1
                        ? [seedColumn] : (0 ..< batch).map { seedColumn[$0 ..< $0 + 1, 0...] }
                    let ids: MLXArray
                    let coupledSelection: CBv2MTPBlockProposalSelection? =
                        (blockDrafter as? any CBv2MTPCoupledBlockDrafter) != nil
                        ? mtpCoupledBlockSelection(
                            verifyRows, rowMetadata: rowMetadata, driver: mtp)
                        : nil
                    let confirmedSpec =
                        CBv2MTPPostVerifyOverlap.enabled
                        && cbv2MTPSkipDoubleSubmitEnabled && nativeShutdownState == nil
                        && batch == 1 && coupledSelection == nil
                        && (blockDrafter as? any CBv2MTPDeviceOutcomeSpeculating)?
                            .hasConfirmedSpeculation(requestState: states[0], depth: k) == true
                    ids = CBv2MTPSiblingVerifySpeculation.$roundAllowsSiblingDraft.withValue(
                        roundAllowsSiblingVerify
                    ) {
                        if let coupled = blockDrafter as? any CBv2MTPCoupledBlockDrafter,
                            let selection = coupledSelection
                        {
                            return coupled.draftBlock(
                                tokens: seeds, hidden: carryHiddens, requestStates: states,
                                depth: k, selection: selection)
                        }
                        return blockDrafter.draftBlock(
                            tokens: seeds, hidden: carryHiddens, requestStates: states, depth: k)
                    }
                    if confirmedSpec {
                        mtp.recordEarlyDraftSubmission()
                    } else {
                        var evalTargets: [MLXArray] = [ids]
                        for st in states {
                            evalTargets.append(contentsOf: blockDrafter.evaluationTargets(for: st))
                        }
                        retainNativeWork(
                            evalTargets,
                            owners: batch == 1
                                ? [states[0] as AnyObject] : states.map { $0 as AnyObject })
                        try requireNativeWork()
                        asyncEval(evalTargets)
                        try nativeWorkSubmitted()
                        mtp.recordEarlyDraftSubmission()
                        if !(blockDrafter is any CBv2MTPDeviceOutcomeSpeculating) {
                            flushPendingMTPPostFinalize()
                        }
                        assistantEvalTargets.append(contentsOf: evalTargets)
                    }
                    if ids.ndim == 2 && ids.dim(0) == batch && ids.dim(1) == k {
                        blockDraftIDs = ids
                    } else {
                        for column in 0 ..< k { draftSteps.append(ids[0..., column]) }
                    }
                }
            }
        } else if let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter {
            mtp.discardPrelaunchedDraft()
            draftSteps.reserveCapacity(k)
            var currentTokens = (0 ..< batch).map {
                seedColumn[$0 ..< $0 + 1, 0...]
            }
            var currentHidden = carryHiddens
            var allDirect = singleton && batch == 1
            for draftIndex in 0 ..< k {
                var nextRows: [MLXArray] = []
                var nextHiddens: [MLXArray] = []
                var stepEvalTargets: [MLXArray] = []
                nextRows.reserveCapacity(batch)
                nextHiddens.reserveCapacity(batch)
                let requestStates = verifyRows.enumerated().map {
                    index, row -> any CBv2MTPRequestState in
                    guard let requestState = rowMetadata[index].assistantState else {
                        preconditionFailure(
                            "CBv2 request-stateful MTP assistant state missing for \(row.rec.id)")
                    }
                    return requestState
                }
                let shortlists = verifyRows.map { draftIndex == 0 ? $0.carry!.shortlist : nil }
                // A cohort drafts its rows together when the drafter batches
                // them (shared launches); otherwise, and for one row, per row.
                let submittedCohort =
                    CBv2PrefoldSubmission.enabled
                    && CBv2PrefoldSubmission.qualifies(
                        rows: batch, depth: plannedDepth, exact: mtp.config.acceptance == .exact,
                        serial: mtp.config.verificationMode == .serialTarget,
                        includesPrefill: includesAssistantPrefill)
                    && (stateful as? any CBv2SubmittedPrefolds)?
                        .hasSubmittedPrefolds(requestStates) == true
                let rowsStep =
                    batch > 1
                    ? stateful.draftRowsStep(
                        tokens: currentTokens, hiddens: currentHidden,
                        shortlists: shortlists, requestStates: requestStates)
                    : nil
                for index in 0 ..< batch {
                    let result: (tokens: MLXArray, hidden: MLXArray)
                    if let rowsStep {
                        result = (rowsStep.tokens[index], rowsStep.hiddens[index])
                    } else {
                        if draftIndex == 0,
                            let copyState = requestStates[index] as? any CBv2MTPCopyWindowState
                        {
                            let request = verifyRows[index].rec.request
                            copyState.singleRequestCopyDepth =
                                batch == 1 && mtp.config.acceptance == .exact
                                    && mtp.config.verificationMode != .serialTarget
                                    && request.tokenConstraint == nil && request.multimodal == nil
                                    && request.positionState == nil
                                    && request.sampling.temperature == 0
                                    && request.sampling.topLogprobs == 0
                                    && request.sampling.logitBias.isEmpty
                                    && !CBv2MTPVerifyPenalties.appliesAny(request.sampling)
                                    && logitDiagnostic == nil && !CBv2StepProfiler.enabled
                                ? plannedDepth : nil
                        }
                        result = stateful.draftStep(
                            tokens: currentTokens[index],
                            hidden: currentHidden[index],
                            shortlist: shortlists[index],
                            requestState: requestStates[index])
                    }
                    let next = result.tokens.reshaped([1])
                    nextRows.append(next)
                    nextHiddens.append(result.hidden)
                    stepEvalTargets.append(next)
                    stepEvalTargets.append(result.hidden)
                    stepEvalTargets.append(
                        contentsOf: stateful.evaluationTargets(for: requestStates[index]))
                }
                if rowsStep != nil { mtp.recordBatchedDraftStep() }
                // Publish the first mutable head-cache generation before
                // constructing a deeper generation, and every generation for a
                // drafter that opts in, so its steps run while the target graph
                // is built. This is nonblocking and joins the round's sole
                // finalize fence.
                let submitsStep =
                    batch > 1
                    || !stateful.draftStepHasNoDeviceWork(requestStates[0], planned: plannedDepth)
                if submitsStep { allDirect = false }
                var stepSubmitted = false
                if submitsStep, draftIndex == 0 || stateful.submitsEveryDraftStepEarly {
                    retainNativeWork(
                        stepEvalTargets,
                        owners: rowMetadata.compactMap { $0.assistantState.map { $0 as AnyObject } }
                    )
                    try requireNativeWork()
                    // A copied draft may replace a prepared token during draftRowsStep.
                    // Always retain these roots and include them in the round's final submit.
                    let join = CBv2PrefoldSubmission.join(
                        submitted: submittedCohort, batched: rowsStep != nil,
                        copied: requestStates.contains { stateful.roundUsesCopiedDrafts($0) })
                    if !join {
                        asyncEval(stepEvalTargets)
                        try nativeWorkSubmitted()
                        mtp.recordEarlyDraftSubmission()
                        stepSubmitted = true
                    } else if CBv2MTPActivationWindow.enabled {
                        let line = "CBV2_B3_PREFOLD_JOIN_V1 rows=3 depth=1\n"
                        try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
                    }
                }
                if stepSubmitted, CBv2MTPDraftsSubmittedOnce.active {
                    submittedDraftTargets.append(contentsOf: stepEvalTargets)
                    CBv2WayCounts.took(.draftsSubmittedOnce, batch)
                } else {
                    assistantEvalTargets.append(contentsOf: stepEvalTargets)
                }
                let stepTokens = nextRows.count == 1 ? nextRows[0] : concatenated(nextRows, axis: 0)
                draftSteps.append(stepTokens)
                currentTokens = nextRows.map { $0.reshaped([1, 1]) }
                currentHidden = nextHiddens
                if batch == 1,
                    let narrowed = stateful.narrowedDraftDepth(
                        requestState: requestStates[0], drafted: draftIndex + 1,
                        planned: plannedDepth),
                    narrowed <= draftIndex + 1
                {
                    draftSteps.removeLast(draftIndex + 1 - max(narrowed, 1))
                    break
                }
                if batch > 1,
                    let narrowed = stateful.narrowedCohortDepth(
                        requestStates: requestStates, drafted: draftIndex + 1,
                        planned: plannedDepth),
                    narrowed <= draftIndex + 1
                {
                    draftSteps.removeLast(draftIndex + 1 - max(narrowed, 1))
                    break
                }
            }
            if allDirect, draftSteps.count == plannedDepth, CBv2CopiedVerify.enabled,
                let state = rowMetadata[0].assistantState as? any CBv2MTPCopyWindowState,
                state.singleRequestCopyDepth == plannedDepth, stateful.roundUsesCopiedDrafts(state),
                !verifyRows[0].rec.cancelRequested, !verifyRows[0].rec.isPaused,
                scheduler.runningCount == 1, scheduler.waitingCount == 0,
                nativeShutdownState == nil, CBv2NativePagedMTPWork.current == nil,
                attentionPacket == nil, attentionMetadata == nil, buildingForwardShapes == nil,
                CBv2DeferredHostFill.current == nil, let pool = (backend as? PagedKVBackend)?.pool,
                !pool.usesStepOwnedAttention, pool.nativeModelBinding == nil,
                !pool.writeValidation.isFaulted, Device.defaultDevice().deviceType == .gpu
            {
                copiedWindow = try CBv2CopiedVerify.pack(seed: seedTokens[0], drafts: draftSteps)
            }
        } else if let ahead {
            draftSteps = ahead
        } else {
            let prepared = mtp.drafter.prepare(rows: captures)
            let coupled = (mtp.drafter as? any CBv2MTPCoupledStepDrafter).flatMap { drafter in
                mtpCoupledBlockSelection(verifyRows, rowMetadata: rowMetadata, driver: mtp)
                    .map { (drafter, $0) }
            }
            var draftInput = seedColumn
            var draftHidden = concatenated(carryHiddens, axis: 0)
            for draftIndex in 0 ..< k {
                let (next, nextHidden) =
                    coupled.map { drafter, selection in
                        drafter.draftStep(
                            tokens: draftInput, hidden: draftHidden, prepared: prepared,
                            step: draftIndex, selection: selection)
                    }
                    ?? mtp.drafter.draftStep(
                        tokens: draftInput, hidden: draftHidden, prepared: prepared)
                // Captures are already fenced. Overlap the read-only draft
                // with target graph construction; finalization still joins
                // this token through the acceptance packet. At depth one,
                // nextHidden is unused and need not be materialized. With
                // `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS=1` every draft step is
                // submitted as soon as it is built; off, only step zero is.
                if mtp.submitsStatelessDraftStepEarly(
                    draftIndex,
                    supportsEarlyDraftSubmission: mtp.drafter.supportsEarlyDraftSubmission)
                {
                    retainNativeWork([next, nextHidden])
                    try requireNativeWork()
                    asyncEval(next)
                    try nativeWorkSubmitted()
                    mtp.recordEarlyDraftSubmission()
                }
                draftSteps.append(next)
                draftInput = next.reshaped([batch, 1])
                draftHidden = nextHidden
            }
        }
        // Prompt lookup fallback when `PL_SKIP_DSPARK=0` (or non-bypassing block drafter):
        // replace the drafter's block with the lookup proposal; target still verifies every token.
        if !lookupHit, !externalBypassRefused, blockDraftIDs != nil, let proposal = lookupProposal {
            blockDraftIDs = MLXArray(proposal.map(Int32.init), [1, k])
            lookupHit = true
        }
        if blockDraftIDs == nil, draftSteps.count < plannedDepth {
            // A narrowed round: return the unused speculative tokens and keep
            // the round mark equal to the window's depth.
            k = draftSteps.count
            for row in verifyRows {
                scheduler.rollbackComputed(id: row.rec.id, tokens: plannedDepth - k)
                mtp.markRound(row.rec.id, k: k)
            }
        }
        if batch > 1 { CBv2WayCounts.took(.drafts, k) }
        let targetColumns =
            blockDraftIDs == nil
            ? [seedColumn] + draftSteps.map { $0.reshaped([batch, 1]) } : [seedColumn]
        let canPackTokens =
            batch == 1 && !draftSteps.isEmpty && seedColumn.ndim == 2
            && seedColumn.dim(0) == 1 && seedColumn.dim(1) == 1
            && seedColumn.dtype == .int32 && draftSteps.allSatisfy { $0.dtype == .int32 }
        let accept3: CBv2ParallelArgMax.Accept3?
        let packedTokens: MLXArray?
        let draftIDs: MLXArray
        if let blockDraftIDs {
            draftIDs = blockDraftIDs
            packedTokens = nil
            accept3 = nil
        } else if canPackTokens {
            let packed = copiedWindow ?? concatenated(targetColumns, axis: 1)
            packedTokens = packed
            draftIDs = packed[0..., 1...]
            accept3 = nil
        } else if batch == 3, k == 1, draftSteps.count == 1,
            draftSteps[0].shape == [3], draftSteps[0].dtype == .int32,
            mtp.config.acceptance == .exact, mtp.config.verificationMode != .serialTarget,
            mtp.usesRequestStatefulDrafter, !CBv2ParallelArgMax.threePairHeadEnabled,
            !CBv2ThreeRowPrefold.enabled, !CBv2PrefoldSubmission.enabled,
            let source = mtp.drafter as? any CBv2Accept3Source,
            let plan = source.accept3Plan(for: mtp.model)
        {
            accept3 = plan
            packedTokens = nil
            draftIDs = targetColumns[1]
        } else {
            packedTokens = nil
            draftIDs = stacked(draftSteps, axis: 1)
            accept3 = nil
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.draft.build", seconds: lmWallTimeNow() - draftStart)
        }

        // Windowed rows stage provisional writes; other supported storage
        // backends implement the transaction hooks as exact no-ops/rollback.
        let verifyStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        try CBv2NativePagedMTPWork.current?.beginVerification(rowMetadata, depth: k)
        for metadata in rowMetadata {
            for sequence in metadata.storageRows { sequence.beginSpeculativeWrite() }
        }

        let copyPrefixAssistantState: (any CBv2MTPRequestState)? =
            batch == 1 ? rowMetadata[0].assistantState : nil
        var hostVerifyTokens: [Int]?
        if batch == 1, let state = copyPrefixAssistantState,
            let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
            let copiedDrafts = predictor.roundCopiedHostDrafts(requestState: state, depth: k),
            copiedDrafts.count == k
        {
            hostVerifyTokens = [verifyRows[0].carry!.token] + copiedDrafts
        }

        let rowLimit: MLXArray?
        if batch == 1, k == 2 || k == 3 || k == 4,
            mtp.config.acceptance == .exact,
            mtp.config.verificationMode == .rectangularExact,
            logitDiagnostic == nil, verifyRows[0].rec.request.sampling.topLogprobs == 0,
            verifyRows[0].rec.request.tokenConstraint == nil,
            rowMetadata[0].freeSpan == nil,
            verifyRows[0].rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            !CBv2MTPVerifyPenalties.appliesAny(verifyRows[0].rec.request.sampling),
            verifyRows[0].rec.request.sampling.logitBias.isEmpty,
            let state = rowMetadata[0].assistantState,
            let provider = mtp.drafter as? any CBv2MTPVerificationRowLimitProvider
        {
            let drafterLimit = provider.verificationRowLimit(for: state)
            // The drafter's confidence says nothing about a lookup proposal.
            rowLimit = lookupHit ? Self.mtpLookupRowLimit : drafterLimit
        } else {
            rowLimit = nil
        }
        // Sibling verification: W=3 (k = 2) root fork; W=4 (k = 3) root (flag 1) or depth-1
        // (flag 2) fork. Reuses the exact per-round execution gate passed to `draftBlock` above.
        let siblingFlag: MLXArray?
        if roundAllowsSiblingVerify, !lookupHit,
            let state = rowMetadata[0].assistantState,
            let sibProvider = mtp.drafter as? any CBv2MTPSiblingFlagProvider
        {
            siblingFlag = sibProvider.verificationSiblingFlag(for: state)
        } else {
            siblingFlag = nil
        }
        let target = try CBv2MTPSiblingVerifyFlag.$current.withValue(siblingFlag.map { .init($0) })
        {
            try CBv2MTPVerificationRowLimit.$current.withValue(rowLimit.map { .init($0) }) {
                try CBv2CopiedVerify.withWindow(
                    copiedWindow, roots: assistantEvalTargets + submittedDraftTargets
                ) {
                    try mtpBuildTargetVerification(
                        columns: targetColumns, draftBlock: blockDraftIDs, rows: verifyRows,
                        driver: mtp, packedTokens: packedTokens, accept3: accept3,
                        hostVerifyTokens: hostVerifyTokens,
                        copyPrefixAssistantState: copyPrefixAssistantState)
                }
            }
        }
        cacheInnerState.append(contentsOf: target.cacheInnerState)
        cacheInnerState.append(contentsOf: assistantEvalTargets)
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.verify.build", seconds: lmWallTimeNow() - verifyStart)
        }
        if siblingFlag != nil {
            precondition(
                target.shortlist == nil && target.accept == nil,
                "CBv2 MTP sibling verification cannot combine siblingFlag with shortlist/typical-accept packets"
            )
        }
        let acceptancePacket: MLXArray
        let hasSiblingFlag = siblingFlag != nil
        if let joined = target.joined {
            precondition(!hasSiblingFlag)
            acceptancePacket = joined.packet
        } else if target.shortlist == nil, target.accept == nil, let flags = target.nonFinite,
            draftIDs.ndim == 2, draftIDs.dtype == .int32,
            target.scores.ndim == 1, target.scores.dtype == .int32,
            flags.ndim == 1, flags.dtype == .int32
        {
            let total =
                draftIDs.dim(0) * draftIDs.dim(1) + target.scores.dim(0) + (hasSiblingFlag ? 1 : 0)
            if hasSiblingFlag, let siblingFlag {
                let lim = rowLimit ?? Self.mtpLookupRowLimit
                acceptancePacket =
                    cbv2MTPRowLimitedSiblingPacketKernel(
                        [draftIDs, target.scores, flags, lim, siblingFlag],
                        grid: (total, 1, 1), threadGroup: (min(total, 256), 1, 1),
                        outputShapes: [[total]], outputDTypes: [.int32])[0]
            } else if let rowLimit {
                acceptancePacket =
                    cbv2MTPRowLimitedPacketKernel(
                        [draftIDs, target.scores, flags, rowLimit],
                        grid: (total, 1, 1), threadGroup: (min(total, 256), 1, 1),
                        outputShapes: [[total]], outputDTypes: [.int32])[0]
            } else {
                acceptancePacket =
                    cbv2MTPAcceptancePacketKernel(
                        [draftIDs, target.scores, flags],
                        grid: (total, 1, 1),
                        threadGroup: (min(total, 256), 1, 1),
                        outputShapes: [[total]],
                        outputDTypes: [.int32])[0]
            }
        } else {
            let targetScores =
                target.nonFinite.map {
                    CBv2NonFiniteLogits.invalidatingTargets(target.scores, flags: $0)
                } ?? target.scores
            let packetDrafts: MLXArray
            if let rowLimit {
                packetDrafts =
                    cbv2MTPRowLimitedDraftsKernel(
                        [draftIDs, rowLimit], grid: (k, 1, 1), threadGroup: (min(k, 256), 1, 1),
                        outputShapes: [[1, k]], outputDTypes: [.int32])[0]
            } else {
                packetDrafts = draftIDs
            }
            var packetParts = [packetDrafts.reshaped([-1]), targetScores.reshaped([-1])]
            if let shortlist = target.shortlist {
                packetParts.append(shortlist.massScaled.reshaped([-1]))
            }
            if let accept = target.accept {
                packetParts.append(accept.asType(.int32).reshaped([-1]))
            }
            if hasSiblingFlag, let siblingFlag {
                packetParts.append(siblingFlag.asType(.int32).reshaped([1]))
            }
            acceptancePacket = concatenated(packetParts, axis: 0)
        }
        assistantOwnersTransferred = true
        let targetTokens2D: MLXArray
        if target.nonFinite != nil {
            let draftCount = batch * k
            let scoreCount = batch * (1 + k)
            targetTokens2D = acceptancePacket[draftCount ..< (draftCount + scoreCount)].reshaped([
                batch, 1 + k,
            ])
        } else {
            targetTokens2D =
                target.scores.ndim == 1
                ? target.scores.reshaped([batch, 1 + k])
                : target.scores
        }
        var result = CBv2MTPRoundInFlight.Verify(
            k: k,
            rows: rowMetadata,
            acceptancePacket: acceptancePacket,
            draftIDs: draftIDs,
            lastHidden: target.hidden,
            targetTokens: targetTokens2D,
            shortlistIDs: target.shortlist?.ids,
            recurrentEvaluations: target.recurrent,
            policyTopTwoValues: target.policyTopTwo?.values,
            hasAcceptMask: target.accept != nil)
        if let joined = target.joined {
            result.prefoldSelection = CBv2MTPPrefoldSelection(
                targets: joined.targets, drafts: draftIDs,
                tokens: joined.tokens, position: joined.position)
        }
        result.activationWindow = target.activationWindow
        result.usedRectangularTarget = target.usedRectangularTarget
        result.constraintLogits = target.constraintLogits
        result.naturalGrammar = target.naturalGrammar
        result.stepGrammarFailures = target.stepGrammarFailures
        result.logprobs = target.logprobs
        result.diagnostics = target.diagnostics
        result.includesAssistantPrefill = skippedDrafter ? false : includesAssistantPrefill
        result.skippedDrafter = skippedDrafter
        result.hasSiblingFlag = hasSiblingFlag
        return result
    }

    /// Freeze the round's pre-write KV captures against the in-place writes
    /// the very same graph is about to perform. See `CBv2MTPCaptureFence`
    /// for the hazard and the mechanism.
    func mtpFreezeCaptures(
        _ captured: [(row: CBv2SequenceKV, keys: MLXArray, values: MLXArray)]
    ) throws {
        // Contiguous rows are ARC-owned by their views and need nothing.
        // `requiresMaterializedSnapshots` is the bit that already documents
        // exactly this recyclable-storage hazard: true for `PagedKVBackend`,
        // false everywhere else, so contiguous stays byte-identical.
        guard backend.requiresMaterializedSnapshots else { return }
        let unfenceable = CBv2MTPCaptureFence.publish(captured)
        if !unfenceable.isEmpty {
            // The fence contract's blunt fallback: one host sync, counted.
            retainNativeWork(unfenceable)
            try requireNativeWork()
            eval(unfenceable)
            try nativeWorkSubmitted()
            CBv2CoreInstrumentation.recordHostSync()
        }
    }

}
