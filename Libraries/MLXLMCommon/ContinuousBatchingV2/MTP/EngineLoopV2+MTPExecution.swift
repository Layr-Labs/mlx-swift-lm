// EngineLoopV2+MTPExecution.swift
//
// MTP row classification and lazy MLX graph construction.

import Foundation
import MLX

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
                            carry: carry, historyCarry: nil))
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
                    historyCarry: mtp.pendingHistoryCarry(for: id)))
        }
        return work
    }

    func mtpBuildRoundGraph(
        _ work: [CBv2MTPRowWork], driver mtp: CBv2MTPRoundDriver, launchNanos: UInt64
    ) throws -> CBv2MTPGraphBuild {
        var cacheInnerState: [MLXArray] = []
        var logprobSegments: [CBv2StepLogprobs] = []
        var diagnostics: [CBv2LogitDiagnosticPacket] = []

        // Plain and seed rows share one eager [B, 1] target batch. Seed rows
        // retain the pre-norm hidden; logits remain identical to plain eager.
        let decodeRows = work.filter(\.isDecode)
        var decodeSampled: MLXArray?
        var decodeNonFinite: MLXArray?
        var seedRows: [(id: CBv2RequestID, decodeIndex: Int)] = []
        var seedHidden: MLXArray?
        var seedPolicyTopTwoValues: MLXArray?
        var recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation] = [:]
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
            row: CBv2MTPRowWork, tokens: MLXArray, hidden: MLXArray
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
            mtp.observeCommittedTarget(
                id: row.rec.id,
                observation: CBv2MTPCommittedTargetObservation(
                    tokens: tokens, hidden: hidden),
                startingAt: row.start,
                detachedState: state)
            observationDrafter?.observeCommittedHostTokens(
                row.rec.tokens[row.start ..< row.start + row.count], startingAt: row.start,
                requestState: state)
            retainObservationFence()
            committedObservationRows.append(
                .init(id: row.rec.id, assistantState: state))
            // Both arrays are evaluated with this step, so history's views of
            // them drop the step's Metal event at finalize.
            committedObservationEvalTargets.append(contentsOf: [tokens, hidden])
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
            mtp.usesMarginalPolicy && decodeRows.isEmpty
            && work.filter { !$0.isDecode && $0.samples }.count == 1
        for row in work where !row.isDecode && row.carry == nil {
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
            // ONE `multimodalByID` lookup per prefill row; the span test
            // iterates spans without allocating and runs only for rows that
            // carry multimodal input. The row's prefill-chunk timing stamp
            // rides the same binding (mirrors `executeMixed`).
            let multimodal = multimodalByID[rec.id]
            let visionChunk = multimodal?.hasSpans(start: row.start, count: row.count) ?? false
            if rec.prefillSlice == nil {
                rec.stampPrefillChunkLaunch(
                    tokens: row.count, packed: false, vision: visionChunk,
                    stripe: !visionChunk && row.count > scheduler.config.prefillChunkSize,
                    launchNanos: launchNanos)
            }
            if visionChunk, let multimodal {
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
                    let forward = try targetForward(
                        tokens: inputs, caches: caches, ids: [rec.id],
                        positionIds: rec.request.positionState?.promptSlice(
                            row.start ..< row.start + row.count),
                        requirement: requirement)
                    output = forward.logits
                    cacheInnerState.append(contentsOf: forward.innerState)
                    recurrentEvaluations.merge(forward.recurrent) { _, _ in
                        preconditionFailure("duplicate recurrent evaluation")
                    }
                } else {
                    output = try prefillOutput(
                        tokens: inputs, inputEmbeddings: nil, caches: caches,
                        requirement: requirement)
                }
            } else if mtp.tracksPersistentHistory,
                let recurrentModel = mtp.model as? any CBv2RecurrentMTPSteppableModel,
                recurrentModel.recurrentStateSpec != nil
            {
                guard let recurrentState = recurrentStates[rec.id] else {
                    preconditionFailure("CBv2 recurrent MTP prefill state missing")
                }
                let evaluation: CBv2RecurrentStateEvaluation
                do { evaluation = try recurrentState.bind() } catch {
                    preconditionFailure("CBv2 recurrent MTP prefill bind failed: \(error)")
                }
                let positions = rec.request.positionState?.promptSlice(
                    row.start ..< row.start + row.count)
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
                    try checkedModelForward(phase: .prefill) {
                        recurrentModel.forwardWithHiddenForPrefill(
                            tokens: inputs, caches: caches, recurrentState: [evaluation],
                            positionIds: positions, requirement: requirement)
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
                let positions = rec.request.positionState?.promptSlice(
                    row.start ..< row.start + row.count)
                let forward = try targetForward(
                    tokens: inputs, caches: caches, ids: [rec.id],
                    positionIds: positions, phase: .prefill)
                output = narrowPrefillOutput(forward.logits, requirement: requirement)
                cacheInnerState.append(contentsOf: forward.innerState)
                recurrentEvaluations.merge(forward.recurrent) { _, _ in
                    preconditionFailure("duplicate recurrent evaluation")
                }
            } else if mtp.tracksPersistentHistory {
                let prefill = mtp.model as? any CBv2MTPPrefillSteppableModel
                let forward = try checkedModelForward(phase: .prefill) {
                    if let prefill {
                        return prefill.forwardWithHiddenForPrefill(
                            tokens: inputs, caches: caches, requirement: requirement)
                    }
                    return mtp.model.forwardWithHidden(tokens: inputs, caches: caches)
                }
                // The opt-in seam projects only the required rows already.
                // Legacy targets still return full [B,L,vocab] logits.
                output =
                    prefill == nil
                    ? narrowPrefillOutput(forward.logits, requirement: requirement)
                    : forward.logits
                observedHidden = forward.lastHidden
            } else {
                output = try prefillOutput(
                    tokens: inputs, inputEmbeddings: nil, caches: caches,
                    requirement: requirement)
            }
            if let observedHidden,
                try observeCommittedTarget(row: row, tokens: inputs, hidden: observedHidden),
                row.samples, mtpSeedsCarryFromPrefill, mtpHistoryEligible(rec)
            {
                // The final prompt row's hidden produced the first token: the
                // exact pair a seed step would otherwise recompute.
                let last = observedHidden.dim(1) - 1
                prefillCarries.append(
                    (id: rec.id, hidden: observedHidden[0..., last ..< last + 1, 0...]))
                if prefillCarryMargins,
                    let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding
                {
                    prefillCarryTopTwo.append(
                        provider.cbv2MTPTopTwo(output.reshaped([1, 1, output.dim(-1)]))
                            .values.asType(.float32))
                }
            }
            cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))
            if row.samples {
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
        let verifyRows = work.filter { $0.carry != nil }
        let verify = try mtpBuildVerifyGraph(
            verifyRows, driver: mtp, cacheInnerState: &cacheInnerState)

        // Plain sampled tokens stay in plan order. Verify rows are finalized
        // from the target-authoritative acceptance packet instead.
        var pieces: [MLXArray] = []
        var flagPieces: [MLXArray] = []
        var sampledRows: [CBv2RequestID] = []
        var decodeIndex = 0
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
            historicalPrefixPromptTokens: rec.request.prefixCacheEnabled
                && completeCheckpointCapture?.codec.assistant
                    is any CBv2HistoricalMTPPrefixCheckpointCoding
                ? rec.request.promptTokens : nil)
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
        cacheInnerState: inout [MLXArray]
    ) throws -> CBv2MTPRoundInFlight.Verify? {
        guard !verifyRows.isEmpty else { return nil }
        let draftStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        let depths = Set(verifyRows.compactMap { mtp.roundMark(for: $0.rec.id) })
        precondition(depths.count == 1, "CBv2 MTP: one plan must use one uniform depth")
        let k = depths.first!
        let batch = verifyRows.count
        var captures: [CBv2MTPRowCapture] = []
        var rowMetadata: [CBv2MTPRoundInFlight.VerifyRow] = []
        var assistantOwnersTransferred = false
        defer {
            if !assistantOwnersTransferred {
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
        var carryHiddens: [MLXArray] = []
        // Each capture paired with the row it was gathered from, so
        // `mtpFreezeCaptures` can fence it against that row's own storage.
        var captured: [(row: CBv2SequenceKV, keys: MLXArray, values: MLXArray)] = []
        captures.reserveCapacity(batch)
        captured.reserveCapacity(2 * batch)

        for row in verifyRows {
            let state = kvStates[row.rec.id]!
            let carry = row.carry!
            if let captureLayers = mtp.captureLayers, !mtp.usesRequestStatefulDrafter {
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
                    state.compactMap { $0 }.allSatisfy { $0.absoluteOffset == carry.kvOffset },
                    "CBv2 request-stateful MTP target KV is not aligned with its carry")
            }
            rowMetadata.append(
                CBv2MTPRoundInFlight.VerifyRow(
                    id: row.rec.id, storageRows: state.compactMap { $0 },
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
        try mtpFreezeCaptures(captured)
        let seedColumn = MLXArray(seedTokens).reshaped([batch, 1])
        var draftSteps: [MLXArray] = []
        draftSteps.reserveCapacity(k)
        var assistantEvalTargets: [MLXArray] = []
        // Dynamic-tree verification is ONLY eligible when the target forward is
        // guaranteed to run the fused trunk with both fused norms and fused QK/RoPE
        // active and paged columns-as-rows attention backing every layer.
        // Paged columns-as-rows / direct-verify attention both require fixed PTOK
        // (`partitionTargetThreadgroups == 0`); when adaptive PTOK is enabled,
        // those kernels return nil and fall back to linear column decode, so tree
        // verification MUST stay disabled.
        let pagedTreeReady =
            batch == 1
            && PagedAttentionKernel.partitionTargetThreadgroups == 0
            && mtp.drafter.batchesVerifyColumnsAsDecodeRows
            && !rowMetadata[0].storageRows.isEmpty
            && rowMetadata[0].storageRows.allSatisfy { $0 is PagedSequenceKV }
        let targetSupportsTree =
            pagedTreeReady
            && ((mtp.model as? any CBv2FusedVerifyForwarding)?
                .supportsDynamicTreeVerify(rows: k + 1) ?? false)
        let treeEligible =
            batch == 1 && targetSupportsTree && CBv2DraftRegime.verifyTreeMode != 0
            && mtp.shouldUseVerifyTree(for: verifyRows[0].rec.id)
            && mtp.config.verificationMode != .serialTarget
            && Self.supportsFusedTopTwoReadout(verifyRows[0].rec.request.sampling)
            && verifyRows[0].rec.request.tokenConstraint == nil
            && rowMetadata[0].freeSpan == nil
            && CBv2DraftRegime.dynamicTreeMinWidth <= CBv2DraftRegime.dynamicTreeMaxWidth
            && (CBv2DraftRegime.dynamicTreeMinWidth ... CBv2DraftRegime.dynamicTreeMaxWidth)
                .contains(k)
        let useDynamicTree = treeEligible && CBv2DraftRegime.dynamicTreeEnabled
        // Scope per-round draft/verify regime and tree state to this thread/round
        // so concurrent EngineV2 instances and parallel test suites never share it.
        let roundContext = CBv2DraftRegime.RoundContext(
            lowAcceptance: batch == 1 && mtp.inLowAcceptanceRegime(verifyRows[0].rec.id),
            xnorDraftHeadEligible: batch == 1
                && mtp.inDeepLowAcceptanceRegime(verifyRows[0].rec.id),
            activeDynamicTreeK: useDynamicTree ? k : 0,
            activeDynamicTreeMeta: nil)
        return try CBv2DraftRegime.withRoundContext(roundContext) {
            if let blockDrafter = mtp.drafter as? any CBv2MTPBatchedBlockDrafter {
                let states = rowMetadata.map { row -> any CBv2MTPRequestState in
                    guard let state = row.assistantState else {
                        preconditionFailure("CBv2 block MTP assistant state missing for \(row.id)")
                    }
                    return state
                }
                let seeds = (0 ..< batch).map { seedColumn[$0 ..< $0 + 1, 0...] }
                let ids: MLXArray
                if let coupled = blockDrafter as? any CBv2MTPCoupledBlockDrafter,
                    let selection = mtpCoupledBlockSelection(
                        verifyRows, rowMetadata: rowMetadata, driver: mtp)
                {
                    ids = coupled.draftBlock(
                        tokens: seeds, hidden: carryHiddens, requestStates: states, depth: k,
                        selection: selection)
                } else {
                    ids = blockDrafter.draftBlock(
                        tokens: seeds, hidden: carryHiddens, requestStates: states, depth: k)
                }
                let evalTargets =
                    [ids] + states.flatMap { blockDrafter.evaluationTargets(for: $0) }
                retainNativeWork(evalTargets, owners: states.map { $0 as AnyObject })
                try requireNativeWork()
                asyncEval(evalTargets)
                try nativeWorkSubmitted()
                mtp.recordEarlyDraftSubmission()
                assistantEvalTargets.append(contentsOf: evalTargets)
                for column in 0 ..< k { draftSteps.append(ids[0..., column]) }
            } else if let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter {
                var currentTokens = (0 ..< batch).map {
                    seedColumn[$0 ..< $0 + 1, 0...]
                }
                var currentHidden = carryHiddens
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
                                "CBv2 request-stateful MTP assistant state missing for \(row.rec.id)"
                            )
                        }
                        return requestState
                    }
                    let shortlists = verifyRows.map { draftIndex == 0 ? $0.carry!.shortlist : nil }
                    // A cohort drafts its rows together when the drafter batches
                    // them (shared launches); otherwise, and for one row, per row.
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
                        // Block drafters (DFlash) return memo slices for later indices whose
                        // hidden values are not inputs to any subsequent proposal or target
                        // verify; skip rooting them when `requiresDraftHiddenEvaluation` is false.
                        if stateful.requiresDraftHiddenEvaluation {
                            stepEvalTargets.append(result.hidden)
                        }
                        stepEvalTargets.append(
                            contentsOf: stateful.evaluationTargets(for: requestStates[index]))
                    }
                    if rowsStep != nil { mtp.recordBatchedDraftStep() }
                    // Publish the first mutable head-cache generation before
                    // constructing a deeper generation, and every generation for a
                    // drafter that opts in, so its steps run while the target graph
                    // is built. This is nonblocking and joins the round's sole
                    // finalize fence.
                    if draftIndex == 0 || stateful.submitsEveryDraftStepEarly {
                        retainNativeWork(
                            stepEvalTargets,
                            owners: rowMetadata.compactMap {
                                $0.assistantState.map { $0 as AnyObject }
                            }
                        )
                        try requireNativeWork()
                        asyncEval(stepEvalTargets)
                        try nativeWorkSubmitted()
                        mtp.recordEarlyDraftSubmission()
                    }
                    assistantEvalTargets.append(contentsOf: stepEvalTargets)
                    let stepTokens = concatenated(nextRows, axis: 0)
                    draftSteps.append(stepTokens)
                    currentTokens = nextRows.map { $0.reshaped([1, 1]) }
                    currentHidden = nextHiddens
                }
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
                    // nextHidden is unused and need not be materialized.
                    if draftIndex == 0 && mtp.drafter.supportsEarlyDraftSubmission {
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
            let draftIDs = stacked(draftSteps, axis: 1)
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.draft.build", seconds: CFAbsoluteTimeGetCurrent() - draftStart)
            }

            // Windowed rows stage provisional writes; other supported storage
            // backends implement the transaction hooks as exact no-ops/rollback.
            let verifyStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            try CBv2NativePagedMTPWork.current?.beginVerification(rowMetadata, depth: k)
            for metadata in rowMetadata {
                for sequence in metadata.storageRows { sequence.beginSpeculativeWrite() }
            }
            let targetColumns = [seedColumn] + draftSteps.map { $0.reshaped([batch, 1]) }

            let target = try mtpBuildTargetVerification(
                columns: targetColumns, rows: verifyRows, driver: mtp)
            cacheInnerState.append(contentsOf: target.cacheInnerState)
            cacheInnerState.append(contentsOf: assistantEvalTargets)
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.verify.build", seconds: CFAbsoluteTimeGetCurrent() - verifyStart)
            }
            let dynTreeMeta = roundContext.activeDynamicTreeMeta
            var packetParts = [draftIDs.reshaped([-1]), target.scores.reshaped([-1])]
            if let shortlist = target.shortlist {
                packetParts.append(shortlist.massScaled.reshaped([-1]))
            }
            if let accept = target.accept {
                packetParts.append(accept.asType(.int32).reshaped([-1]))
            }
            if let dynTreeMeta {
                packetParts.append(dynTreeMeta[17 ..< 18])
            }
            let acceptancePacket = concatenated(packetParts, axis: 0)
            assistantOwnersTransferred = true
            var result = CBv2MTPRoundInFlight.Verify(
                k: k,
                rows: rowMetadata,
                acceptancePacket: acceptancePacket,
                draftIDs: draftIDs,
                lastHidden: target.hidden,
                targetTokens: target.scores,
                shortlistIDs: target.shortlist?.ids,
                recurrentEvaluations: target.recurrent,
                policyTopTwoValues: target.policyTopTwo?.values,
                hasAcceptMask: target.accept != nil)
            result.constraintLogits = target.constraintLogits
            result.logprobs = target.logprobs
            result.diagnostics = target.diagnostics
            result.includesAssistantPrefill = includesAssistantPrefill
            result.verifyTree = nil
            result.hasDynamicTree = dynTreeMeta != nil
            result.dynTreeMeta = dynTreeMeta
            return result
        }
    }

    /// Freeze the round's pre-write KV captures against the in-place writes
    /// the very same graph is about to perform. See `CBv2MTPCaptureFence`
    /// for the hazard and the mechanism.
    private func mtpFreezeCaptures(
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
