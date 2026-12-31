// EngineLoopV2+MTPTargetVerification.swift
//
// Target-authoritative scoring strategies for one known MTP draft chain.

import Foundation
import MLX
import MLXFast

private let cbv2MTPJoinTokensEnabled: Bool = CBv2MTPEnv.bool(
    "DARKBLOOM_INKLING2_MTP_JOIN_TOKENS", default: false)

/// Fuses `[seed (1,1), drafts (1,k)]` int32 concat into a single tiny kernel.
let cbv2MTPJoinSeedDraftKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_join_seed_draft",
    inputNames: ["seed", "drafts"],
    outputNames: ["tokens"],
    source: """
        const uint i = thread_position_in_grid.x;
        tokens[i] = (i == 0u) ? seed[0] : drafts[i - 1u];
        """)

extension EngineLoopV2 {

    /// Serial mode is the chip-independent authority path: every column
    /// executes the same `[B, 1]` eager forward used by ordinary decode,
    /// while one surrounding speculative KV transaction defers commit until
    /// the accept walk. Rectangular mode is an explicit optimized strategy.
    ///
    /// Attention-only production targets select rectangular verification:
    /// `CBv2MTPRoundDriver.maximumAutomaticDepth` pre-clamps depth so
    /// `(1 + k) * B <= maxAutomaticRectangularTokens`. Recurrent targets take
    /// the rectangular path only through CAPTURE-VERIFY (the MTPLX GDN
    /// pattern): one `[B, 1+k]` forward whose recurrent layers stage
    /// per-position captured conv/SSM stacks, so finalize can commit the
    /// state at the accepted position on device and rollback stays a
    /// snapshot restore. Serial remains the safety oracle everywhere else.
    ///
    /// Scoring: `scores` is the per-position token the accept walk compares
    /// drafts against AND emits. Historically that was the target argmax
    /// (greedy-exact). When the drafter opted into target-prefix acceptance
    /// and the sampler supports verify pre-sampling, non-greedy rows score
    /// with genuine target samples drawn with the request's real sampler
    /// and per-request RNG stream — exact for the output distribution at
    /// any temperature. All-greedy batches keep the bit-identical argmax.
    ///
    /// `accept` is non-nil only under `CBv2MTPAcceptance.typical` with a
    /// target-prefix batch: a lazy `[B, k]` bool mask, true where the draft
    /// is kept (`CBv2StepSampler.mtpVerifyTypical`). Finalize walks the mask
    /// instead of comparing drafts to `scores`; the committed correction and
    /// bonus token remain `scores`.
    ///
    /// A window position whose target logits hold NaN or infinity scores
    /// `CBv2NonFiniteLogits.invalidTarget`, so finalize can refuse to commit it.
    func mtpBuildTargetVerification(
        columns: [MLXArray], draftBlock: MLXArray? = nil, rows: [CBv2MTPRowWork],
        driver mtp: CBv2MTPRoundDriver,
        packedTokens: MLXArray? = nil, accept3: CBv2ParallelArgMax.Accept3? = nil,
        hostVerifyTokens: [Int]? = nil,
        copyPrefixAssistantState: (any CBv2MTPRequestState)? = nil
    ) throws -> (
        scores: MLXArray, nonFinite: MLXArray?, accept: MLXArray?, hidden: MLXArray,
        constraintLogits: MLXArray?, naturalGrammar: (any CBv2MTPNaturalGrammarSource)?,
        stepGrammarFailures: [CBv2RequestID: [String?]]?,
        shortlist: (ids: MLXArray, massScaled: MLXArray)?,
        policyTopTwo: (ids: MLXArray, values: MLXArray)?,
        cacheInnerState: [MLXArray],
        diagnostics: [CBv2LogitDiagnosticPacket],
        recurrent: [CBv2RequestID: [CBv2RecurrentStateEvaluation]],
        logprobs: CBv2Logprobs.Gathered?,
        joined: CBv2ParallelArgMax.Window?,
        activationWindow: CBv2MTPActivationWindow?,
        usedRectangularTarget: Bool
    ) {
        precondition(!columns.isEmpty, "CBv2 MTP: target verification requires a seed column")
        let stagedCopyPrefix = pendingMTPCopyPrefix
        pendingMTPCopyPrefix = nil
        var copyPrefixAdoption: CBv2MTPCopyPrefixScope.Adoption?
        defer {
            // The pair lead goes on only behind an adopted paired window. If that
            // window broke, the lead starts at a position that never comes: it
            // is dropped with it and not counted as a second break.
            if copyPrefixAdoption?.adopted == true, let lead = stagedCopyPrefix?.pairLead {
                CBv2MTPCopyPrefixScope.adjacent?.adoptedLead = lead
            }
            if stagedCopyPrefix != nil,
                let state = copyPrefixAssistantState,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting
            {
                let adopted: Bool = copyPrefixAdoption?.adopted == true
                predictor.recordCopyPrefixOutcome(requestState: state, hit: adopted)
                // A dropped filler cost two layers, a dropped pair lead at most
                // six: it counts as a break but does not hold back the next pair.
                if !adopted, stagedCopyPrefix?.isFiller == true {
                    predictor.releaseCopyPrefixHold(requestState: state)
                }
                if stagedCopyPrefix?.isAdjacent == true {
                    predictor.recordCopyPairOutcome(requestState: state, hit: adopted)
                }
            }
        }
        let verifyWidth = draftBlock.map { 1 + $0.dim(1) } ?? columns.count
        let caches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
        // Raw logits are retained only for grammar-verified rows; rows in an
        // opted-in free span are scored on the masked window below. Neither
        // where the target's own tokens stand for the constrained draws.
        let naturalGrammar = mtpNaturalGrammarSource(rows, driver: mtp)
        let hasConstraints =
            naturalGrammar == nil
            && rows.contains {
                $0.rec.request.tokenConstraint != nil && mtpFreeSpan($0.rec) == nil
            }
        let masksGrammarInStep = hasConstraints && mtpMasksGrammarInStep(rows, driver: mtp)
        // The window's logits under every position's masks, once
        // `mtpMaskStepGrammar` has built them; no `constraintLogits` then.
        var stepMasked: (logits: MLXArray, failures: [CBv2RequestID: [String?]])?
        var constraintColumns: [MLXArray] = []
        var constraintLogits: MLXArray?
        // Rows that request logprobs (admitted by `mtpLogprobRowEligible`)
        // gather them from the raw window logits below.
        let logprobK = rows.reduce(0) { max($0, $1.rec.request.sampling.topLogprobs) }
        var logprobColumns: [MLXArray] = []
        var windowLogits: MLXArray?
        var scores: MLXArray
        var accept: MLXArray?
        let nonFinite: MLXArray?
        var joined: CBv2ParallelArgMax.Window?
        let hidden: MLXArray
        var shortlist: (ids: MLXArray, massScaled: MLXArray)?
        var policyTopTwo: (ids: MLXArray, values: MLXArray)?
        var recurrent: [CBv2RequestID: [CBv2RecurrentStateEvaluation]] = [:]
        var capturedInnerState: [MLXArray] = []
        var diagnostics: [CBv2LogitDiagnosticPacket] = []
        let diagnosticOffsets =
            logitDiagnostic == nil
            ? nil
            : rows.map {
                Self.positionOffset(kvStates[$0.rec.id]!)
            }

        let recurrentModel =
            (mtp.model as? any CBv2RecurrentMTPSteppableModel).flatMap { model in
                model.recurrentStateSpec != nil ? model : nil
            }

        // Target-prefix pre-sampling activates only for batches containing a
        // stochastic row; all-greedy batches keep the historical argmax
        // packet bit for bit.
        // Presence/frequency and repetition penalty rows (greedy or not) are
        // scored with the penalties re-derived per window position, which
        // needs the target-prefix path as well.
        let penaltyVerification = rows.contains {
            let sampling = $0.rec.request.sampling
            return
                (sampler.supportsMTPPenaltyVerification
                && CBv2MTPVerifyPenalties.applies(sampling))
                || (sampler.supportsMTPRepetitionPenaltyVerification
                    && CBv2MTPVerifyPenalties.appliesRepetition(sampling))
        }
        // Bias rows (greedy or not) are scored with the bias added at every
        // window position, which also needs the target-prefix path.
        let biasVerification = sampler.supportsMTPLogitBiasVerification
        let useTargetPrefix =
            mtp.targetPrefixAcceptance && sampler.supportsMTPTargetPrefix
            && rows.contains {
                $0.rec.request.sampling.temperature >= LogitsPipelineV2.greedyEpsilon
                    || (penaltyVerification
                        && CBv2MTPVerifyPenalties.appliesAny($0.rec.request.sampling))
                    || (biasVerification && !$0.rec.request.sampling.logitBias.isEmpty)
            }
        let penaltyOutputs: [ArraySlice<Int>]? =
            useTargetPrefix && penaltyVerification
            ? rows.map { $0.rec.tokens[$0.rec.request.promptTokens.count...] } : nil
        // The sampler row's prompt (`EngineLoopV2.samplerRow`): the start of
        // the repetition window's history.
        let penaltyPrompts: [ArraySlice<Int>] =
            penaltyOutputs != nil
                && rows.contains {
                    CBv2MTPVerifyPenalties.appliesRepetition($0.rec.request.sampling)
                }
            ? rows.map { $0.rec.request.promptTokens[...] } : []
        let penaltyDrafts: MLXArray? =
            penaltyOutputs != nil && verifyWidth > 1
            ? (draftBlock ?? concatenated(Array(columns.dropFirst()), axis: 1)) : nil
        // The three-row head and acceptance checks also read these arrays on greedy rounds.
        let threePair = rows.count == 3 && verifyWidth == 2
        let verifyParams = useTargetPrefix || threePair ? rows.map(\.rec.request.sampling) : []
        let spanSampler =
            rows.contains { mtpFreeSpan($0.rec) != nil }
            ? sampler as? any CBv2FreeSpanSampler : nil
        let verifyIDs =
            (useTargetPrefix || spanSampler != nil || threePair) ? rows.map(\.rec.id) : []
        // Per-request output-step index of window position 0: the seed token
        // (already confirmed output) was drawn at index base-1, so position j
        // of the window is output index base + j.
        let verifyStepBases =
            (useTargetPrefix || logitDiagnostic != nil) ? rows.map(\.rec.generatedTokenCount) : []
        // Typical acceptance rides the target-prefix path only: an all-greedy
        // batch keeps the argmax packet, and rounds without drafts have no
        // position to decide.
        let typicalDelta: Float? = {
            guard useTargetPrefix, verifyWidth > 1,
                case .typical(let delta) = mtp.config.acceptance
            else { return nil }
            return delta
        }()
        var typicalUnsupported = false

        /// `drafts` is `[B, D]` (the draft proposed at each of the first `D`
        /// columns of `logits`) when typical acceptance needs a decision for
        /// this call; nil otherwise.
        func scoreColumns(
            _ rawLogits: MLXArray, columnOffset: Int, drafts: MLXArray?
        ) -> (scores: MLXArray, accept: MLXArray?) {
            let logits =
                stepMasked?.logits
                ?? spanSampler?.maskFreeSpanVerification(rawLogits, requestIDs: verifyIDs)
                ?? rawLogits
            guard useTargetPrefix else {
                return (argMax(logits, axis: -1).asType(.int32), nil)
            }
            let stepBases = verifyStepBases.map { $0 + columnOffset }
            let penalties = penaltyOutputs.map {
                CBv2MTPVerifyPenalties(
                    outputTokens: $0, drafts: penaltyDrafts, columnOffset: columnOffset,
                    promptTokens: penaltyPrompts)
            }
            if let typicalDelta, let drafts {
                if let scored = sampler.mtpVerifyTypical(
                    logits: logits, draftIDs: drafts, delta: typicalDelta,
                    params: verifyParams, requestIDs: verifyIDs, stepBases: stepBases,
                    penalties: penalties)
                {
                    return (scored.tokens, scored.accept)
                }
                typicalUnsupported = true
            }
            guard
                let sampled = sampler.mtpVerifySample(
                    logits: logits, params: verifyParams, requestIDs: verifyIDs,
                    stepBases: stepBases, penalties: penalties)
            else {
                preconditionFailure(
                    "CBv2 MTP: sampler advertised target-prefix support but returned nil")
            }
            return (sampled, nil)
        }

        func captureDiagnostics(
            _ logits: MLXArray, columnOffset: Int, phase: String,
            topTwo: (ids: MLXArray, values: MLXArray)? = nil
        ) {
            guard let diagnosticOffsets, let diagnostic = logitDiagnostic else { return }
            for (batchIndex, row) in rows.enumerated()
            where row.rec.id.raw == diagnostic.configuration.requestID {
                let column = diagnostic.configuration.outputIndex - verifyStepBases[batchIndex]
                let localColumn = column - columnOffset
                guard localColumn >= 0, localColumn < logits.dim(1) else { continue }
                let retainedTopTwo = topTwo.map {
                    (
                        ids: $0.ids[batchIndex, localColumn],
                        values: $0.values[batchIndex, localColumn]
                    )
                }
                if let packet = makeLogitDiagnostic(
                    logits: logits[batchIndex, localColumn], requestID: row.rec.id,
                    outputIndex: verifyStepBases[batchIndex] + column, phase: phase,
                    batchIndex: batchIndex, batchSize: rows.count, column: column,
                    verificationWidth: verifyWidth, draftDepth: verifyWidth - 1,
                    seedToken: row.carry?.token, cacheOffset: diagnosticOffsets[batchIndex],
                    policyTopTwo: retainedTopTwo)
                {
                    diagnostics.append(packet)
                }
            }
        }

        var useRectangular =
            switch mtp.config.verificationMode {
            case .serialTarget: false
            case .rectangular, .rectangularExact: true
            case .automatic:
                verifyWidth * columns[0].dim(0) <= mtp.config.maxAutomaticRectangularTokens
            }

        // A recurrent target may only verify rectangularly through the
        // captured-window seam. Stateful production never falls back to
        // serial after draft construction: that would add target forwards.
        if useRectangular, recurrentModel != nil,
            recurrentModel?.supportsCapturedVerifyWindow != true
        {
            if mtp.usesRequestStatefulDrafter {
                preconditionFailure(
                    "CBv2 production request-stateful MTP requires captured rectangular verification"
                )
            }
            mtp.recordControllerFallback("captured_verify_unsupported")
            useRectangular = false
        }

        // Rectangular verification obliges every layer cache in the bank to
        // serialise its attention one query position at a time for the
        // duration of the round. That capability is the opt-in marker
        // `CBv2MTPRectangularSerializing` (Paged/PagedSeamContract.swift),
        // NOT a concrete type: `CBv2LayerCache` conforms by extension, and a
        // paged bank conforms only once `PagedLayerCache.updateAndAttend`
        // grows the per-column loop (WS-3.4).
        //
        // This was `as? CBv2LayerCache` behind a `preconditionFailure`.
        // `CBv2LayerCache` is `final` and `PagedLayerCache` is a SIBLING
        // conformer of `CBv2AttendingLayerCache`, never a subclass, so that
        // cast could not succeed for a paged bank — and `preconditionFailure`
        // is a `fatalError`: daemon death, every co-resident model's
        // in-flight requests lost, and not one line of telemetry. A bank that
        // cannot serialise MUST degrade to the serial oracle above and MUST
        // NOT trap (PagedSeamContract: "Callers MUST degrade to serial
        // verification for a cache that does not conform, and MUST NOT trap").
        var serializingCaches: [CBv2MTPRectangularSerializing] = []
        if useRectangular {
            if let bank = cacheProvider as? CBv2LayerCacheBank,
                let cached = bank.serializingCaches, cached.count == caches.count
            {
                serializingCaches = cached
            } else {
                serializingCaches = caches.compactMap { $0 as? CBv2MTPRectangularSerializing }
            }
            if serializingCaches.count != caches.count {
                if mtp.usesRequestStatefulDrafter, recurrentModel != nil {
                    preconditionFailure(
                        "CBv2 production request-stateful MTP cache lacks rectangular serialization"
                    )
                }
                mtp.recordControllerFallback("rectangular_cache_unsupported")
                useRectangular = false
            }
        }
        mtp.recordVerificationStrategy(rectangular: useRectangular)

        var activationWindow: CBv2MTPActivationWindow?
        if !useRectangular {
            precondition(
                CBv2MTPSiblingVerifyFlag.current == nil,
                "CBv2 sibling verification requires rectangular exact recurrent target verification"
            )
            let serialColumns: [MLXArray] =
                draftBlock.map { d in
                    [columns[0]] + (0 ..< d.dim(1)).map { d[0..., $0 ..< $0 + 1] }
                } ?? columns
            var scoreColumnsAccum: [MLXArray] = []
            var acceptColumnsAccum: [MLXArray] = []
            var nonFiniteColumns: [MLXArray] = []
            var hiddenColumns: [MLXArray] = []
            scoreColumnsAccum.reserveCapacity(serialColumns.count)
            hiddenColumns.reserveCapacity(serialColumns.count)
            for (columnIndex, column) in serialColumns.enumerated() {
                let nativePagedWork = CBv2NativePagedMTPWork.current
                let columnWork = try nativePagedWork?.prepareColumn(columnIndex)
                precondition(column.dim(1) == 1, "CBv2 MTP: serial target column must have L=1")
                let output: (logits: MLXArray, lastHidden: MLXArray)
                var recurrentArrays: [MLXArray] = []
                if let recurrentModel {
                    flushDeferredRecurrentCommits()
                    let evaluations = rows.map { row -> CBv2RecurrentStateEvaluation in
                        guard let state = recurrentStates[row.rec.id] else {
                            preconditionFailure(
                                "CBv2 recurrent MTP state missing for \(row.rec.id)")
                        }
                        do { return try state.bind() } catch {
                            preconditionFailure(
                                "CBv2 recurrent MTP bind failed for \(row.rec.id): \(error)")
                        }
                    }
                    let positionIds = mtpVerifyPositionIds(
                        rows: rows,
                        cacheOffsets: rows.map { Self.positionOffset(kvStates[$0.rec.id]!) },
                        length: 1)
                    output = try withQwen4PositionScope(
                        ids: rows.map(\.rec.id), positionIds: positionIds
                    ) {
                        try checkedModelForward(phase: .mtpVerification) {
                            recurrentModel.forwardWithHidden(
                                tokens: column, caches: caches, recurrentState: evaluations,
                                positionIds: positionIds)
                        }
                    }
                    for (row, evaluation) in zip(rows, evaluations) {
                        do { recurrentArrays.append(contentsOf: try evaluation.evaluate()) } catch {
                            preconditionFailure(
                                "CBv2 recurrent MTP evaluation failed for \(row.rec.id): \(error)")
                        }
                        recurrent[row.rec.id, default: []].append(evaluation)
                    }
                } else {
                    output = try checkedModelForward(phase: .mtpVerification) {
                        mtp.model.forwardWithHidden(tokens: column, caches: caches)
                    }
                }
                if hasConstraints { constraintColumns.append(output.logits) }
                if logprobK > 0 { logprobColumns.append(output.logits) }
                captureDiagnostics(
                    output.logits, columnOffset: columnIndex, phase: "serial_verify")
                // Flag the model's logits before a host sampler sees them.
                let columnNonFinite = stepNonFiniteFlags(output.logits, keptAxes: 2)
                // Column c scores the draft at column c + 1; the bonus column
                // has no draft to decide.
                let columnDrafts: MLXArray? =
                    typicalDelta != nil && columnIndex + 1 < serialColumns.count
                    ? serialColumns[columnIndex + 1] : nil
                let scored = scoreColumns(
                    output.logits, columnOffset: columnIndex, drafts: columnDrafts)
                let columnScores = scored.scores
                if let columnAccept = scored.accept {
                    acceptColumnsAccum.append(columnAccept)
                }
                // Building several eager decode calls in one lazy graph can
                // let mutable KV buffers observe a later version. Complete
                // each canonical target step before constructing the next.
                var evaluationTargets =
                    [columnScores, columnNonFinite, output.lastHidden]
                    + (scored.accept.map { [$0] } ?? [])
                    + eagerCacheInnerState(caches) + recurrentArrays
                for packet in diagnostics where packet.column == columnIndex {
                    evaluationTargets.append(contentsOf: packet.evaluationTargets)
                }
                retainNativeWork(evaluationTargets)
                try requireNativeWork()
                eval(evaluationTargets)
                try nativeWorkSubmitted()
                if let nativePagedWork, let columnWork {
                    try nativePagedWork.completeColumn(columnWork)
                }
                // One blocking evaluation per serial verify column, counted.
                CBv2CoreInstrumentation.recordHostSync()
                scoreColumnsAccum.append(columnScores)
                nonFiniteColumns.append(columnNonFinite)
                hiddenColumns.append(output.lastHidden)
            }
            scores = concatenated(scoreColumnsAccum, axis: 1)
            nonFinite = concatenated(nonFiniteColumns, axis: 1)
            if !acceptColumnsAccum.isEmpty {
                accept = concatenated(acceptColumnsAccum, axis: 1)
            }
            hidden = concatenated(hiddenColumns, axis: 1)
            if hasConstraints { constraintLogits = concatenated(constraintColumns, axis: 1) }
            if logprobK > 0 { windowLogits = concatenated(logprobColumns, axis: 1) }

        } else {
            let asPlainSteps =
                recurrentModel == nil && verifyWidth > 1 && mtpVerifiesAsPlainSteps(rows.map(\.rec))
            for cache in serializingCaches {
                cache.mtpSerializesRectangularAttention = true
                cache.mtpBatchesRectangularAttention =
                    mtp.drafter.prefersBatchedRectangularAttention
                // Where every position has its plain step's bits, the draft places
                // cannot change a word: the faster attention is free to move them.
                cache.mtpBatchesRectangularColumnsAsRows =
                    asPlainSteps || mtp.drafter.batchesVerifyColumnsAsDecodeRows(rows: rows.count)
            }
            defer {
                for cache in serializingCaches {
                    cache.mtpSerializesRectangularAttention = false
                    cache.mtpBatchesRectangularAttention = false
                    cache.mtpBatchesRectangularColumnsAsRows = false
                }
            }
            let tokens: MLXArray
            if let packedTokens {
                tokens = packedTokens
            } else if let db = draftBlock, cbv2MTPJoinTokensEnabled,
                columns[0].ndim == 2, columns[0].dim(0) == 1, columns[0].dim(1) == 1,
                columns[0].dtype == .int32, db.ndim == 2, db.dim(0) == 1, db.dtype == .int32
            {
                let w = 1 + db.dim(1)
                tokens =
                    cbv2MTPJoinSeedDraftKernel(
                        [columns[0], db], grid: (w, 1, 1), threadGroup: (min(w, 32), 1, 1),
                        outputShapes: [[1, w]], outputDTypes: [.int32])[0]
            } else {
                tokens =
                    draftBlock.map { concatenated([columns[0], $0], axis: 1) }
                    ?? concatenated(columns, axis: 1)
            }
            if CBv2MTPActivationWindow.enabled, rows.count == 3, columns.count > 1,
                mtp.config.acceptance == .exact,
                let source = mtp.drafter as? any CBv2Qwen4MTPActivationSource,
                source.hasExactMultirowTarget,
                tokens.dim(0) == rows.count, tokens.dim(1) == columns.count
            {
                activationWindow = CBv2MTPActivationWindow(width: columns.count)
            }
            // A native paged rectangular step plans the whole window as one
            // attention owner; its reads must finish construction before sealing.
            let nativePagedWork = CBv2NativePagedMTPWork.current
            let windowWork = try nativePagedWork?.prepareWindow()
            let needsPolicyTopTwo =
                mtp.usesRequestStatefulDrafter
                && (mtp.config.fixedDraftTokens == nil || logitDiagnostic != nil)
            let shortlistSize = (mtp.drafter as? any CBv2MTPRequestStatefulDrafter)?
                .draftShortlistSize
            let useParallelArgMax = (sampler as? CBv2DefaultSampler)?.parallelArgMax == true
            // When logits stay strictly internal to single-pass greedy argmax +
            // non-finite checking, models with a reserved tail mask can skip the
            // full-vocab copy and let `CBv2ParallelArgMax.pick` bound its scan.
            let deferredTailMask: CBv2ParallelArgMax.DeferredValidVocab? =
                (!hasConstraints && logprobK == 0 && !useTargetPrefix && spanSampler == nil
                    && logitDiagnostic == nil && !needsPolicyTopTwo && shortlistSize == nil
                    && useParallelArgMax && Device.defaultDevice().deviceType == .gpu)
                ? CBv2ParallelArgMax.DeferredValidVocab() : nil
            if CBv2ParallelArgMax.threePairHeadEnabled, let deferredTailMask,
                rows.count == 3, columns.count == 2, tokens.shape == [3, 2],
                mtp.config.acceptance == .exact, mtp.config.verificationMode != .serialTarget,
                mtp.usesRequestStatefulDrafter, mtp.drafter is any CBv2MTPSelectedPrefolding,
                rows.allSatisfy({ row in
                    let r = row.rec.request
                    return r.tokenConstraint == nil && r.multimodal == nil
                        && r.positionState == nil && r.sampling.temperature == 0
                        && r.sampling.topLogprobs == 0 && r.sampling.logitBias.isEmpty
                        && !CBv2MTPVerifyPenalties.appliesAny(r.sampling)
                })
            {
                deferredTailMask.permitsThreePairHead = true
                deferredTailMask.graphEvents = activationWindow?.graphEvents
            }
            if CBv2ParallelArgMax.head6Requested, !CBv2ParallelArgMax.threePairHeadEnabled,
                let deferredTailMask, mtp.config.verificationMode != .serialTarget,
                tokens.shape == [3, 2], mtp.usesRequestStatefulDrafter,
                rows.allSatisfy({ row in
                    let request = row.rec.request
                    return request.tokenConstraint == nil && request.multimodal == nil
                        && request.positionState == nil && request.sampling.topLogprobs == 0
                }),
                threePair, columns.count == 2, mtp.config.acceptance == .exact,
                verifyIDs[0] != verifyIDs[1], verifyIDs[0] != verifyIDs[2],
                verifyIDs[1] != verifyIDs[2],
                verifyParams.allSatisfy({
                    $0.temperature == 0 && $0.logitBias.isEmpty
                        && !CBv2MTPVerifyPenalties.appliesAny($0)
                })
            {
                deferredTailMask.permitsHead6 = true
            }
            let fusedTopTwoProvider: (any CBv2MTPPolicyTopTwoNonFiniteProviding)? =
                (deferredTailMask == nil && needsPolicyTopTwo
                    && !hasConstraints && logprobK == 0 && !useTargetPrefix && spanSampler == nil
                    && logitDiagnostic == nil && shortlistSize == nil)
                ? (mtp.model as? any CBv2MTPPolicyTopTwoNonFiniteProviding)
                    .flatMap { $0.cbv2MTPTopTwoNonFiniteAvailable ? $0 : nil }
                : nil
            // A bias that only bans one token leaves a greedy choice the model can still prove. If
            // it declines the offer, `useTargetPrefix` scores the full logits with the bias below.
            let bans =
                !useTargetPrefix
                ? nil
                : (model as? any CBv2CertifiedTokenModel)?.certifiedBans(
                    rows.map(\.rec.request.sampling.logitBias))
            // Only offer a placeholder when no consumer requires full logits.
            let certified: CBv2CertifiedTokenRequest? = {
                guard Self.mtpCertifiedVerifyEnabled, !needsPolicyTopTwo,
                    mtp.config.acceptance == .exact,
                    rows.allSatisfy({ row in
                        let request = row.rec.request
                        return request.sampling.temperature == 0
                            && (request.sampling.logitBias.isEmpty || bans != nil)
                            && !CBv2MTPVerifyPenalties.appliesAny(request.sampling)
                            && request.reasoningBudget == nil
                    }),
                    CBv2CertifiedTokenRequest.enabled, recurrentModel != nil,
                    !useTargetPrefix || bans != nil, spanSampler == nil, !hasConstraints,
                    logprobK == 0, logitDiagnostic == nil, !mtp.usesMarginalPolicy,
                    (mtp.drafter as? any CBv2MTPRequestStatefulDrafter)?.draftShortlistSize == nil,
                    let certifying = model as? any CBv2CertifiedTokenModel,
                    certifying.cbv2SupportsCertifiedTokens
                else { return nil }
                return CBv2CertifiedTokenRequest(
                    vocabularySize: certifying.cbv2CertifiedVocabularySize,
                    greedy: Array(repeating: true, count: tokens.dim(0) * tokens.dim(1)),
                    temperature: nil, noise: nil,
                    bans: bans?.flatMap { Array(repeating: $0, count: tokens.dim(1)) })
            }()
            if masksGrammarInStep, draftBlock == nil {
                // Ahead of the layers, so that they finish first.
                asyncEval(Array(columns.dropFirst()))
            }
            let output: (logits: MLXArray, lastHidden: MLXArray)
            if let recurrentModel {
                // Capture-verify: ONE transaction per row spans the whole
                // window; the model stages [1+k, ...] captured stacks per
                // recurrent layer. Finalize commits the accepted position
                // (device-side slice) or rolls the transaction back — no
                // repair forward on either path.
                flushDeferredRecurrentCommits()
                let evaluations = rows.map { row -> CBv2RecurrentStateEvaluation in
                    guard let state = recurrentStates[row.rec.id] else {
                        preconditionFailure(
                            "CBv2 recurrent MTP state missing for \(row.rec.id)")
                    }
                    do { return try state.bind() } catch {
                        preconditionFailure(
                            "CBv2 recurrent MTP bind failed for \(row.rec.id): \(error)")
                    }
                }
                let positionIds = mtpVerifyPositionIds(
                    rows: rows,
                    cacheOffsets: rows.map { Self.positionOffset(kvStates[$0.rec.id]!) },
                    length: tokens.dim(1))
                let verifyDrafts: CBv2MTPVerificationDraftTokens.Value?
                if certified != nil, tokens.dim(0) == 1 {
                    if let db = draftBlock, db.ndim == 2, db.dim(0) == 1, db.dim(1) > 0,
                        db.dtype == .int32
                    {
                        verifyDrafts = .init(db.reshaped([db.dim(1)]))
                    } else if tokens.dim(1) > 1, tokens.dtype == .int32 {
                        verifyDrafts = .init(tokens[0, 1...])
                    } else {
                        verifyDrafts = nil
                    }
                } else {
                    verifyDrafts = nil
                }
                if let stagedCopyPrefix, rows.count == 1,
                    stagedCopyPrefix.requestID == rows[0].rec.id,
                    positionIds == nil,
                    rows[0].rec.request.multimodal == nil,
                    let hostVerifyTokens,
                    hostVerifyTokens.count == tokens.dim(1),
                    hostVerifyTokens == stagedCopyPrefix.expectedTokens
                {
                    let actualPosition = Self.positionOffset(kvStates[rows[0].rec.id]!)
                    if actualPosition == stagedCopyPrefix.expectedPosition {
                        copyPrefixAdoption = CBv2MTPCopyPrefixScope.Adoption(
                            prefix: stagedCopyPrefix,
                            actualTokens: hostVerifyTokens,
                            actualPosition: actualPosition)
                    }
                }
                if let adjacent = CBv2MTPCopyPrefixScope.adjacent,
                    stagedCopyPrefix == nil
                        || (copyPrefixAdoption != nil && stagedCopyPrefix?.opensPair == true)
                        // A pair lead that does not fit leaves this round free to pair.
                        || (stagedCopyPrefix?.carriesPairLead == true
                            && stagedCopyPrefix?.isFiller == true),
                    rows.count == 1, columns.count == 4,
                    hostVerifyTokens?.count == 4, tokens.dim(1) == 4,
                    !useTargetPrefix, !hasConstraints, naturalGrammar == nil, spanSampler == nil,
                    logprobK == 0, logitDiagnostic == nil, positionIds == nil,
                    CBv2DeferredHostFill.current == nil, !eagerCompositionStale,
                    mtp.config.acceptance == .exact, mtp.config.verificationMode != .serialTarget,
                    let provider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                    provider.cbv2MTPCopyPrefixAttends, provider.cbv2MTPCopyPrefixEnabled,
                    let state = copyPrefixAssistantState,
                    let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                    predictor.copyPairingArmed(requestState: state),
                    rows[0].rec.request.tokenConstraint == nil,
                    rows[0].rec.request.multimodal == nil,
                    rows[0].rec.request.positionState == nil,
                    rows[0].rec.request.sampling.temperature == 0,
                    rows[0].rec.request.sampling.topLogprobs == 0,
                    rows[0].rec.request.sampling.logitBias.isEmpty,
                    !CBv2MTPVerifyPenalties.appliesAny(rows[0].rec.request.sampling),
                    rows[0].rec.generatedTokenCount + 8 <= rows[0].rec.request.maxTokens,
                    let next = predictor.predictNextCopyVerifyWindow(requestState: state, depth: 3),
                    next.count == 4, !rows[0].rec.request.stopTokens.contains(next[0]),
                    let kv = kvStates[rows[0].rec.id]
                {
                    adjacent.prediction = (rows[0].rec.id, next, Self.positionOffset(kv) + 4)
                    // The lead's windows, for a lead woven into this round: the
                    // same predictions and limits the lead takes after the round.
                    if CBv2MTPCopyPrefixScope.pairLeadWeave,
                        rows[0].rec.generatedTokenCount + 16 <= rows[0].rec.request.maxTokens,
                        let first = predictor.predictCopyVerifyWindow(
                            requestState: state, depth: 3, ahead: 2),
                        let second = predictor.predictCopyVerifyWindow(
                            requestState: state, depth: 3, ahead: 3),
                        first.count == 4, second.count == 4,
                        !(next + first + second).contains(where: {
                            rows[0].rec.request.stopTokens.contains($0)
                        })
                    {
                        adjacent.leadWindows = (first, second)
                    }
                }
                let activeCopyPrefixAdoption = copyPrefixAdoption
                let runRecurrentForward: () throws -> (logits: MLXArray, lastHidden: MLXArray) = {
                    try CBv2ParallelArgMax.$deferredValidVocab.withValue(deferredTailMask) {
                        try SwitchGLUSortScope.$minimumAssignments.withValue(
                            mtp.drafter.verifySortMinimumAssignments
                        ) {
                            try self.withQwen4PositionScope(
                                ids: rows.map(\.rec.id), positionIds: positionIds
                            ) {
                                try CBv2MTPCopyPrefixScope.$current.withValue(
                                    activeCopyPrefixAdoption
                                ) {
                                    try CBv2MTPVerificationDraftTokens.$current.withValue(
                                        verifyDrafts
                                    ) {
                                        try CBv2CertifiedTokenRequest.$current.withValue(certified)
                                        {
                                            try self.checkedModelForward(phase: .mtpVerification) {
                                                recurrentModel.forwardWithHiddenCaptured(
                                                    tokens: tokens, caches: caches,
                                                    recurrentState: evaluations,
                                                    positionIds: positionIds)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                output =
                    if let fusedTopTwoProvider {
                        try fusedTopTwoProvider.cbv2WithDeferredLogitsMask(runRecurrentForward)
                    } else {
                        try runRecurrentForward()
                    }
                for (row, evaluation) in zip(rows, evaluations) {
                    precondition(
                        evaluation.isCaptured,
                        "CBv2 capture-verify forward did not stage captured stacks")
                    do {
                        capturedInnerState.append(contentsOf: try evaluation.evaluate())
                    } catch {
                        preconditionFailure(
                            "CBv2 recurrent MTP evaluation failed for \(row.rec.id): \(error)")
                    }
                    recurrent[row.rec.id] = [evaluation]
                }
            } else {
                precondition(
                    CBv2MTPSiblingVerifyFlag.current == nil,
                    "CBv2 sibling verification requires recurrent capture-verify target")
                if asPlainSteps { CBv2WayCounts.took(.exactRounds, tokens.dim(1) - 1) }
                let runForward: () throws -> (logits: MLXArray, lastHidden: MLXArray) = {
                    try CBv2ParallelArgMax.$deferredValidVocab.withValue(deferredTailMask) {
                        try SwitchGLUSortScope.$minimumAssignments.withValue(
                            mtp.drafter.verifySortMinimumAssignments
                        ) {
                            try CBv2MTPPlainStepWindow.$active.withValue(asPlainSteps) {
                                try self.checkedModelForward(phase: .mtpVerification) {
                                    mtp.model.forwardWithHidden(tokens: tokens, caches: caches)
                                }
                            }
                        }
                    }
                }
                output =
                    if let fusedTopTwoProvider {
                        try fusedTopTwoProvider.cbv2WithDeferredLogitsMask(runForward)
                    } else {
                        try runForward()
                    }
            }
            if let nativePagedWork, let windowWork {
                try nativePagedWork.closeWindow(windowWork)
            }
            if masksGrammarInStep, draftBlock == nil {
                stepMasked = try mtpMaskStepGrammar(
                    output.logits,
                    layers: [output.lastHidden] + eagerCacheInnerState(caches) + capturedInnerState,
                    columns: columns, rows: rows)
                if stepMasked != nil { CBv2WayCounts.took(.stepMasks, rows.count) }
            }
            if hasConstraints, stepMasked == nil { constraintLogits = output.logits }
            if logprobK > 0 { windowLogits = output.logits }
            if let certified, let targets = certified.tokens, let flags = certified.nonFinite {
                // `output.logits` is a placeholder; tokens and flags are the
                // full product's 1D `[B * W]` int32 arrays. Defer invalidation
                // so `mtpBuildVerifyGraph` fuses invalidation + packet concat into 1 op.
                scores = targets
                nonFinite = flags
            } else if let picked = deferredTailMask?.picked {
                scores = picked.tokens.reshaped([rows.count, verifyWidth])
                nonFinite = picked.nonFinite.reshaped([rows.count, verifyWidth])
            } else if let fusedTopTwoProvider {
                let batch = output.logits.dim(0)
                let width = output.logits.dim(1)
                let vocabulary = output.logits.dim(2)
                let flat = output.logits.reshaped([1, batch * width, vocabulary])
                let fused = fusedTopTwoProvider.cbv2MTPTopTwoAndNonFinite(flat)
                nonFinite = fused.nonFinite.reshaped([batch, width])
                policyTopTwo = (
                    fused.ids.reshaped([batch, width, 2]).asType(.int32),
                    fused.values.reshaped([batch, width, 2]).asType(.float32)
                )
                scores = policyTopTwo!.ids[0..., 0..., 0]
            } else if let plan = accept3, let deferredTailMask,
                tokens.shape == [3, 2], mtp.usesRequestStatefulDrafter,
                rows.allSatisfy({ row in
                    let request = row.rec.request
                    return request.tokenConstraint == nil && request.multimodal == nil
                        && request.positionState == nil && request.sampling.topLogprobs == 0
                }),
                threePair, columns.count == 2, mtp.config.acceptance == .exact,
                verifyIDs[0] != verifyIDs[1], verifyIDs[1] != verifyIDs[2],
                verifyIDs[0] != verifyIDs[2],
                verifyParams.allSatisfy({
                    $0.temperature == 0 && $0.logitBias.isEmpty
                        && !CBv2MTPVerifyPenalties.appliesAny($0)
                }),
                let picked = plan.pick(
                    output.logits, drafts: columns[1], validVocab: deferredTailMask.limit)
            {
                scores = picked.targets
                nonFinite = nil
                joined = picked
            } else if let deferredTailMask, let packedTokens,
                mtp.config.acceptance == .exact, mtp.drafter is any CBv2MTPSelectedPrefolding,
                rows.count == 1, columns.count == packedTokens.size,
                let picked = CBv2ParallelArgMax.greedyWindow(
                    output.logits, packed: packedTokens, validVocab: deferredTailMask.limit)
            {
                // Same per-column maxima and invalid sentinel. The final
                // reduction also emits the usual packet and assistant inputs.
                scores = picked.targets
                nonFinite = nil
                joined = picked
            } else if !needsPolicyTopTwo && !useTargetPrefix && spanSampler == nil,
                stepMasked == nil, useParallelArgMax, output.logits.ndim == 3,
                let picked = CBv2ParallelArgMax.pick(
                    output.logits.reshaped([
                        output.logits.dim(0) * output.logits.dim(1), output.logits.dim(2),
                    ]),
                    validVocab: deferredTailMask?.limit)
            {
                let batch = output.logits.dim(0)
                let width = output.logits.dim(1)
                scores = picked.tokens.reshaped([batch, width])
                nonFinite = picked.nonFinite.reshaped([batch, width])
            } else {
                let effectiveLogits: MLXArray =
                    if let limit = deferredTailMask?.limit {
                        output.logits[0..., 0..., 0 ..< limit]
                    } else {
                        output.logits
                    }
                // Flag the model's logits before a host sampler sees them.
                nonFinite = stepNonFiniteFlags(effectiveLogits, keptAxes: 2)
                if needsPolicyTopTwo {
                    guard let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding else {
                        preconditionFailure(
                            "CBv2 request-stateful rectangular MTP target lacks top-two provider")
                    }
                    let batch = effectiveLogits.dim(0)
                    let width = effectiveLogits.dim(1)
                    let vocabulary = effectiveLogits.dim(2)
                    let flat = effectiveLogits.reshaped([1, batch * width, vocabulary])
                    let topTwo = provider.cbv2MTPTopTwo(flat)
                    policyTopTwo = (
                        topTwo.ids.reshaped([batch, width, 2]).asType(.int32),
                        topTwo.values.reshaped([batch, width, 2]).asType(.float32)
                    )
                }
                if useTargetPrefix || spanSampler != nil || stepMasked != nil {
                    let drafts: MLXArray? =
                        typicalDelta != nil
                        ? (draftBlock ?? concatenated(Array(columns.dropFirst()), axis: 1)) : nil
                    let scored = scoreColumns(effectiveLogits, columnOffset: 0, drafts: drafts)
                    scores = scored.scores
                    accept = scored.accept
                } else if let policyTopTwo {
                    scores = policyTopTwo.ids[0..., 0..., 0]
                } else {
                    scores = argMax(effectiveLogits, axis: -1).asType(.int32)
                }
            }
            hidden = output.lastHidden
            // Draft-head shortlist (rectangular only; the serial oracle stays
            // byte-identical to the shipped path): each verify position's
            // target top-K ids feed the NEXT round's shortlisted draft, and
            // the captured probability mass rides the acceptance packet so
            // finalize can gate coverage without an extra host sync.
            if let size = shortlistSize {
                shortlist = Self.mtpDraftShortlist(logits: output.logits, size: size)
            }
        }

        if typicalUnsupported {
            mtp.recordControllerFallback("typical_acceptance_unsupported")
        }

        let logprobs = windowLogits.map {
            Self.mtpWindowLogprobs(logits: $0, tokens: scores, k: logprobK)
        }
        let deferredNonFinite: MLXArray?
        if let nonFinite,
            windowLogits == nil && shortlist == nil && accept == nil
                && scores.ndim == 1 && scores.dtype == .int32
                && nonFinite.ndim == 1 && nonFinite.dtype == .int32
        {
            deferredNonFinite = nonFinite
        } else {
            if let nonFinite {
                scores = CBv2NonFiniteLogits.invalidatingTargets(scores, flags: nonFinite)
            }
            deferredNonFinite = nil
        }
        return (
            scores, deferredNonFinite, accept, hidden, constraintLogits, naturalGrammar,
            stepMasked?.failures, shortlist, policyTopTwo,
            eagerCacheInnerState(caches) + capturedInnerState, diagnostics, recurrent,
            logprobs, joined, activationWindow, useRectangular
        )
    }

    /// The logprob gather of ordinary decode (`LogitsPipelineV2.process`
    /// stage 0, then `CBv2Logprobs.gather`) over every verify position: raw
    /// window logits `[B, W, vocab]` flattened to `[B * W, vocab]`, each row
    /// scored at the target's own token there (`tokens` `[B, W]`). On a
    /// `.rectangularExact` target each row equals the logits of the one-token
    /// decode step at that position, so the values are drafter-off's.
    static func mtpWindowLogprobs(
        logits: MLXArray, tokens: MLXArray, k: Int
    ) -> CBv2Logprobs.Gathered {
        let raw = logits.reshaped([-1, logits.dim(-1)]).asType(.float32)
        return CBv2Logprobs.gather(
            rawLogprobs: raw - logSumExp(raw, axis: -1, keepDims: true),
            sampledTokens: tokens.reshaped([-1]), k: k)
    }

    /// Top-`size` token ids per verify position plus their probability mass
    /// scaled to int32 parts-per-million. nil when the shortlist would not
    /// actually narrow the head.
    static func mtpDraftShortlist(
        logits: MLXArray, size: Int
    ) -> (ids: MLXArray, massScaled: MLXArray)? {
        let vocabulary = logits.dim(-1)
        guard size > 0, size < vocabulary else { return nil }
        // argPartition guarantees positions kth... hold the largest values
        // (unsorted — argmax over the gathered rows doesn't need order).
        let ids = argPartition(logits, kth: vocabulary - size, axis: -1)[
            .ellipsis, (vocabulary - size)...]
        let values = takeAlong(logits, ids, axis: -1).asType(.float32)
        let mass = sum(
            exp(values - logSumExp(logits.asType(.float32), axis: -1, keepDims: true)),
            axis: -1)
        return (ids.asType(.int32), (mass * 1_000_000).asType(.int32))
    }
}

extension EngineLoopV2 {
    /// MTP verify positions: equal planes by construction (`decodeDeltas`),
    /// so a Qwen4 target with the text-position switch on takes the canonical
    /// `[B, length]` form and skips per-layer plane-equality readbacks. Other
    /// models keep the broadcast planes their M-RoPE requires.
    func mtpVerifyPositionIds(
        rows: [CBv2MTPRowWork], cacheOffsets: [Int], length: Int
    ) -> MLXArray? {
        let states = rows.map(\.rec.request.positionState)
        if qwen4DecodeTextPositionsActive && Self.isQwen4Target(layerKinds) {
            return CBv2PositionState.decodeTextPositionIds(
                states: states, cacheOffsets: cacheOffsets, length: length)
        }
        return CBv2PositionState.decodePositionIds(
            states: states, cacheOffsets: cacheOffsets, length: length)
    }
}
