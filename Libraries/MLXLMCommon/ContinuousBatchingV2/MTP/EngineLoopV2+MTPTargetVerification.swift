// EngineLoopV2+MTPTargetVerification.swift
//
// Target-authoritative scoring strategies for one known MTP draft chain.

import Foundation
import MLX
import MLXFast

private let cbv2MTPJoinTokensEnabled: Bool = {
    let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MTP_JOIN_TOKENS"]?
        .lowercased()
    return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
}()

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
        driver mtp: CBv2MTPRoundDriver
    ) throws -> (
        scores: MLXArray, nonFinite: MLXArray?, accept: MLXArray?, hidden: MLXArray,
        constraintLogits: MLXArray?,
        shortlist: (ids: MLXArray, massScaled: MLXArray)?,
        policyTopTwo: (ids: MLXArray, values: MLXArray)?,
        cacheInnerState: [MLXArray],
        diagnostics: [CBv2LogitDiagnosticPacket],
        recurrent: [CBv2RequestID: [CBv2RecurrentStateEvaluation]],
        logprobs: CBv2Logprobs.Gathered?
    ) {
        precondition(!columns.isEmpty, "CBv2 MTP: target verification requires a seed column")
        let verifyWidth = draftBlock.map { 1 + $0.dim(1) } ?? columns.count
        let caches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
        // Raw logits are retained only for grammar-verified rows; rows in an
        // opted-in free span are scored on the masked window below.
        let hasConstraints = rows.contains {
            $0.rec.request.tokenConstraint != nil && mtpFreeSpan($0.rec) == nil
        }
        var constraintColumns: [MLXArray] = []
        var constraintLogits: MLXArray?
        // Rows that request logprobs (admitted by `mtpLogprobRowEligible`)
        // gather them from the raw window logits below.
        let logprobK = rows.reduce(0) { max($0, $1.rec.request.sampling.topLogprobs) }
        var logprobColumns: [MLXArray] = []
        var windowLogits: MLXArray?
        var scores: MLXArray
        var accept: MLXArray?
        let nonFinite: MLXArray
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
        let verifyParams = useTargetPrefix ? rows.map(\.rec.request.sampling) : []
        let spanSampler =
            rows.contains { mtpFreeSpan($0.rec) != nil }
            ? sampler as? any CBv2FreeSpanSampler : nil
        let verifyIDs = (useTargetPrefix || spanSampler != nil) ? rows.map(\.rec.id) : []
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
                spanSampler?.maskFreeSpanVerification(rawLogits, requestIDs: verifyIDs)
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
            for cache in serializingCaches {
                cache.mtpSerializesRectangularAttention = true
                cache.mtpBatchesRectangularAttention =
                    mtp.drafter.prefersBatchedRectangularAttention
                cache.mtpBatchesRectangularColumnsAsRows =
                    mtp.drafter.batchesVerifyColumnsAsDecodeRows
            }
            defer {
                for cache in serializingCaches {
                    cache.mtpSerializesRectangularAttention = false
                    cache.mtpBatchesRectangularAttention = false
                    cache.mtpBatchesRectangularColumnsAsRows = false
                }
            }
            let tokens: MLXArray
            if let db = draftBlock, cbv2MTPJoinTokensEnabled,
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
            // A native paged rectangular step plans the whole window as one
            // attention owner; its reads must finish construction before sealing.
            let nativePagedWork = CBv2NativePagedMTPWork.current
            let windowWork = try nativePagedWork?.prepareWindow()
            // Every position of this window is scored by the plain argmax and
            // nothing else reads its logits: offer the model the certified
            // head, as ordinary greedy decode does (`CBv2CertifiedTokens`).
            let certified: CBv2CertifiedTokenRequest? = {
                guard CBv2CertifiedTokenRequest.enabled, recurrentModel != nil,
                    !useTargetPrefix, spanSampler == nil, !hasConstraints, logprobK == 0,
                    logitDiagnostic == nil, !mtp.usesMarginalPolicy,
                    (mtp.drafter as? any CBv2MTPRequestStatefulDrafter)?.draftShortlistSize == nil,
                    let certifying = model as? any CBv2CertifiedTokenModel,
                    certifying.cbv2SupportsCertifiedTokens
                else { return nil }
                return CBv2CertifiedTokenRequest(
                    vocabularySize: certifying.cbv2CertifiedVocabularySize,
                    greedy: Array(repeating: true, count: tokens.dim(0) * tokens.dim(1)),
                    temperature: nil, noise: nil)
            }()
            let output: (logits: MLXArray, lastHidden: MLXArray)
            if let recurrentModel {
                // Capture-verify: ONE transaction per row spans the whole
                // window; the model stages [1+k, ...] captured stacks per
                // recurrent layer. Finalize commits the accepted position
                // (device-side slice) or rolls the transaction back — no
                // repair forward on either path.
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
                output = try SwitchGLUSortScope.$minimumAssignments.withValue(
                    mtp.drafter.verifySortMinimumAssignments
                ) {
                    try withQwen4PositionScope(
                        ids: rows.map(\.rec.id), positionIds: positionIds
                    ) {
                        try CBv2MTPVerificationDraftTokens.$current.withValue(verifyDrafts) {
                            try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                                try checkedModelForward(phase: .mtpVerification) {
                                    recurrentModel.forwardWithHiddenCaptured(
                                        tokens: tokens, caches: caches, recurrentState: evaluations,
                                        positionIds: positionIds)
                                }
                            }
                        }
                    }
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
                output = try SwitchGLUSortScope.$minimumAssignments.withValue(
                    mtp.drafter.verifySortMinimumAssignments
                ) {
                    try checkedModelForward(phase: .mtpVerification) {
                        mtp.model.forwardWithHidden(tokens: tokens, caches: caches)
                    }
                }
            }
            if let nativePagedWork, let windowWork {
                try nativePagedWork.closeWindow(windowWork)
            }
            if hasConstraints { constraintLogits = output.logits }
            if logprobK > 0 { windowLogits = output.logits }
            if let certified, let targets = certified.tokens, let flags = certified.nonFinite {
                // `output.logits` is a placeholder; tokens and flags are the
                // full product's 1D `[B * W]` int32 arrays. Defer invalidation
                // so `mtpBuildVerifyGraph` fuses invalidation + packet concat into 1 op.
                scores = targets
                nonFinite = flags
            } else {
                // Flag the model's logits before a host sampler sees them.
                nonFinite = stepNonFiniteFlags(output.logits, keptAxes: 2)
                if mtp.usesRequestStatefulDrafter
                    && (mtp.usesMarginalPolicy || recurrentModel == nil)
                {
                    guard let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding else {
                        preconditionFailure(
                            "CBv2 request-stateful rectangular MTP target lacks top-two provider")
                    }
                    let batch = output.logits.dim(0)
                    let width = output.logits.dim(1)
                    let vocabulary = output.logits.dim(2)
                    let flat = output.logits.reshaped([1, batch * width, vocabulary])
                    let topTwo = provider.cbv2MTPTopTwo(flat)
                    policyTopTwo = (
                        topTwo.ids.reshaped([batch, width, 2]).asType(.int32),
                        topTwo.values.reshaped([batch, width, 2]).asType(.float32)
                    )
                }
                if useTargetPrefix || spanSampler != nil {
                    let drafts: MLXArray? =
                        typicalDelta != nil
                        ? (draftBlock ?? concatenated(Array(columns.dropFirst()), axis: 1)) : nil
                    let scored = scoreColumns(output.logits, columnOffset: 0, drafts: drafts)
                    scores = scored.scores
                    accept = scored.accept
                } else if let policyTopTwo {
                    scores = policyTopTwo.ids[0..., 0..., 0]
                } else {
                    scores = argMax(output.logits, axis: -1).asType(.int32)
                }
                captureDiagnostics(
                    output.logits, columnOffset: 0, phase: "rectangular_verify",
                    topTwo: policyTopTwo)
            }
            hidden = output.lastHidden
            // Draft-head shortlist (rectangular only; the serial oracle stays
            // byte-identical to the shipped path): each verify position's
            // target top-K ids feed the NEXT round's shortlisted draft, and
            // the captured probability mass rides the acceptance packet so
            // finalize can gate coverage without an extra host sync.
            if let size = (mtp.drafter as? any CBv2MTPRequestStatefulDrafter)?
                .draftShortlistSize
            {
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
        if windowLogits == nil && shortlist == nil && accept == nil
            && scores.ndim == 1 && scores.dtype == .int32
            && nonFinite.ndim == 1 && nonFinite.dtype == .int32
        {
            deferredNonFinite = nonFinite
        } else {
            scores = CBv2NonFiniteLogits.invalidatingTargets(scores, flags: nonFinite)
            deferredNonFinite = nil
        }
        return (
            scores, deferredNonFinite, accept, hidden, constraintLogits, shortlist, policyTopTwo,
            eagerCacheInnerState(caches) + capturedInnerState, diagnostics, recurrent,
            logprobs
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
