// EngineLoopV2+MTPPlanning.swift
//
// MTP row eligibility and step-global scheduler planning.

extension EngineLoopV2 {

    /// Per-row hard gates. Ineligible rows remain ordinary target rows and do
    /// not contribute MTP skip metrics.
    ///
    /// The historical `temperature == 0` gate is lifted when the drafter
    /// opted into target-prefix acceptance AND the installed sampler can
    /// pre-sample verify positions with the request's real sampler semantics
    /// (`CBv2StepSampler.mtpVerifySample`): every committed token is then a
    /// genuine target sample, which is exact for the output distribution at
    /// any temperature/top-p/top-k/min-p. Opted-in constrained rows instead
    /// use the ordinary sampler on their committed prefix at finalization
    /// (grammar verification), and opted-in free spans accept only pure
    /// same-state previews. Presence/frequency penalties pass only under the
    /// penalty opt-in (`mtpPenaltiesEligible`), stop strings only under the
    /// stop-string opt-in (`effectiveStopStringSpeculation`; finalize confirms
    /// token by token through the detokenizer), repetition penalty only under
    /// its own opt-in (`mtpRepetitionPenaltyEligible`). Logprob capture and
    /// bias keep their gates.
    func mtpBasicEligible(_ rec: CBv2ScheduledRequest) -> Bool {
        mtpPlanHistoryEligible(rec)
            && (rec.request.tokenConstraint.map(grammarMTPTakes) ?? true
                || mtpFreeSpan(rec) != nil)
    }

    /// `mtpHistoryEligible` for the plan being made: a request with images that
    /// `mtpHoldsMediaRow` holds is ineligible until it is alone again.
    func mtpPlanHistoryEligible(_ rec: CBv2ScheduledRequest) -> Bool {
        !mtpHoldsMediaRow(rec) && mtpHistoryEligible(rec)
    }

    /// `mediaRowsDraftOnlyAlone`: while another request runs, in its prompt or
    /// its answer, a request with images plans as it does without
    /// `mediaHistoryStartsAtAnswer`. It neither drafts nor keeps history, and
    /// rows decoding beside it stay plain. `beginMTPPlan` releases its history,
    /// which starts again at the first plan that finds the request alone.
    func mtpHoldsMediaRow(_ rec: CBv2ScheduledRequest) -> Bool {
        mtpMediaRowsHeld && multimodalByID[rec.id]?.spans.isEmpty == false
    }

    /// Fixed per plan: `mtpWantsStep` and `beginMTPPlan` refresh it. Work in
    /// flight finalizes under `mtpHistoryEligible`, which it does not change.
    /// A waiting request counts: this plan may admit it after the refresh.
    private func refreshMTPMediaRowsHeld() {
        guard let mtp, mtp.mediaRowsDraftOnlyAlone else { return }
        mtpMediaRowsHeld =
            !scheduler.waiting.isEmpty
            || scheduler.running.lazy.filter { !$0.isPaused && !$0.cancelRequested }
                .prefix(2).count > 1
    }

    /// Protected spans still own trusted history for later free-span rounds.
    /// Whole-request exclusions apply to both history and drafting.
    func mtpHistoryEligible(_ rec: CBv2ScheduledRequest) -> Bool {
        // Opted-in native media is target-only for its complete immutable
        // request lifetime, including text tails, preemption and recompute.
        mtp?.registerTargetOnlyMedia(rec.request)
        return mtpIneligibility(rec).isEmpty
    }

    /// Every whole-request gate of `mtpHistoryEligible` that the row fails.
    /// Reads only; no allocation.
    func mtpIneligibility(_ rec: CBv2ScheduledRequest) -> CBv2MTPIneligibility {
        let sampling = rec.request.sampling
        return Self.mtpIneligibility(
            targetOnlyMedia: mtp?.requiresTargetOnlyMedia(rec.request) == true,
            // A reasoning budget keeps the whole request target-only: no drafts
            // and no assistant history.
            reasoningBudget: rec.request.reasoningBudget != nil,
            constraintEligible: rec.request.tokenConstraint.map(grammarMTPTakes) ?? true
                || mtpSpanConstraint(rec) != nil,
            samplingEligible: sampling.temperature == 0
                || (mtp?.targetPrefixAcceptance == true && sampler.supportsMTPTargetPrefix),
            logprobs: !mtpLogprobRowEligible(rec),
            logitBias: !mtpLogitBiasEligible(rec),
            repetitionPenalty: !mtpRepetitionPenaltyEligible(rec),
            penaltiesEligible: mtpPenaltiesEligible(rec),
            stopStringsEligible: rec.request.stopStrings.isEmpty
                || mtp?.config.effectiveStopStringSpeculation == true,
            // The current multimodal seam does not return trusted pre-norm
            // hidden rows from embedding-spliced forwards. Only persistent-history
            // drafters require those rows; stateless Gemma keeps its established
            // frozen-KV multimodal path. A drafter whose history may start at
            // the answer takes the request once its whole prompt is committed.
            multimodalHistoryEligible: Self.mtpMultimodalHistoryEligible(
                hasSpans: multimodalByID[rec.id]?.spans.isEmpty == false,
                tracksPersistentHistory: mtp?.tracksPersistentHistory == true)
                || (mtp?.mediaHistoryStartsAtAnswer == true && Self.mtpAnswerStarted(rec)))
    }

    /// The request's whole prompt is computed and its first answer token is
    /// confirmed, so every later row is an ordinary token forward. False again
    /// while a preempted request recomputes its prompt.
    static func mtpAnswerStarted(_ rec: CBv2ScheduledRequest) -> Bool {
        rec.generatedTokenCount > 0
            && rec.numComputedTokens >= rec.request.promptTokens.count
    }

    static func mtpIneligibility(
        targetOnlyMedia: Bool, reasoningBudget: Bool, constraintEligible: Bool,
        samplingEligible: Bool, logprobs: Bool, logitBias: Bool, repetitionPenalty: Bool,
        penaltiesEligible: Bool, stopStringsEligible: Bool, multimodalHistoryEligible: Bool
    ) -> CBv2MTPIneligibility {
        var reasons: CBv2MTPIneligibility = []
        if targetOnlyMedia { reasons.insert(.media) }
        if reasoningBudget { reasons.insert(.reasoningBudget) }
        if !constraintEligible { reasons.insert(.grammar) }
        if !samplingEligible { reasons.insert(.sampling) }
        if logprobs { reasons.insert(.logprobs) }
        if logitBias { reasons.insert(.logitBias) }
        if repetitionPenalty { reasons.insert(.repetitionPenalty) }
        if !penaltiesEligible { reasons.insert(.penalties) }
        if !stopStringsEligible { reasons.insert(.stopStrings) }
        if !multimodalHistoryEligible { reasons.insert(.multimodalHistory) }
        return reasons
    }

    /// Once per request, at its first token and only with an MTP round
    /// driver: the whole-request gates it fails, on its exported timing.
    func stampMTPIneligibility(_ rec: CBv2ScheduledRequest) {
        guard mtp != nil, rec.timing.mtpIneligibilityBits == 0 else { return }
        rec.timing.mtpIneligibility = mtpIneligibility(rec)
    }

    /// Presence/frequency penalties live in the sampler's incremental row
    /// state. A penalty row may draft only when the engine opted in and the
    /// kill switch is not set (`CBv2MTPConfig.effectivePenaltySpeculation`), the drafter opted into
    /// target-prefix acceptance and the sampler re-derives the penalties per
    /// verify position (`supportsMTPPenaltyVerification`; such rows always
    /// accept exactly). Constrained rows keep the historical exclusion.
    func mtpPenaltiesEligible(_ rec: CBv2ScheduledRequest) -> Bool {
        let sampling = rec.request.sampling
        guard CBv2MTPVerifyPenalties.applies(sampling) else { return true }
        return Self.mtpPenaltyRowEligible(
            switchOn: mtp?.config.effectivePenaltySpeculation == true,
            targetPrefix: mtp?.targetPrefixAcceptance == true && sampler.supportsMTPTargetPrefix,
            penaltyVerification: sampler.supportsMTPPenaltyVerification,
            constrained: rec.request.tokenConstraint != nil,
            finite: sampling.presencePenalty.isFinite && sampling.frequencyPenalty.isFinite)
    }

    /// A row with a repetition penalty may draft only when the engine opted in
    /// and the kill switch is not set
    /// (`CBv2MTPConfig.effectiveRepetitionPenaltySpeculation`), the drafter
    /// opted into target-prefix acceptance and the sampler re-derives the
    /// penalty per verify position over the same window ordinary decode uses
    /// (`supportsMTPRepetitionPenaltyVerification`; such rows always accept
    /// exactly). Constrained rows keep the historical exclusion. Without the
    /// opt-in every `repetitionPenalty != 1` row stays target-only, as before.
    func mtpRepetitionPenaltyEligible(_ rec: CBv2ScheduledRequest) -> Bool {
        let sampling = rec.request.sampling
        guard sampling.repetitionPenalty != 1 else { return true }
        return Self.mtpPenaltyRowEligible(
            switchOn: mtp?.config.effectiveRepetitionPenaltySpeculation == true,
            targetPrefix: mtp?.targetPrefixAcceptance == true && sampler.supportsMTPTargetPrefix,
            penaltyVerification: sampler.supportsMTPRepetitionPenaltyVerification,
            constrained: rec.request.tokenConstraint != nil,
            finite: sampling.repetitionPenalty.isFinite)
    }

    /// A row with a `logit_bias` may draft only when the engine opted in and
    /// the kill switch is not set (`CBv2MTPConfig.effectiveLogitBiasSpeculation`),
    /// the drafter opted into target-prefix acceptance and the sampler adds the
    /// bias at every verify position (`supportsMTPLogitBiasVerification`; such
    /// rows always accept exactly). Constrained rows keep the historical
    /// exclusion. Without the opt-in every bias row stays target-only.
    func mtpLogitBiasEligible(_ rec: CBv2ScheduledRequest) -> Bool {
        let sampling = rec.request.sampling
        guard !sampling.logitBias.isEmpty else { return true }
        return Self.mtpLogitBiasRowEligible(
            switchOn: mtp?.config.effectiveLogitBiasSpeculation == true,
            targetPrefix: mtp?.targetPrefixAcceptance == true && sampler.supportsMTPTargetPrefix,
            biasVerification: sampler.supportsMTPLogitBiasVerification,
            constrained: rec.request.tokenConstraint != nil,
            finite: sampling.logitBias.values.allSatisfy(\.isFinite))
    }

    static func mtpLogitBiasRowEligible(
        switchOn: Bool, targetPrefix: Bool, biasVerification: Bool,
        constrained: Bool, finite: Bool
    ) -> Bool {
        switchOn && targetPrefix && biasVerification && !constrained && finite
    }

    static func mtpPenaltyRowEligible(
        switchOn: Bool, targetPrefix: Bool, penaltyVerification: Bool,
        constrained: Bool, finite: Bool
    ) -> Bool {
        switchOn && targetPrefix && penaltyVerification && !constrained && finite
    }

    static func mtpMultimodalHistoryEligible(
        hasSpans: Bool, tracksPersistentHistory: Bool
    ) -> Bool {
        !hasSpans || !tracksPersistentHistory
    }

    /// A row that requests logprobs drafts only under the logprob opt-in
    /// (`CBv2MTPConfig.effectiveLogprobSpeculation`: exact acceptance on a
    /// `.rectangularExact` target, whose verify logits equal a one-token
    /// decode step's) and without a token constraint. Its committed tokens'
    /// logprobs are then gathered from the verify window
    /// (`EngineLoopV2+MTPTargetVerification`).
    func mtpLogprobRowEligible(_ rec: CBv2ScheduledRequest) -> Bool {
        rec.request.sampling.topLogprobs == 0
            || (mtp?.config.effectiveLogprobSpeculation == true
                && rec.request.tokenConstraint == nil)
    }

    /// Only the explicit native fallback may remove media/ineligible rows from
    /// the head batch count, and only in a cohort actually containing media, a
    /// logprob row or, on a row-exact recurrent fallback target, any other
    /// ineligible row (stop strings or penalties without their opt-ins, logit bias). Such a row never
    /// drafts; its one-token decode beside verifying rows is exact (row-exact
    /// decode, ordinary sampler), so the other rows keep speculating.
    /// All-row target costs, token/KV headroom and reservations stay unchanged.
    /// With no opt-in or such row, return the historical cohort verbatim.
    private func mtpDraftBatchRows(_ rows: [CBv2ScheduledRequest]) -> [CBv2ScheduledRequest] {
        guard let mtp,
            rows.contains(where: {
                mtp.requiresTargetOnlyMedia($0.request)
                    || (mtp.supportsRequestScopedMediaFallback
                        && $0.request.sampling.topLogprobs != 0 && !mtpLogprobRowEligible($0))
                    || (mtp.ineligibleRowsDecodeBesideSpeculation && !mtpBasicEligible($0))
            })
        else {
            return rows
        }
        return rows.filter { rec in
            guard mtpBasicEligible(rec), let state = kvStates[rec.id] else { return false }
            return Self.mtpStorageEligible(state)
        }
    }

    /// Every storage-owning row must support value-exact multi-token writes
    /// and rollback. Kept internal for backend contract tests.
    static func mtpStorageEligible(_ state: [CBv2SequenceKV?]) -> Bool {
        state.allSatisfy { $0?.supportsSpeculativeWrites ?? true }
    }

    private enum CBv2MTPPlanAction {
        case round(k: Int)
        case seed
        case none
    }

    private func mtpCachedStorageEligible(
        for id: CBv2RequestID, state: [CBv2SequenceKV?]
    ) -> Bool {
        if let single = mtpPlanSingleStorageEligible, single.id == id {
            return single.eligible
        }
        if let cached = mtpPlanStorageEligibleByID[id] {
            return cached
        }
        return Self.mtpStorageEligible(state)
    }

    private func mtpPlanAction(
        for rec: CBv2ScheduledRequest, recordSkips: Bool
    ) -> CBv2MTPPlanAction {
        guard let mtp else { return .none }
        guard mtpPlanHistoryEligible(rec) else { return .none }
        let depth = mtp.planDepth
        guard let state = kvStates[rec.id] else { return .none }
        guard mtpCachedStorageEligible(for: rec.id, state: state) else {
            if recordSkips { mtp.recordSkip("kv_unsupported") }
            return .none
        }

        let remainingToLength = rec.request.maxTokens - rec.generatedTokenCount
        if !mtpBasicEligible(rec) {
            return mtp.tracksPersistentHistory && remainingToLength > 0 ? .seed : .none
        }
        if mtp.forceSeedPlan {
            return remainingToLength > 0 ? .seed : .none
        }
        if depth == 0 {
            return mtp.tracksPersistentHistory && remainingToLength > 0 ? .seed : .none
        }

        // Verify writes 1+k entries at [C-1, C-1+k]. A seed only pays off
        // when a full round can follow after its one generated token.
        switch mtp.validatedCarry(for: rec) {
        case .valid(let carry):
            guard remainingToLength >= depth else {
                if recordSkips { mtp.recordSkip("max_tokens") }
                return .none
            }
            let extK = Self.mtpLookupExtendK
            if extK > depth,
                CBv2PromptSAM.enabled,
                Self.mtpPromptLookupEnabled,
                Self.mtpLookupSkipDSparkEnabled,
                mtpPlanSingleStorageEligible?.id == rec.id,
                scheduler.running.count == 1,
                mtp.planDepthLimitForTesting == nil,
                mtp.drafter is any CBv2MTPExternalDraftBypassing,
                mtp.config.acceptance == .exact,
                mtp.config.verificationMode == .rectangularExact,
                rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
                rec.request.tokenConstraint == nil,
                rec.request.stopStrings.isEmpty,
                rec.request.sampling.topLogprobs == 0,
                remainingToLength >= extK + 1,
                1 + extK <= scheduler.config.maxBatchedTokensPerStep,
                capacity?.hasHeadroom(
                    additionalTokens: rec.capacityTokensForChunk(
                        start: rec.numComputedTokens, count: 1 + extK)) ?? true
            {
                let proposal = Self.mtpPromptLookup(
                    rec.tokens, carry: carry.token, minK: depth, maxK: extK,
                    requestID: rec.id, store: mtp.promptSuffixStore)
                mtp.storePlannedLookup(
                    id: rec.id, tokensCount: rec.tokens.count, carryToken: carry.token,
                    minK: depth, proposal: proposal)
                if let proposal {
                    return .round(k: proposal.count)
                }
            }
            return .round(k: depth)
        case .stale:
            if recordSkips { mtp.recordSkip("carry_invalid") }
            fallthrough
        case .none:
            guard remainingToLength >= depth + 1 else { return .none }
            return .seed
        }
    }

    /// Scheduler speculation hook for one decode-ready running row.
    func mtpPlanSpeculation(for rec: CBv2ScheduledRequest) -> Int {
        guard let mtp else { return 0 }
        switch mtpPlanAction(for: rec, recordSkips: true) {
        case .round(let k):
            mtp.markRound(rec.id, k: k)
            return k
        case .seed:
            mtp.markSeed(rec.id)
            return 0
        case .none:
            return 0
        }
    }

    /// Break the chained fast path when the next step must seed or verify.
    func mtpWantsStep(ids: [CBv2RequestID]) -> Bool {
        guard let mtp else { return false }
        refreshMTPMediaRowsHeld()
        let rows = ids.compactMap { scheduler.record(for: $0) }
        if mtp.config.fixedDraftTokens == 0, mtp.usesRequestStatefulDrafter {
            return false
        }
        let batchRows = mtpDraftBatchRows(rows)
        // Preserve the old ids.count guard for unresolved/stale ids too.
        let withinBatchGate =
            batchRows.count + (ids.count - rows.count) <= mtp.config.maxSpeculativeBatch
        let canSpeculate =
            withinBatchGate && rows.count == ids.count
            && !mtpGrammarCohortHoldsPlain(rows) && mtpRowsCanSpeculate(batchRows)
        let decision = mtp.previewDecision(
            plannedDecodeRows: ids.count, canSpeculate: canSpeculate)
        let eligible = rows.filter { rec in
            guard mtpPlanHistoryEligible(rec), let state = kvStates[rec.id] else { return false }
            return Self.mtpStorageEligible(state)
        }
        guard !eligible.isEmpty else { return false }
        // Every positive-cap stateful Qwen request owns trusted target
        // history, including fixed-depth requests temporarily forced to k=0
        // by batch/headroom pressure. Route those target-only steps through
        // the hidden-returning MTP path. Explicit fixed k=0 has no history
        // ownership and remains on ordinary chained decode. A drafter that
        // takes ordinary-decode history keeps chaining while no row can
        // speculate and, when it opts in to depth-zero chaining, while the
        // next plan would run at depth zero (`mtpPreviewRunsAsOrdinaryDecode`);
        // the chained launch captures hidden for finalize.
        if mtp.tracksPersistentHistory {
            guard mtpFeedsHistoryFromOrdinaryDecode else { return true }
            guard canSpeculate, mtp.depthZeroChaining else { return canSpeculate }
            return !mtpPreviewRunsAsOrdinaryDecode()
        }
        if decision.depth == 0 {
            if mtp.config.verificationMode == .automatic,
                mtp.maximumAutomaticDepth(plannedDecodeRows: ids.count) == 0
            {
                return false
            }
            return canSpeculate && mtp.requiresNonChainedDepthZeroProbe(decision)
        }
        guard canSpeculate else { return false }
        // The plan clamps to depth zero (`prompt_limit`): stay chained.
        if mtpPromptLimitHoldsPlan(mtpPlanEligibleRows(rows), driver: mtp) { return false }
        return eligible.allSatisfy { rec in
            let remaining = rec.request.maxTokens - rec.generatedTokenCount
            return mtp.hasValidCarry(for: rec)
                ? remaining >= 1
                : remaining >= 2
        }
    }

    /// A depth-k round verifies and can emit k+1 target tokens. Reserve one
    /// output slot for the mandatory target token, even when a carry already
    /// exists. A draft with only one output slot left cannot avoid any target
    /// work. Apply this bound to every offer, including fixed and exploration
    /// depths, using the shortest row's budget for the common rectangle.
    static func mtpDepthWithinOutputBudget(
        offeredDepth: Int, remainingTokens: [Int]
    ) -> Int {
        guard offeredDepth > 0, !remainingTokens.isEmpty else { return 0 }
        return remainingTokens.reduce(offeredDepth) { depth, remaining in
            min(depth, remaining > 1 ? remaining - 1 : 0)
        }
    }

    /// The static cohort cap (`CBv2MTPRequestStatefulDrafter.cohortMaximumDraftRows`):
    /// a plan of at least `maximumRows` decode rows runs at depth zero. Nil
    /// or a non-positive cap never holds.
    static func mtpCohortHoldsDepthZero(plannedDecodeRows: Int, maximumRows: Int?) -> Bool {
        guard let maximumRows, maximumRows > 0 else { return false }
        return plannedDecodeRows >= maximumRows
    }

    /// A row whose committed tokens grammar verification samples: a token
    /// constraint outside an opted-in free span.
    private func mtpGrammarVerifiedRow(_ rec: CBv2ScheduledRequest) -> Bool {
        rec.request.tokenConstraint != nil && mtpFreeSpan(rec) == nil
    }

    /// Whether these rows' rounds are plain-step windows
    /// (`CBv2MTPDrafter.verifiesLoneGrammarRowAsPlainSteps`): one row whose
    /// grammar this engine verifies.
    func mtpVerifiesAsPlainSteps(_ rows: [CBv2ScheduledRequest]) -> Bool {
        guard rows.count == 1, let mtp, mtp.drafter.verifiesLoneGrammarRowAsPlainSteps,
            let constraint = rows[0].request.tokenConstraint
        else { return false }
        return grammarMTPTakes(constraint) && mtpFreeSpan(rows[0]) == nil
    }

    /// Whether a request draws its tokens, as the sampler decides it: by the temperature
    /// alone. At temperature 0 top-p, top-k and min-p leave the best token the best one.
    static func drawsTokens(_ sampling: CBv2SamplingParams) -> Bool {
        !(sampling.temperature < LogitsPipelineV2.greedyEpsilon)
    }

    /// `constrainedRowsDraftOnlyAlone`: a plan of more decode rows than
    /// `constrainedRowsMaximumDraftRows` (one, or two with a neighbour
    /// allowed) that holds a grammar-verified row cannot speculate, as when
    /// grammar-aware MTP is off and that row is ineligible. The depth controller then sees
    /// the same ineligible plan (no offered or exploration depth, no cost or
    /// cadence sample, its window cancelled), so the cohort's rows find the
    /// controller as a target-only cohort would have left it. So does a lone
    /// grammar-verified row under `constrainedRowsDraftOnlyInCompany`.
    private func mtpGrammarCohortHoldsPlain(_ rows: [CBv2ScheduledRequest]) -> Bool {
        guard let mtp, grammarMTPEnabled else { return false }
        if rows.count == 1, mtp.config.constrainedRowsDraftOnlyInCompany {
            return mtpGrammarVerifiedRow(rows[0])
        }
        guard mtp.constrainedRowsDraftOnlyAlone,
            rows.count > mtp.constrainedRowsMaximumDraftRows
        else { return false }
        return rows.contains(where: mtpGrammarVerifiedRow)
    }

    /// Decode rows of the next scheduler plan, as `beginMTPPlan` counts them.
    private func mtpPlanDecodeRows() -> [CBv2ScheduledRequest] {
        scheduler.running.filter { !$0.isPaused && !$0.cancelRequested && $0.isDecodeReady }
    }

    private func mtpPlanEligibleRows(
        _ rows: [CBv2ScheduledRequest]
    ) -> [CBv2ScheduledRequest] {
        rows.filter { rec in
            guard mtpBasicEligible(rec), let state = kvStates[rec.id] else { return false }
            return Self.mtpStorageEligible(state)
        }
    }

    /// The prompt-length gate (`CBv2MTPConfig.maxDraftPromptTokens`) holds a
    /// plan at depth zero only when every eligible row is over the limit; a
    /// row over it beside one under it keeps the plan's depth.
    private func mtpPromptLimitHoldsPlan(
        _ eligibleRows: [CBv2ScheduledRequest], driver mtp: CBv2MTPRoundDriver
    ) -> Bool {
        mtp.config.cohortExceedsDraftLimit(
            promptTokenCounts: eligibleRows.map { $0.request.promptTokens.count })
    }

    /// The per-row clamps `beginMTPPlan` applies to an offered decision, in
    /// order. Each clamp lowers the depth and, like `clampPlanDepth`, makes
    /// the decision a non-exploration one. `clamp` receives every applied
    /// clamp (nil for a preview, which leaves the driver untouched). The one
    /// definition keeps the chain predicate and the plan in step.
    private func mtpClampedPlanDecision(
        _ decision: CBv2MTPDepthDecision, rows: [CBv2ScheduledRequest],
        eligibleRows: [CBv2ScheduledRequest], driver mtp: CBv2MTPRoundDriver,
        clamp: ((Int, String) -> Void)?
    ) -> (depth: Int, isExploration: Bool) {
        var depth = decision.depth
        var isExploration = decision.isExploration
        func lower(to requested: Int, reason: String) {
            let newDepth = min(max(requested, 0), depth)
            guard newDepth != depth else { return }
            depth = newDepth
            isExploration = false
            clamp?(newDepth, reason)
        }
        if depth > 0,
            Self.mtpCohortHoldsDepthZero(
                plannedDecodeRows: rows.count, maximumRows: mtp.cohortMaximumDraftRows)
        {
            lower(to: 0, reason: "cohort_rows")
        }
        if depth > 0, mtpPromptLimitHoldsPlan(eligibleRows, driver: mtp) {
            lower(to: 0, reason: "prompt_limit")
        }
        if mtp.usesMarginalPolicy, !decision.isExploration, depth > 0, !eligibleRows.isEmpty {
            let verificationLimit = mtp.maximumAutomaticDepth(plannedDecodeRows: rows.count)
            let offered = depth
            let marginalDepth: Int
            if mtp.verifyWidthPlannerEnabled {
                marginalDepth = mtp.verifyWidthMarginalDepth(
                    rows: eligibleRows.map {
                        (id: $0.id, remainingTokens: $0.request.maxTokens - $0.generatedTokenCount)
                    },
                    fixedTokenRows: rows.count - eligibleRows.count,
                    offeredDepth: offered,
                    verificationLimit: verificationLimit)
            } else if eligibleRows.count > 1, mtp.usesBatchDepth {
                marginalDepth = mtp.batchMarginalDepth(
                    rows: eligibleRows.map {
                        (id: $0.id, remainingTokens: $0.request.maxTokens - $0.generatedTokenCount)
                    },
                    fixedTokenRows: rows.count - eligibleRows.count,
                    offeredDepth: offered,
                    verificationLimit: verificationLimit,
                    decodeRowBucket: decision.decodeRowBucket,
                    advancesProbe: clamp != nil)
            } else {
                marginalDepth =
                    eligibleRows.map { rec in
                        mtp.marginalDepth(
                            for: rec.id,
                            offeredDepth: offered,
                            remainingTokens: rec.request.maxTokens - rec.generatedTokenCount,
                            verificationLimit: verificationLimit,
                            decodeRowBucket: decision.decodeRowBucket)
                    }.min() ?? 0
            }
            lower(to: marginalDepth, reason: "marginal_policy")
        }
        if mtp.usesFastAdaptiveDepth, !decision.isExploration, depth > 0, !eligibleRows.isEmpty {
            let verificationLimit = mtp.maximumAutomaticDepth(plannedDecodeRows: rows.count)
            let adaptiveDepth: Int
            if eligibleRows.count == 1 {
                let rec = eligibleRows[0]
                adaptiveDepth = mtp.fastAdaptiveDepth(
                    singleRowID: rec.id,
                    remainingTokens: rec.request.maxTokens - rec.generatedTokenCount,
                    offeredDepth: depth,
                    verificationLimit: verificationLimit)
            } else {
                adaptiveDepth = mtp.fastAdaptiveDepth(
                    rows: eligibleRows.map {
                        (id: $0.id, remainingTokens: $0.request.maxTokens - $0.generatedTokenCount)
                    },
                    offeredDepth: depth,
                    verificationLimit: verificationLimit)
            }
            lower(to: adaptiveDepth, reason: "fast_adaptive")
        }
        if depth > 0 {
            let tailDepth: Int
            if eligibleRows.count == 1 {
                let remaining =
                    eligibleRows[0].request.maxTokens - eligibleRows[0].generatedTokenCount
                tailDepth = remaining > 1 ? min(depth, remaining - 1) : 0
            } else {
                tailDepth = Self.mtpDepthWithinOutputBudget(
                    offeredDepth: depth,
                    remainingTokens: eligibleRows.map {
                        $0.request.maxTokens - $0.generatedTokenCount
                    })
            }
            lower(to: tailDepth, reason: "tail_depth")
        }
        if depth > 0 {
            let stepTokens = rows.count + eligibleRows.count * depth
            let capacityTokens: Int
            if eligibleRows.count == rows.count {
                capacityTokens = rows.reduce(0) { total, rec in
                    total
                        + rec.capacityTokensForChunk(
                            start: rec.numComputedTokens, count: 1 + depth)
                }
            } else {
                let eligibleIDs = Set(eligibleRows.map(\.id))
                capacityTokens = rows.reduce(0) { total, rec in
                    let count = 1 + (eligibleIDs.contains(rec.id) ? depth : 0)
                    return total
                        + rec.capacityTokensForChunk(start: rec.numComputedTokens, count: count)
                }
            }
            if stepTokens > scheduler.config.maxBatchedTokensPerStep {
                lower(to: 0, reason: "step_token_budget")
            } else if !(capacity?.hasHeadroom(additionalTokens: capacityTokens) ?? true) {
                lower(to: 0, reason: "step_kv_headroom")
            }
        }
        if depth > 0, let limit = mtp.planDepthLimitForTesting,
            let cap = limit(rows.map { $0.generatedTokenCount + $0.pendingSamples })
        {
            lower(to: cap, reason: "test_schedule")
        }
        return (depth, isExploration)
    }

    /// Whether the next plan would run as ordinary decode feeding history
    /// (`CBv2MTPRoundDriver.planRunsAsOrdinaryDecode`), computed without
    /// touching the driver: the same rows, gates, offered decision and clamps
    /// as `beginMTPPlan`, which runs right after on the chained path.
    private func mtpPreviewRunsAsOrdinaryDecode() -> Bool {
        guard let mtp else { return false }
        let rows = mtpPlanDecodeRows()
        let batchRows = mtpDraftBatchRows(rows)
        let canSpeculate =
            batchRows.count <= mtp.config.maxSpeculativeBatch
            && !mtpGrammarCohortHoldsPlain(rows) && mtpRowsCanSpeculate(batchRows)
        guard canSpeculate else { return true }
        let decision = mtp.previewPlanDecision(
            plannedDecodeRows: rows.count, canSpeculate: canSpeculate)
        let planned = mtpClampedPlanDecision(
            decision, rows: rows, eligibleRows: mtpPlanEligibleRows(rows), driver: mtp,
            clamp: nil)
        return planned.depth == 0 && !planned.isExploration
    }

    /// The request whose copied drafts get the next step to themselves
    /// (`CBv2MTPRequestStatefulDrafter.planCopyStep`): the one with the most, only while every
    /// live request is writing, and in company only after a step they all shared.
    private func mtpCopyStep(
        _ rows: [CBv2ScheduledRequest]
    ) -> (rec: CBv2ScheduledRequest, depth: Int)? {
        guard let mtp, let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
            stateful.plansCopySteps, mtp.config.acceptance == .exact,
            mtp.config.verificationMode != .serialTarget, !rows.isEmpty,
            scheduler.waiting.isEmpty, scheduler.running.count == rows.count,
            rows.count == 1 || !(mtp.lastPlanWasCopyStep || stateful.copyStepsOnlyAlone)
        else { return nil }
        var best: (rec: CBv2ScheduledRequest, depth: Int)?
        for rec in rows {
            guard mtpBasicEligible(rec), let state = kvStates[rec.id],
                Self.mtpStorageEligible(state), mtp.hasValidCarry(for: rec)
            else { continue }
            let depth = mtp.copyStepDepth(
                for: rec.id, limit: rec.request.maxTokens - rec.generatedTokenCount - 1)
            guard depth > 0 else { continue }
            let fits =
                1 + depth <= scheduler.config.maxBatchedTokensPerStep
                && capacity?.hasHeadroom(
                    additionalTokens: rec.capacityTokensForChunk(
                        start: rec.numComputedTokens, count: 1 + depth)) ?? true
            guard fits, depth > best?.depth ?? 0 else {
                mtp.dropCopyStep(for: rec.id)
                continue
            }
            if let best { mtp.dropCopyStep(for: best.rec.id) }
            best = (rec, depth)
        }
        return best
    }

    /// Select one controller depth for all decode rows in the scheduler plan.
    /// Chunked-prefill neighbors do not change the controller batch bucket.
    func beginMTPPlan() {
        mtpPlanSingleStorageEligible = nil
        if !mtpPlanStorageEligibleByID.isEmpty {
            mtpPlanStorageEligibleByID.removeAll(keepingCapacity: true)
        }
        guard let mtp else { return }
        refreshMTPMediaRowsHeld()
        let writing = mtpPlanDecodeRows()
        let copyStep = mtpCopyStep(writing)
        mtp.lastPlanWasCopyStep = copyStep != nil
        scheduler.decodeStepOwner = copyStep?.rec.id
        let rows = copyStep.map { [$0.rec] } ?? writing
        if rows.count == 1 {
            let rec = rows[0]
            let eligible = kvStates[rec.id].map(Self.mtpStorageEligible) ?? false
            mtpPlanSingleStorageEligible = (rec.id, eligible)
        } else if rows.count > 1 {
            for rec in rows {
                mtpPlanStorageEligibleByID[rec.id] =
                    kvStates[rec.id].map(Self.mtpStorageEligible) ?? false
            }
        }
        let batchRows = CBv2StepProfiler.time("v2.plan.mtp.batchRows") { mtpDraftBatchRows(rows) }
        let withinBatchGate = batchRows.count <= mtp.config.maxSpeculativeBatch
        let grammarHoldsPlain = mtpGrammarCohortHoldsPlain(rows)
        if grammarHoldsPlain { mtp.recordControllerFallback("grammar_cohort") }
        let canSpeculate = CBv2StepProfiler.time("v2.plan.mtp.canSpeculate") {
            withinBatchGate && !grammarHoldsPlain
                && !batchRows.isEmpty
                && batchRows.allSatisfy { rec in
                    guard mtpBasicEligible(rec), let state = kvStates[rec.id] else { return false }
                    return mtpCachedStorageEligible(for: rec.id, state: state)
                }
        }
        CBv2StepProfiler.time("v2.plan.mtp.begin") {
            mtp.beginPlan(
                plannedDecodeRows: rows.count, canSpeculate: canSpeculate,
                rowIDs: rows.map(\.id), plainStepRounds: mtpVerifiesAsPlainSteps(rows),
                draws: rows.count == 1 && Self.drawsTokens(rows[0].request.sampling))
        }
        let eligibleRows: [CBv2ScheduledRequest] =
            (batchRows.count == rows.count && canSpeculate)
            ? rows
            : rows.filter { rec in
                guard mtpBasicEligible(rec), let state = kvStates[rec.id] else { return false }
                return mtpCachedStorageEligible(for: rec.id, state: state)
            }
        _ = mtpClampedPlanDecision(
            mtp.planDecision, rows: rows, eligibleRows: eligibleRows, driver: mtp
        ) { depth, reason in
            mtp.clampPlanDepth(to: depth, reason: reason)
        }
        if let copyStep {
            CBv2WayCounts.took(.copyStep, copyStep.depth)
            mtp.takeCopyStep(depth: copyStep.depth)
        }
        if mtp.planDepth > 0 {
            let carryMissingRows = eligibleRows.filter { !mtp.hasValidCarry(for: $0) }.count
            let carryReadyRows = eligibleRows.count - carryMissingRows
            if carryMissingRows > 0 {
                // Default seeding is step-global: one hidden-returning target
                // step for every eligible row keeps their histories resident.
                // The opt-in keeps the positive depth for a mixed plan.
                let mixedCarryRounds =
                    config.mtpMixedCarryRounds ?? CBv2MTPMixedCarryRounds.envEnabled
                if CBv2MTPMixedCarryRounds.defersSynchronizedSeed(
                    enabled: mixedCarryRounds, carryReadyRows: carryReadyRows,
                    carryMissingRows: carryMissingRows)
                {
                    mtp.recordMixedCarryCohortPlan()
                } else {
                    mtp.forceSynchronizedSeed()
                    mtp.recordControllerFallback("synchronized_seed")
                }
            }
        }

        for rec in rows {
            let storageEligible =
                kvStates[rec.id].map { mtpCachedStorageEligible(for: rec.id, state: $0) } ?? false
            let basicEligible = mtpBasicEligible(rec)
            if basicEligible, kvStates[rec.id] != nil, !storageEligible {
                mtp.recordSkip("kv_unsupported")
            }
            let keepsHistory = mtp.tracksPersistentHistory && mtpPlanHistoryEligible(rec)
            if (!basicEligible && !keepsHistory) || !storageEligible
                || (mtp.planDepth == 0 && !mtp.tracksPersistentHistory)
            {
                mtp.invalidateCarry(rec.id)
            }
        }
        if !rows.isEmpty, !withinBatchGate {
            for _ in batchRows { mtp.recordSkip("batch_gate") }
        }
    }

    private func mtpRowsCanSpeculate(_ rows: [CBv2ScheduledRequest]) -> Bool {
        !rows.isEmpty
            && rows.allSatisfy { rec in
                guard mtpBasicEligible(rec), let state = kvStates[rec.id] else { return false }
                return Self.mtpStorageEligible(state)
            }
    }

    /// True when this scheduler plan carries seed or verify work.
    /// The plan reads the prompt of a request with causal images that leaves
    /// the drafter no history, as with every persistent-history drafter: their
    /// history starts at the answer, if at all.
    func planReadsImagePrompt(_ plan: CBv2StepPlan) -> Bool {
        plan.assignments.contains { assignment in
            guard assignment.numTokens > 1, let rec = scheduler.record(for: assignment.id),
                let images = rec.request.multimodal, images.attention == .causal,
                images.deepstackEmbeddings == nil, multimodalByID[rec.id]?.spans.isEmpty == false
            else { return false }
            let range = Self.mtpPlannedRange(rec, assignment)
            return range.lowerBound < rec.request.promptTokens.count
                && !mtpHistoryEligible(rec) && !mtpRecordsPromptHistory(rec, range: range)
        }
    }

    func mtpRoundNeeded(_ plan: CBv2StepPlan) -> Bool {
        guard let mtp else { return false }
        // Finish a suspended cell on the same path even if its decoder retired.
        if scheduler.mixedPrefillLayers > 0,
            plan.assignments.contains(where: { scheduler.record(for: $0.id)?.prefillSlice != nil })
        {
            return true
        }
        if mtpPlanFeedsHistoryFromOrdinaryDecode(plan) { return false }
        if mtp.planHasMTPWork {
            return plan.assignments.contains {
                mtp.roundMark(for: $0.id) != nil || mtp.isSeedMarked($0.id)
            }
        }
        guard mtp.tracksPersistentHistory else { return false }
        return plan.assignments.contains { assignment in
            guard let rec = scheduler.record(for: assignment.id),
                mtpPlanHistoryEligible(rec)
                    || mtpRecordsPromptHistory(rec, range: Self.mtpPlannedRange(rec, assignment))
            else { return false }
            // Prompt rows acquire their KV state inside execution. Absence
            // here is not ineligibility; route them through the hidden-returning
            // MTP prefill path so persistent history starts at prompt position 0.
            guard let state = kvStates[assignment.id] else { return true }
            return Self.mtpStorageEligible(state)
        }
    }

    /// A plan that cannot speculate or runs at depth zero
    /// (`planRunsAsOrdinaryDecode`), whose history-owning rows are all plain
    /// decode rows, needs no MTP step: `executeMixed` captures their hidden
    /// and the step may anchor a chain. Prompt rows keep the MTP prefill path
    /// so persistent history starts at prompt position 0.
    private func mtpPlanFeedsHistoryFromOrdinaryDecode(_ plan: CBv2StepPlan) -> Bool {
        guard mtpFeedsHistoryFromOrdinaryDecode, let mtp,
            !mtp.planCanSpeculate || mtp.planRunsAsOrdinaryDecode
        else {
            return false
        }
        return plan.assignments.allSatisfy { assignment in
            guard let rec = scheduler.record(for: assignment.id) else { return true }
            guard mtpPlanHistoryEligible(rec) else {
                return !mtpRecordsPromptHistory(
                    rec, range: Self.mtpPlannedRange(rec, assignment))
            }
            guard let state = kvStates[assignment.id] else { return false }
            return !Self.mtpStorageEligible(state)
                || (assignment.numTokens == 1 && rec.generatedTokenCount > 0
                    && rec.numComputedTokens == rec.tokens.count)
        }
    }

    /// The token range a plan assigned (the scheduler already advanced it).
    private static func mtpPlannedRange(
        _ rec: CBv2ScheduledRequest, _ assignment: (id: CBv2RequestID, numTokens: Int)
    ) -> Range<Int> {
        rec.numComputedTokens - assignment.numTokens ..< rec.numComputedTokens
    }

    /// A request that cannot speculate still records the assistant's prompt
    /// history over `range` when that prompt can leave a prefix checkpoint.
    /// The history is a function of the prompt alone, and a checkpoint
    /// without it could not be restored by a request that speculates. Only a
    /// first-pass text prompt of a drafter that opted in
    /// (`checkpointsNonSpeculatingRows`); such a row never drafts or stores a
    /// carry, and `beginMTPPlan` releases its state once it is decode-ready.
    func mtpRecordsPromptHistory(_ rec: CBv2ScheduledRequest, range: Range<Int>) -> Bool {
        guard let mtp, mtp.tracksPersistentHistory,
            hybridPrefixCache != nil || completeCheckpointCapture?.codec.assistant != nil,
            (mtp.drafter as? any CBv2MTPPrefixCheckpointDrafter)?.checkpointsNonSpeculatingRows
                == true,
            rec.request.allowsSharedPrefixCache, !rec.request.hasOutOfBandCheckpointInput,
            rec.preemptionCount == 0
        else { return false }
        // The final prompt token alone is a decode row whose state is released.
        let promptCount = rec.request.promptTokens.count
        return range.upperBound < promptCount
            || (range.upperBound == promptCount && range.count > 1)
    }
}
