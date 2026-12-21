// EngineLoopV2+MTPMeasurement.swift
//
// Host-only depth-controller cost attribution.

extension EngineLoopV2 {

    /// Mixed prefill work is excluded from the controller's cost curve so it
    /// learns only comparable decode-shaped steps.
    /// Measurements carry the plan's FINAL decision (`planDecision`), not the
    /// controller's raw choice: the automatic rectangular cap and the
    /// tail/token-budget clamps can lower the executed depth, and
    /// `recordFinalizedStep` commits a sample only when the finalized depth
    /// matches the decision it was measured against. Carrying the uncapped
    /// decision silently discarded every capped round's cost sample.
    func mtpMeasurement(for plan: CBv2StepPlan) -> CBv2MTPStepMeasurement? {
        guard let mtp, mtp.controllerMeasurementEligible,
            mtp.planDecision.decodeRowBucket > 0
        else { return nil }
        let pureDecode = plan.assignments.allSatisfy { assignment in
            guard let rec = scheduler.record(for: assignment.id) else { return false }
            let before = rec.numComputedTokens - assignment.numTokens
            let finalTokenIsImageSpan =
                multimodalByID[assignment.id]?.containsSpan(at: rec.tokens.count - 1) ?? false
            return !finalTokenIsImageSpan && rec.effectiveTokenCount - before == 1
        }
        return CBv2MTPStepMeasurement(
            decision: mtp.planDecision,
            actualDepth: 0,
            costEligible: pureDecode && pendingPrefillSlices.isEmpty,
            chained: false,
            seedOnly: false,
            workloadGeneration: mtp.workloadGeneration,
            plannedVerifyWidth: mtp.verifyWidthPlannerEnabled
                ? plan.assignments.reduce(0) { $0 + $1.numTokens } : 0)
    }

    func attachMTPMeasurement(
        _ measurement: CBv2MTPStepMeasurement?, to step: CBv2InFlightStep?,
        chained: Bool
    ) {
        guard let measurement, let step else { return }
        let actualDepth = step.mtpRound?.verify?.k ?? 0
        let seedOnly = step.mtpRound != nil && step.mtpRound?.verify == nil
        let mixedCarryRounds = config.mtpMixedCarryRounds ?? CBv2MTPMixedCarryRounds.envEnabled
        let costEligible = CBv2MTPMixedCarryRounds.costEligible(
            parentEligible: measurement.costEligible,
            enabled: mixedCarryRounds,
            hasVerify: step.mtpRound?.verify != nil,
            hasSeedRows: step.mtpRound?.seedRows.isEmpty == false)
        // Under executed-depth recording, a round narrowed by the width gate
        // is measured at the depth it verified, so the controller samples that
        // depth's cost instead of discarding the round.
        let decision =
            mtp?.decisionRecordingExecutedDepth(
                planned: measurement.decision, actualDepth: actualDepth, seedOnly: seedOnly)
            ?? measurement.decision
        let attached = CBv2MTPStepMeasurement(
            decision: decision,
            actualDepth: actualDepth,
            costEligible: costEligible,
            chained: chained,
            seedOnly: seedOnly,
            workloadGeneration: measurement.workloadGeneration,
            plannedVerifyWidth: measurement.plannedVerifyWidth)
        step.mtpMeasurement = attached.excludingAssistantPrefill(
            step.mtpRound?.verify?.includesAssistantPrefill ?? false)
    }
}
