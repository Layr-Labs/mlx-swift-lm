import Foundation

extension EngineLoopV2 {
    func beginEngineProfileObservation() throws -> CBv2EngineProfileReceipt {
        try onEngineQueueSync {
            guard let engineProfiler else { throw CBv2EngineProfileError.profilerDisabled }
            guard !scheduler.hasWork, inFlight == nil, buildingForwardShapes == nil else {
                throw CBv2EngineProfileError.engineBusy
            }
            guard engineProfiler.beginScope() else { throw CBv2EngineProfileError.scopeExhausted }
            return makeEngineProfileReceipt()
        }
    }

    func engineProfileSnapshot() -> CBv2EngineProfileReceipt {
        onEngineQueueSync { makeEngineProfileReceipt() }
    }

    @inline(__always)
    func noteProfilePlan(_ plan: CBv2StepPlan) {
        guard let engineProfiler else { return }
        guard !plan.assignments.isEmpty else {
            engineProfiler.increment(.planEmpty)
            return
        }
        var tokens: UInt64 = 0
        for assignment in plan.assignments {
            tokens = CBv2EngineProfiler.saturatingAdd(
                tokens, UInt64(clamping: assignment.numTokens))
        }
        engineProfiler.recordPlan(rows: plan.assignments.count, tokens: Int(clamping: tokens))
    }

    private func makeEngineProfileReceipt() -> CBv2EngineProfileReceipt {
        guard let engineProfiler else { return .disabled }
        let packed = packedPrefillActivity()
        let mtpCounters = mtp.map { driver -> CBv2EngineProfileMTPCounters in
            let metrics = driver.metricsSnapshot()
            return CBv2EngineProfileMTPCounters(
                active: metrics.active,
                rounds: UInt64(clamping: metrics.rounds),
                seedSteps: UInt64(clamping: metrics.seedSteps),
                draftedTokens: UInt64(clamping: metrics.draftedTokens),
                acceptedTokens: UInt64(clamping: metrics.acceptedTokens),
                emittedTokens: UInt64(clamping: metrics.emittedTokens),
                earlyDraftSubmissions: UInt64(clamping: metrics.earlyDraftSubmissions),
                batchedDraftSteps: UInt64(clamping: metrics.batchedDraftSteps),
                prefoldWindows: UInt64(clamping: metrics.prefoldWindows),
                rectangularVerificationRounds: UInt64(
                    clamping: metrics.rectangularVerificationRounds),
                serialVerificationRounds: UInt64(clamping: metrics.serialVerificationRounds))
        }
        let counters = CBv2EngineProfileCounters(
            plannedRows: engineProfiler.plannedRows,
            plannedTokens: engineProfiler.plannedTokens,
            stepsExecuted: UInt64(clamping: stepCount),
            chainedSteps: UInt64(clamping: chainedStepCount),
            preemptions: UInt64(clamping: preemptionCount),
            stepWallNanosTotal: stepWallNanosTotal,
            decodeRowsTotal: decodeRowsTotal,
            layerSubmissionScopeSteps: UInt64(clamping: layerSubmissionScopeSteps),
            layerSubmissionPromptStepsKept: UInt64(clamping: layerSubmissionPromptStepsKept),
            certifiedTokenSteps: UInt64(clamping: certifiedTokenSteps),
            certifiedTokenRows: UInt64(clamping: certifiedTokenRows),
            offsetChainEvalSteps: UInt64(clamping: offsetChainEvalSteps))
        return engineProfiler.snapshot(
            complete: !scheduler.hasWork && inFlight == nil,
            counters: counters,
            mtp: mtpCounters,
            packedPrefill: CBv2EngineProfilePackedPrefillCounters(
                supported: packed.isSupported,
                groupsExecuted: UInt64(clamping: packed.groupsExecuted),
                rowsExecuted: UInt64(clamping: packed.rowsExecuted)))
    }
}
