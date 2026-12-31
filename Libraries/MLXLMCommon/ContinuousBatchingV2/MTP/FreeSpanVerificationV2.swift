// Copyright © 2026 Eigen Labs.

import MLX

/// Built-in samplers keep the same committed grammar state for ordinary and MTP steps.
protocol CBv2FreeSpanSampler: CBv2StepSampler {
    func confirmedConstraintState(for id: CBv2RequestID, outputTokenCount: Int) -> Int?
    func maskFreeSpanVerification(_ logits: MLXArray, requestIDs: [CBv2RequestID]) -> MLXArray
}

struct CBv2MTPFreeSpan {
    let constraint: any CBv2FreeSpanTokenConstraint
    let state: Int

    func continues(with token: Int) -> Bool {
        constraint.isFreeSpanContinuation(state: state, tokenID: token)
    }

    /// How many of `depth` drafts this step may accept, with `remainingTokens`
    /// output tokens left at its first position. The step draws every position
    /// under the first one's mask, so a draft counts only while the position
    /// after it still has that mask. Where the budget changes the mask (a
    /// thought that must end), the next step draws under the new one, and the
    /// output is that of one token per step at any draft depth.
    func acceptableDrafts(_ depth: Int, remainingTokens: Int) -> Int {
        guard CBv2MTPConfig.envFreeSpanBudget, depth > 0,
            let key = constraint.maskCacheKey(state: state, remainingTokens: remainingTokens)
        else { return depth }
        let changed = (1 ... depth).first {
            constraint.maskCacheKey(state: state, remainingTokens: remainingTokens - $0) != key
        }
        return changed.map { $0 - 1 } ?? depth
    }
}

extension EngineLoopV2 {
    func mtpSpanConstraint(_ rec: CBv2ScheduledRequest) -> (any CBv2FreeSpanTokenConstraint)? {
        guard mtp?.config.freeSpanSpeculation == true, nativeShutdownState == nil,
            sampler is any CBv2FreeSpanSampler
        else { return nil }
        return rec.request.tokenConstraint as? any CBv2FreeSpanTokenConstraint
    }

    func mtpFreeSpan(_ rec: CBv2ScheduledRequest) -> CBv2MTPFreeSpan? {
        guard let constraint = mtpSpanConstraint(rec),
            let spanSampler = sampler as? any CBv2FreeSpanSampler
        else { return nil }
        // Before the first ordinary sample, only seed planning reads the initial state.
        let state =
            rec.generatedTokenCount == 0
            ? constraint.initialState
            : spanSampler.confirmedConstraintState(
                for: rec.id, outputTokenCount: rec.generatedTokenCount)
        guard let state, constraint.isFreeSpan(state: state) else { return nil }
        return CBv2MTPFreeSpan(constraint: constraint, state: state)
    }
}
