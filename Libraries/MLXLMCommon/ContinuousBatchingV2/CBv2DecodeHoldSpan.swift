// Copyright © 2026 Eigen Labs.
//
// How much of a prompt is read between two decode-only holds
// (`CBv2SchedulerConfig.decodeHoldSpanTokens`). Which step decodes alone
// changes; where a prompt is cut does not.

extension SchedulerV2 {
    /// The decode-only steps a plan with this prompt work owes `writers` decode
    /// rows before the next prompt chunk.
    func holdStepsOwed(
        after assignments: [(id: CBv2RequestID, numTokens: Int)], writers: Int
    ) -> Int {
        guard !layerSlicedPrefillEnabled, !promptChunksStayInsideHoldSpan(assignments)
        else { return 0 }
        let steps = max(0, config.decodeStepsBetweenPrefillChunks)
        guard let cap = config.multiDecodeHoldCap, writers >= 2 else { return steps }
        return min(steps, cap)
    }

    /// Whether every prompt chunk in `assignments` stops inside a span, short
    /// of its end and of the prompt's, so that the plan owes no decode-only
    /// step. It goes by each prompt's own position: other prompts never use up
    /// its span, and a rolled-back plan leaves nothing to restore.
    func promptChunksStayInsideHoldSpan(
        _ assignments: [(id: CBv2RequestID, numTokens: Int)]
    ) -> Bool {
        guard let span = config.decodeHoldSpanTokens, span > 0 else { return false }
        return assignments.allSatisfy { assignment in
            guard assignment.numTokens > 0, let row = record(for: assignment.id) else {
                return true
            }
            let start = row.numComputedTokens - assignment.numTokens
            // A decode row had one token left.
            guard row.effectiveTokenCount - start > 1 else { return true }
            return row.remainingTokens > 0 && start / span == row.numComputedTokens / span
        }
    }
}
