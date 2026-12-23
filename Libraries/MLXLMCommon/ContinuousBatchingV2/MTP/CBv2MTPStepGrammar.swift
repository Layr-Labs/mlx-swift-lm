// Copyright © 2026 Eigen Labs.

import MLX

/// A drafter whose target draws constrained rows inside the verify step.
///
/// The mask of a verified position behind a draft depends on that draft, which
/// is still on the GPU when the step is built. It is finished long before the
/// mask is needed, though: the drafts come first in the step and the draw comes
/// last. So the round submits the target's layers, reads the drafts while they
/// run, builds every position's mask along them (`previewNextState`) and puts
/// the masked draw into the same step, with the functions that draw a free
/// span's positions. The window's target tokens are then the constrained draws
/// themselves, at any temperature: the next drafts can be folded in behind them
/// and no position is sampled in a launch of its own at finalize.
public protocol CBv2MTPStepGrammarSource: CBv2MTPRequestStatefulDrafter {
    /// False samples constrained rows at finalize.
    var masksGrammarInStep: Bool { get }
}

/// A step sampler that masks a whole verify window from the drafts in it.
protocol CBv2StepGrammarSampler: CBv2BatchedConstrainedMTPSampler {
    /// `CBv2TokenConstraintSampler.maskWindow` over `rows`.
    func maskVerifyWindow(
        _ logits: MLXArray, rows: [CBv2SamplerRow], spans: Set<CBv2RequestID>, drafts: [[Int]]
    ) -> (logits: MLXArray, failures: [CBv2RequestID: [String?]])?
}

extension CBv2DefaultSampler: CBv2StepGrammarSampler {}

extension EngineLoopV2 {
    /// Whether this round's constrained rows outside a free span may be drawn
    /// under masks built from the round's own drafts.
    func mtpMasksGrammarInStep(_ rows: [CBv2MTPRowWork], driver mtp: CBv2MTPRoundDriver) -> Bool {
        guard let source = mtp.drafter as? any CBv2MTPStepGrammarSource,
            mtp.stepGrammarForTesting ?? source.masksGrammarInStep,
            grammarMTPEnabled, nativeShutdownState == nil, logitDiagnostic == nil,
            sampler is any CBv2StepGrammarSampler, mtp.config.acceptance == .exact
        else { return false }
        let eligible = rows.allSatisfy { row in
            let request = row.rec.request
            guard let constraint = request.tokenConstraint, mtpFreeSpan(row.rec) == nil else {
                return true
            }
            return constraint.allowsSpeculativeGrammarPreview && request.reasoningBudget == nil
                && request.sampling.topLogprobs == 0 && request.sampling.logitBias.isEmpty
                && !CBv2MTPVerifyPenalties.appliesAny(request.sampling)
        }
        // Each round records how its rows were drawn, so any round may differ
        // from the one before; the draws are the same either way.
        if eligible, config.stepMasksMakeWay,
            CBv2PromptRoom.shared.hasRequests(besides: ObjectIdentifier(self))
        {
            CBv2WayCounts.took(.stepMasksAside, rows.count)
            return false
        }
        return eligible
    }

    /// Submits the target's layers (`layers`), then masks their window from
    /// the drafts in `columns`, which the caller has submitted before them.
    func mtpMaskStepGrammar(
        _ logits: MLXArray, layers: [MLXArray], columns: [MLXArray], rows: [CBv2MTPRowWork]
    ) throws -> (logits: MLXArray, failures: [CBv2RequestID: [String?]])? {
        guard let sampler = sampler as? any CBv2StepGrammarSampler else { return nil }
        try withError { fault in
            asyncEval(layers)
            try fault.check()
        }
        let host = columns.dropFirst().map { $0.asArray(Int32.self) }
        return CBv2StepProfiler.time("v2.mtp.grammar.step_masks") {
            sampler.maskVerifyWindow(
                logits, rows: rows.map { Self.samplerRow($0.rec) },
                spans: Set(rows.filter { mtpFreeSpan($0.rec) != nil }.map(\.rec.id)),
                drafts: rows.indices.map { row in host.map { Int($0[row]) } })
        }
    }
}
