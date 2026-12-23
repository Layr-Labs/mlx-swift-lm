// Copyright © 2026 Eigen Labs.
//
// The last two pieces of one prompt in one step. The prompt keeps its grid: the
// model runs both pieces with the launches each has alone, one after the other
// in every layer, and may share work whose result does not depend on the rows
// beside it (`CBv2PromptPiecesForwardable`). The state between the pieces exists
// as in two steps, so its prefix checkpoint does too. A model says whether that
// also covers prompts with images and prompts read beside answers
// (`CBv2PromptPiecesReach`).

import Foundation
import MLX

package enum CBv2PromptPieces {
    /// The only grid the models' load checks cover.
    package static let gridTokens = 2_048
    /// Shorter last pieces run in their own step: below 128 tokens the experts
    /// take other kernels alone than they would beside a whole piece.
    package static let minimumLastTokens = 128
}

/// Which prompts, beyond a lone text request's, a model reads two pieces of in
/// one step.
public struct CBv2PromptPiecesReach: Sendable, Equatable {
    /// Requests with causal image spans.
    public var images: Bool
    /// The longest last piece read together while other requests write; 0 only
    /// joins the pieces of a request that has the engine to itself. The step
    /// they share grows by that piece.
    public var lastTokensBesideWriters: Int

    public init(images: Bool = false, lastTokensBesideWriters: Int = 0) {
        self.images = images
        self.lastTokensBesideWriters = lastTokensBesideWriters
    }
}

/// One piece of a prompt with images, as its own step would hand it over.
public struct CBv2PromptPiece {
    public let tokens: MLXArray
    /// The token embeddings with the piece's image rows in place; nil where the
    /// piece holds no image rows.
    public let embeddings: MLXArray?
    public let positionIds: MLXArray?
    /// The scope the piece's own forward would run under
    /// (`CBv2Qwen4PositionTextScope`).
    public let textPositions: CBv2Qwen4PositionTextScope.Classification?

    public init(
        tokens: MLXArray, embeddings: MLXArray? = nil, positionIds: MLXArray? = nil,
        textPositions: CBv2Qwen4PositionTextScope.Classification? = nil
    ) {
        self.tokens = tokens
        self.embeddings = embeddings
        self.positionIds = positionIds
        self.textPositions = textPositions
    }
}

public struct CBv2PromptPiecesOutput {
    /// Those of the second piece, as `cbv2ForwardWithHiddenForPrefill` returns them.
    public let logits: MLXArray
    public let firstHidden: MLXArray
    public let lastHidden: MLXArray
    /// Qwen4 index blocks pooled when the first piece ended (none after a dense
    /// piece); the second pools more.
    public let firstPooledIndexBlocks: Int

    public init(
        logits: MLXArray, firstHidden: MLXArray, lastHidden: MLXArray, firstPooledIndexBlocks: Int
    ) {
        self.logits = logits
        self.firstHidden = firstHidden
        self.lastHidden = lastHidden
        self.firstPooledIndexBlocks = firstPooledIndexBlocks
    }
}

/// A recurrent MTP target that can read two neighbouring prompt pieces of one
/// request in one forward, with the bits of two forwards.
public protocol CBv2PromptPiecesForwardable {
    /// Set by the model's load check; false keeps one piece a step.
    var cbv2ReadsPromptPiecesTogether: Bool { get }
    /// `cbv2ForwardWithHiddenForPrefill` for `first` and then `second`.
    /// `leading` carries the recurrent state through `first`, `recurrentState`
    /// from there through `second`.
    func cbv2ForwardPromptPieces(
        _ first: MLXArray, _ second: MLXArray, caches: [KVCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> CBv2PromptPiecesOutput

    var cbv2PromptPiecesReach: CBv2PromptPiecesReach { get }
    /// `cbv2RecurrentPrefill` for `first` and then `second`: the second one's
    /// output, and the first's `firstPooledIndexBlocks`. Only called where
    /// `cbv2PromptPiecesReach.images` is set.
    func cbv2PrefillPromptPieces(
        _ first: CBv2PromptPiece, _ second: CBv2PromptPiece, caches: [KVCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> (output: MLXArray, firstPooledIndexBlocks: Int)
}

/// The engine-facing side of `CBv2PromptPiecesForwardable`.
protocol CBv2PromptPiecesSteppableModel: CBv2RecurrentMTPSteppableModel {
    var readsPromptPiecesTogether: Bool { get }
    func forwardPromptPieces(
        first: MLXArray, second: MLXArray, caches: [CBv2AttendingLayerCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> CBv2PromptPiecesOutput
    var promptPiecesReach: CBv2PromptPiecesReach { get }
    func prefillPromptPieces(
        first: CBv2PromptPiece, second: CBv2PromptPiece, caches: [CBv2AttendingLayerCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> (output: MLXArray, firstPooledIndexBlocks: Int)
}

/// The request's state between the two pieces, for the prefix checkpoint that
/// the first piece alone would have left.
struct CBv2PromptPieceBoundary {
    let position: Int
    let layers: [Int: CBv2RecurrentLayerState]
    let pooledIndexBlocks: Int
    var assistant: (any CBv2MTPPrefixCheckpoint)?
}

extension CBv2InFlightStep {
    /// The computed ranges as prefix checkpoints see them: a step that read two
    /// prompt pieces has a range for each, the first with the state at its end.
    var checkpointRanges: [(CBv2RequestID, Range<Int>, CBv2PromptPieceBoundary?)] {
        var ranges: [(CBv2RequestID, Range<Int>, CBv2PromptPieceBoundary?)] = []
        for (id, range) in computedRanges {
            guard let boundary = promptPieceBoundaries[id] else {
                ranges.append((id, range, nil))
                continue
            }
            ranges.append((id, range.lowerBound ..< boundary.position, boundary))
            ranges.append((id, boundary.position ..< range.upperBound, nil))
        }
        return ranges
    }
}

extension SchedulerV2 {
    /// Adds the last piece of the prompt to a plan whose only prompt work is the
    /// whole grid piece before it, when no other prompt is in the engine: for a
    /// text request that is alone, and as far as `reach` goes for one with
    /// images or beside requests that write. Nothing changes where a piece would
    /// be cut, wait or run differently in its own step, or where its memory
    /// cannot be reserved now.
    func joinLastPromptPiece(_ plan: inout CBv2StepPlan, reach: CBv2PromptPiecesReach = .init()) {
        guard disarmsSoloStripe, prefillChunkAlignment == nil,
            let grid = fixedPrefillChunkGrid, grid == CBv2PromptPieces.gridTokens,
            config.canonicalPrefillGridTokens == nil, !layerSlicedPrefillEnabled,
            layerSlicedPrefillPending.isEmpty, waiting.isEmpty, plan.preemptions.isEmpty,
            plan.promptFinishUndo.isEmpty, plan.demandedShortCheckpointRows.isEmpty,
            let index = loneAssignment(plan) ?? promptBesideWriters(plan, reach: reach),
            let row = running.first(where: { $0.id == plan.assignments[index].id }),
            plan.assignments[index].numTokens == grid, row.numComputedTokens.isMultiple(of: grid),
            row.prefillSlice == nil, row.multimodalBlocks.isEmpty, !row.requiresWholePrefill,
            row.request.multimodal == nil
                ? row.request.positionState == nil : reach.images,
            row.preemptionCount == 0, row.generatedTokenCount == 0, row.pendingSamples == 0,
            !row.isPaused, !row.cancelRequested
        else { return }
        let start = row.numComputedTokens
        let count = row.remainingTokens
        guard (CBv2PromptPieces.minimumLastTokens ... grid).contains(count),
            running.count == 1
                || (count <= reach.lastTokensBesideWriters
                    && plan.assignments.reduce(count, { $0 + $1.numTokens })
                        <= config.maxBatchedTokensPerStep),
            row.prefixReusePlan.map({
                $0.recurrentChunkSize == nil
                    && $0.clampedChunk(start: start, proposed: count) == count
            }) ?? true,
            config.demandedLatestCheckpointCut(
                promptTokens: row.request.promptTokens.count,
                hintTokens: row.request.prefixCheckpointTargetTokens,
                computedTokens: start, proposed: count,
                requestAllowsCheckpoint: row.canScheduleDemandedShortCheckpoint) == nil
        else { return }
        let tokens = row.capacityTokensForChunk(start: start, count: count)
        let bytes = row.prefixReusePlan?.capacityBytesForChunk(start: start, count: count) ?? 0
        if let capacity, tokens > 0 || bytes > 0 {
            do {
                try capacity.reserve(id: row.id, additionalTokens: tokens, additionalBytes: bytes)
            } catch { return }
        }
        row.numComputedTokens += count
        plan.assignments[index].numTokens += count
        plan.firstPromptPieceTokens = grid
        // The writers' turns before the next prompt, as after the last piece's
        // own step.
        if running.count > 1 {
            decodeOnlyStepsOwed = holdStepsOwed(
                after: plan.assignments, writers: plan.assignments.count - 1)
        }
    }

    private func loneAssignment(_ plan: CBv2StepPlan) -> Int? {
        running.count == 1 && plan.assignments.count == 1 ? 0 : nil
    }

    /// The one assignment that reads a prompt, where every other request in the
    /// engine has read its own and the plan only follows the plain step rules.
    private func promptBesideWriters(_ plan: CBv2StepPlan, reach: CBv2PromptPiecesReach) -> Int? {
        guard reach.lastTokensBesideWriters > 0, running.count > 1, mixedPrefillLayers == 0,
            config.schedulerPolicy == .current, config.fairShareDecodePolicy == nil,
            config.prefillDecodeBudget == nil, mixedStepPrefillTokenCap == nil
        else { return nil }
        var prompt: Int?
        for row in running {
            let index = plan.assignments.firstIndex { $0.id == row.id }
            let start = row.numComputedTokens - (index.map { plan.assignments[$0].numTokens } ?? 0)
            if start >= row.request.promptTokens.count { continue }
            guard prompt == nil, let index else { return nil }
            prompt = index
        }
        return prompt
    }
}
