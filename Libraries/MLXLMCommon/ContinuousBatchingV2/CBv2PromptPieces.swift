// Copyright © 2026 Eigen Labs.
//
// The last two pieces of a lone request's prompt in one step. The prompt keeps
// its grid: the model runs both pieces with the launches each has alone, one
// after the other in every layer, and may share work whose result does not
// depend on the rows beside it (`CBv2PromptPiecesForwardable`). The state
// between the pieces exists as in two steps, so its prefix checkpoint does too.

import Foundation
import MLX

package enum CBv2PromptPieces {
    /// The only grid the models' load checks cover.
    package static let gridTokens = 2_048
    /// Shorter last pieces run in their own step: below 128 tokens the experts
    /// take other kernels alone than they would beside a whole piece.
    package static let minimumLastTokens = 128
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
}

/// The engine-facing side of `CBv2PromptPiecesForwardable`.
protocol CBv2PromptPiecesSteppableModel: CBv2RecurrentMTPSteppableModel {
    var readsPromptPiecesTogether: Bool { get }
    func forwardPromptPieces(
        first: MLXArray, second: MLXArray, caches: [CBv2AttendingLayerCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> CBv2PromptPiecesOutput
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
    /// Adds the last piece of the prompt to a plan whose only work is the whole
    /// grid piece before it, when no other request is in the engine. Nothing
    /// changes where a piece would be cut, wait or run differently in its own
    /// step, or where its memory cannot be reserved now.
    func joinLastPromptPiece(_ plan: inout CBv2StepPlan) {
        guard disarmsSoloStripe, prefillChunkAlignment == nil,
            let grid = fixedPrefillChunkGrid, grid == CBv2PromptPieces.gridTokens,
            config.canonicalPrefillGridTokens == nil, !layerSlicedPrefillEnabled,
            layerSlicedPrefillPending.isEmpty, waiting.isEmpty, running.count == 1,
            plan.assignments.count == 1, plan.preemptions.isEmpty,
            plan.promptFinishUndo.isEmpty, plan.demandedShortCheckpointRows.isEmpty,
            let row = running.first, plan.assignments[0].id == row.id,
            plan.assignments[0].numTokens == grid, row.numComputedTokens.isMultiple(of: grid),
            row.prefillSlice == nil, row.request.multimodal == nil, row.multimodalBlocks.isEmpty,
            row.request.positionState == nil, !row.requiresWholePrefill,
            row.preemptionCount == 0, row.generatedTokenCount == 0, row.pendingSamples == 0,
            !row.isPaused, !row.cancelRequested
        else { return }
        let start = row.numComputedTokens
        let count = row.remainingTokens
        guard (CBv2PromptPieces.minimumLastTokens ... grid).contains(count),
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
        plan.assignments[0].numTokens += count
        plan.firstPromptPieceTokens = grid
    }
}
