import Cmlx
import MLX
import MLXLMCommon

extension Qwen4ExpInlineMTPAssistant: CBv2CheckpointHostHistoryRestoring {
    package func restoreHostHistory(
        _ prefix: ArraySlice<Int>, requestState: any CBv2MTPRequestState
    ) {
        guard checkpointPolicy.restoreHostHistory else { return }
        observeCommittedHostTokens(prefix, startingAt: 0, requestState: requestState)
    }
}

/// A prefill checkpoint preserves the exact pre-mixer HC residual history.
/// It is not Qwen3.5's normalized hidden state, and never contains speculative
/// head KV. Fresh mutable QSA head caches are created for each restore.
extension Qwen4ExpInlineMTPAssistant: CBv2MTPPrefixCheckpointCoding {
    private final class PrefixCheckpoint: CBv2MTPPrefixCheckpoint {
        let owner: ObjectIdentifier
        let targetInputCount: Int
        let hidden: MLXArray
        let tokens: MLXArray
        let frontier: MLXArray

        init(owner: ObjectIdentifier, count: Int, arrays: [MLXArray]) {
            self.owner = owner
            targetInputCount = count
            hidden = arrays[0]
            tokens = arrays[1]
            frontier = arrays[2]
        }

        var evaluationTargets: [MLXArray] { [hidden, tokens, frontier] }
        var materializedBytes: Int {
            evaluationTargets.reduce(0) { total, array in
                let (next, overflow) = total.addingReportingOverflow(array.nbytes)
                return overflow ? Int.max : next
            }
        }
    }

    /// Maximum trusted backlog pairs stored in a prefix checkpoint (0 = whole
    /// history). The v1 codec always needs the full shifted history.
    var prefixCheckpointTailLimit: Int { checkpointPolicy.tailCodec ? primeTokenLimit : 0 }

    func prefixCheckpointTailCount(targetInputCount count: Int) -> Int {
        let available = count - 1
        guard available > 0 else { return 0 }
        return prefixCheckpointTailLimit > 0 ? min(available, prefixCheckpointTailLimit) : available
    }

    var legacyV1PrefixCheckpointCodecID: String {
        "qwen4-hc-residual-history-v1:\(prefixCheckpointGeometry.verification)"
    }

    public var prefixCheckpointCodecID: String {
        guard checkpointPolicy.tailCodec else { return legacyV1PrefixCheckpointCodecID }
        let tail = prefixCheckpointTailLimit > 0 ? "\(prefixCheckpointTailLimit)" : "all"
        return "qwen4-hc-residual-tail-v2:\(prefixCheckpointGeometry.verification):\(tail)"
    }

    public func prefixCheckpointTensorDescriptors(targetInputCount count: Int)
        -> [CBv2CheckpointTensorDescriptor]?
    {
        let tailCount = prefixCheckpointTailCount(targetInputCount: count)
        guard tailCount > 0 else { return nil }
        return checkpointTensorDescriptors(targetInputCount: count, pairCount: tailCount)
    }

    func v1PrefixCheckpointTensorDescriptors(targetInputCount count: Int)
        -> [CBv2CheckpointTensorDescriptor]?
    {
        checkpointTensorDescriptors(targetInputCount: count, pairCount: count - 1)
    }

    private func checkpointTensorDescriptors(targetInputCount count: Int, pairCount: Int)
        -> [CBv2CheckpointTensorDescriptor]?
    {
        let geometry = prefixCheckpointGeometry
        guard count > 1, count <= geometry.maximumLength, pairCount > 0, pairCount < count,
            geometry.width > 0,
            let dtype = CBv2CheckpointDType(geometry.dtype),
            [.float16, .bfloat16, .float32].contains(dtype)
        else { return nil }
        return try? [
            .init(role: .assistantHidden, shape: [1, pairCount, geometry.width], dtype: dtype),
            .init(role: .assistantTokens, shape: [1, pairCount], dtype: .int32),
            .init(role: .assistantFrontier, shape: [1, 1, geometry.width], dtype: dtype),
        ]
    }

    public func capturePrefixCheckpoint(
        requestState: any CBv2MTPRequestState, targetInputCount count: Int
    ) -> (any CBv2MTPPrefixCheckpoint)? {
        guard let state = requestState as? RequestState,
            state.owner == ObjectIdentifier(self), !state.isReleased,
            !state.roundInFlight, state.cacheOffset == 0,
            count > 1, state.committedInputCount == count - 1,
            !state.backlogHidden.isEmpty,
            state.backlogHidden.count == state.backlogTokens.count,
            let frontier = state.targetHiddenFrontier,
            let descriptors = prefixCheckpointTensorDescriptors(targetInputCount: count)
        else { return nil }
        if !checkpointPolicy.tailCodec {
            let arrays = [
                concatenated(state.backlogHidden, axis: 1),
                concatenated(state.backlogTokens, axis: 1), frontier,
            ]
            guard matches(arrays, descriptors: descriptors) else { return nil }
            return PrefixCheckpoint(
                owner: ObjectIdentifier(self), count: count,
                arrays: arrays.map { MLX.where(MLXArray(true), $0, $0) })
        }
        let tailCount = prefixCheckpointTailCount(targetInputCount: count)
        let backlogCount = state.backlogInputCount
        guard tailCount > 0, backlogCount >= tailCount else { return nil }
        let drop = backlogCount - tailCount
        let suffix =
            drop > 0
            ? Self.trustedSuffix(
                hidden: state.backlogHidden, tokens: state.backlogTokens, dropping: drop)
            : (hidden: state.backlogHidden, tokens: state.backlogTokens)
        guard !suffix.hidden.isEmpty, suffix.hidden.count == suffix.tokens.count else { return nil }
        // Byte-preserving compaction only, charged by complete-checkpoint
        // capture before this call. Never normalize or cast restored history.
        // Skip the redundant copy when `concatenated` already produced a fresh
        // contiguous buffer; detach single-fragment views and the 1-row
        // frontier so checkpoints never pin a larger prefill chunk buffer.
        let hidden = Self.compactFragments(suffix.hidden)
        let tokens = Self.compactFragments(suffix.tokens)
        let detachedFrontier = MLX.where(MLXArray(true), frontier, frontier)
        let arrays = [hidden, tokens, detachedFrontier]
        guard matches(arrays, descriptors: descriptors) else { return nil }
        return PrefixCheckpoint(owner: ObjectIdentifier(self), count: count, arrays: arrays)
    }

    private static func compactFragments(_ fragments: [MLXArray]) -> MLXArray {
        if fragments.count > 1 {
            return concatenated(fragments, axis: 1)
        }
        let only = fragments[0]
        return MLX.where(MLXArray(true), only, only)
    }

    public func restorePrefixCheckpoint(_ checkpoint: any CBv2MTPPrefixCheckpoint)
        -> (any CBv2MTPRequestState)?
    {
        guard let checkpoint = checkpoint as? PrefixCheckpoint,
            checkpoint.owner == ObjectIdentifier(self),
            let state = makeRequestState() as? RequestState
        else { return nil }
        let tailCount = checkpoint.tokens.dim(1)
        let expectedCommitted = checkpoint.targetInputCount - 1
        guard tailCount > 0, tailCount <= expectedCommitted else { return nil }
        // This checkpoint has no assistant KV yet. Use the same initial-head
        // policy as an uncached prompt; retain the trusted tail bytes for
        // discard/retry and codec validation. Older pairs past the bounded
        // tail advance `logicalInputBase` so `committedInputCount` stays exact.
        state.coldPromptReplayEligible = skipUnprimedRestoredReplay
        state.logicalInputBase = expectedCommitted - tailCount
        state.backlogHidden = [checkpoint.hidden]
        state.backlogTokens = [checkpoint.tokens]
        state.targetHiddenFrontier = checkpoint.frontier
        return state
    }

    public func encodePrefixCheckpoint(_ checkpoint: any CBv2MTPPrefixCheckpoint) -> [MLXArray]? {
        guard let checkpoint = checkpoint as? PrefixCheckpoint,
            checkpoint.owner == ObjectIdentifier(self)
        else { return nil }
        return checkpoint.evaluationTargets
    }

    public func decodePrefixCheckpoint(tensors: [MLXArray], prefixTokens: [Int])
        -> (any CBv2MTPPrefixCheckpoint)?
    {
        let count = prefixTokens.count
        guard let descriptors = prefixCheckpointTensorDescriptors(targetInputCount: count),
            prefixTokens.allSatisfy({ $0 >= 0 && $0 < prefixCheckpointGeometry.vocabulary })
        else { return nil }
        let tailCount = prefixCheckpointTailCount(targetInputCount: count)
        if matches(tensors, descriptors: descriptors),
            tokensMatch(tensors[1], expectedTokens: prefixTokens.suffix(tailCount))
        {
            // Artifact, numerical profile, template and tenant identities are
            // checked by the enclosing authenticated complete-checkpoint import.
            return PrefixCheckpoint(owner: ObjectIdentifier(self), count: count, arrays: tensors)
        }
        // Backward-compatible restore for v1 full-history checkpoints: validate
        // all `count - 1` evaluated tokens, then retain only the newest
        // `tailCount` pairs so bounded v2 assistants never pin full v1 history.
        if prefixCheckpointTailLimit > 0, count - 1 > tailCount,
            let v1Descriptors = v1PrefixCheckpointTensorDescriptors(targetInputCount: count),
            matches(tensors, descriptors: v1Descriptors),
            tokensMatch(tensors[1], expectedTokens: prefixTokens.dropFirst())
        {
            let drop = (count - 1) - tailCount
            let slicedHidden = tensors[0][0..., drop..., 0...]
            let slicedTokens = tensors[1][0..., drop...]
            let trimmedHidden = MLX.where(MLXArray(true), slicedHidden, slicedHidden)
            let trimmedTokens = MLX.where(MLXArray(true), slicedTokens, slicedTokens)
            // Materialize the compact tail immediately so the full v1 tensors
            // release instead of staying pinned behind lazy slice/where nodes.
            eval(trimmedHidden, trimmedTokens)
            return PrefixCheckpoint(
                owner: ObjectIdentifier(self), count: count,
                arrays: [trimmedHidden, trimmedTokens, tensors[2]])
        }
        return nil
    }

    private func matches(
        _ arrays: [MLXArray], descriptors: [CBv2CheckpointTensorDescriptor]
    ) -> Bool {
        arrays.count == descriptors.count
            && zip(arrays, descriptors).allSatisfy {
                $0.shape == $1.shape && $0.dtype == $1.dtype.mlxDType
            }
    }

    private func tokensMatch(_ tokens: MLXArray, expectedTokens: ArraySlice<Int>) -> Bool {
        guard let info = try? tokens.evaluatedBufferInfo(), info.isRowContiguous,
            info.dataElements == tokens.size, tokens.size == expectedTokens.count,
            let pointer = mlx_array_data_int32(tokens.ctx)
        else { return false }
        // Compare imported evaluated storage directly. A lazy input is refused,
        // not evaluated here, so staging never creates an unreserved token copy.
        return withExtendedLifetime(tokens) {
            for (index, expected) in expectedTokens.enumerated() {
                if Int(pointer[index]) != expected { return false }
            }
            return true
        }
    }
}
