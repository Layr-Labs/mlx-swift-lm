import Foundation
import MLX

extension EngineLoopV2 {
    /// Preserve each Qwen4 request's positioned/unpositioned contract when
    /// media forces a rectangular positions tensor for a mixed batch. This
    /// applies to ordinary, hidden-returning and MTP target forwards alike.
    /// Other architectures and all singleton/unpositioned calls are unchanged.
    func targetForward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache], ids: [CBv2RequestID],
        positionIds: MLXArray? = nil,
        inputEmbeddings: MLXArray? = nil,
        requirement: CBv2PrefillRequirement? = nil,
        phase: CBv2ForwardPhase? = nil
    ) throws -> (
        logits: MLXArray, recurrent: [CBv2RequestID: CBv2RecurrentStateEvaluation],
        innerState: [MLXArray]
    ) {
        let forward = {
            try self.targetForwardWithoutQwen4PositionScope(
                tokens: tokens, caches: caches, ids: ids, positionIds: positionIds,
                inputEmbeddings: inputEmbeddings, requirement: requirement, phase: phase)
        }
        return try withQwen4PositionScope(ids: ids, positionIds: positionIds, operation: forward)
    }

    /// Shared by ordinary and direct hidden-returning MTP target paths.
    /// Stateful MTP still uses the latter while batch pressure sets depth zero.
    func withQwen4PositionScope<Result>(
        ids: [CBv2RequestID], positionIds: MLXArray?,
        operation: () throws -> Result
    ) rethrows -> Result {
        guard positionIds != nil, ids.count > 1,
            layerKinds.contains(where: { $0.qwen4IndexerCompressRatio != nil })
        else { return try operation() }

        let explicit = ids.map { id -> Bool in
            guard let record = scheduler.record(for: id) else {
                preconditionFailure("Qwen4 position binding requires every scheduled request")
            }
            return record.request.positionState != nil
        }
        return try CBv2Qwen4PositionScope.withExplicitRows(explicit, operation: operation)
    }
}

extension EngineLoopV2 {
    /// `DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS`: an `on` word (`1`, `true`,
    /// `yes`, `on`; trimmed, any case) gives a Qwen4 target's decode steps the
    /// canonical text form of their request positions, `[B, 1]`
    /// (`CBv2PositionState.decodeTextPositionIds`), instead of the same values
    /// broadcast to every plane, `[axes, B, 1]` (`decodePositionIds`). A decode
    /// row's planes are equal by construction (one ramp per row: its cache
    /// offset plus its request's one decode delta), so the model's attention
    /// receives the same positions; it skips the plane-equality check
    /// (`Qwen4ExpTextPositions.canonicalText`), which reads two values back to
    /// the host in every full-attention layer of every such step. Off by
    /// default: unset or any other value keeps the broadcast form. Other
    /// models never take it (Qwen 3.5/3.6 batch paths require the planes).
    /// Read once per process.
    static let qwen4DecodeTextPositions = qwen4DecodeTextPositionsSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS"])

    static func qwen4DecodeTextPositionsSwitch(_ raw: String?) -> Bool {
        guard let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(value)
    }

    /// The positions of one rectangular `[B, 1]` decode step of `ids`: nil
    /// when no row carries request positions; the canonical text form on a
    /// Qwen4 target with `qwen4DecodeTextPositionsActive`; else the broadcast
    /// planes.
    func decodeStepPositionIds(ids: [CBv2RequestID], cacheOffsets: [Int]) -> MLXArray? {
        Self.decodeStepPositionIds(
            states: ids.map { scheduler.record(for: $0)?.request.positionState },
            cacheOffsets: cacheOffsets,
            textForm: qwen4DecodeTextPositionsActive && Self.isQwen4Target(layerKinds))
    }

    /// The decision itself: `textForm` gives the canonical text form, else
    /// the broadcast planes (today's positions, unchanged).
    static func decodeStepPositionIds(
        states: [CBv2PositionState?], cacheOffsets: [Int], textForm: Bool
    ) -> MLXArray? {
        textForm
            ? CBv2PositionState.decodeTextPositionIds(states: states, cacheOffsets: cacheOffsets)
            : CBv2PositionState.decodePositionIds(states: states, cacheOffsets: cacheOffsets)
    }

    /// A Qwen4 target: a layer with a QSA indexer, the predicate
    /// `withQwen4PositionScope` uses.
    static func isQwen4Target(_ kinds: [CBv2LayerKind]) -> Bool {
        kinds.contains(where: { $0.qwen4IndexerCompressRatio != nil })
    }
}

extension CBv2PositionState {
    /// `decodePositionIds` in the canonical text form: `[B, length]`, row `b`
    /// counting from its cache offset plus its request's decode delta (0 for a
    /// row without positions), the values `decodePositionIds` broadcasts to
    /// every plane. nil when no row carries positions.
    public static func decodeTextPositionIds(
        states: [CBv2PositionState?], cacheOffsets: [Int], length: Int = 1
    ) -> MLXArray? {
        precondition(states.count == cacheOffsets.count, "CBv2 position rows and offsets differ")
        guard states.contains(where: { $0 != nil }) else { return nil }
        precondition(length > 0, "CBv2 decode position length must be positive")
        var values: [Int32] = []
        values.reserveCapacity(states.count * length)
        for (state, cacheOffset) in zip(states, cacheOffsets) {
            precondition(cacheOffset >= 0, "CBv2 cache offset must be non-negative")
            let start = Int32(clamping: cacheOffset) &+ (state?.decodeDeltas[0] ?? 0)
            for index in 0 ..< length { values.append(start &+ Int32(clamping: index)) }
        }
        return MLXArray(values).reshaped([states.count, length])
    }
}
