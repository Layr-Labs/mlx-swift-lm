// FullSequenceKV.swift
//
// ContinuousBatchingV2 per-sequence KV storage for FULL attention layers.
//
// One instance owns the K/V for ONE sequence at ONE layer. There is no shared
// batch frontier, no left padding, and no batch-wide trim: joining or leaving
// a batch never touches this object (batch membership is just list membership
// in `CBv2LayerCache.rows`).

import Foundation
import MLX

/// Counters for the v2 core runtime's own host-interaction points.
///
/// The engine step loop must never force a host sync (`.item()`, `asArray`,
/// blocking `eval`) and must never rebuild per-row metadata arrays from host
/// integers outside membership changes. Any CBv2 core code that *does* touch
/// the host goes through these counters so tests can assert the step loop is
/// clean (see `CBv2CoreTests`). This deliberately does not instrument MLX
/// itself — only our own sync points.
public enum CBv2CoreInstrumentation {
    private static let lock = NSLock()

    nonisolated(unsafe) private static var _hostSyncs = 0
    nonisolated(unsafe) private static var _positionOffsetsHostRebuilds = 0

    /// Number of host syncs performed by CBv2 core code.
    public static var hostSyncs: Int {
        lock.lock()
        defer { lock.unlock() }
        return _hostSyncs
    }

    /// Number of times a layer cache rebuilt `positionOffsets` from host
    /// integers. Must only ever increase on batch membership changes.
    public static var positionOffsetsHostRebuilds: Int {
        lock.lock()
        defer { lock.unlock() }
        return _positionOffsetsHostRebuilds
    }

    /// Gate for `recordHostSync`: the engine's finalize readbacks count
    /// only while a test has switched counting on. Off (the default) the
    /// step path pays one static bool read per readback and never touches
    /// the lock — the same pattern as the engine's signposter gate. Tests
    /// flip it on before stepping and reset it afterwards.
    nonisolated(unsafe) static var countingEnabled = false

    static func recordHostSync() {
        guard countingEnabled else { return }
        lock.lock()
        defer { lock.unlock() }
        _hostSyncs += 1
    }

    static func recordPositionOffsetsHostRebuild() {
        lock.lock()
        defer { lock.unlock() }
        _positionOffsetsHostRebuilds += 1
    }
}

/// Internal hook so `CBv2LayerCache` can hand a row's lazily-mutated storage
/// arrays to the engine loop's `asyncEval` (graph/metadata hygiene: no
/// unconsumed lazy chain may grow O(steps) — DAR-325).
protocol CBv2InnerStateProviding {
    func cbv2InnerState() -> [MLXArray]
}

/// `CBv2SequenceKV` for full (non-windowed) attention.
///
/// Storage is one contiguous `[1, kvHeads, capacity, headDim]` buffer per
/// K and V, grown by doubling (initial capacity = promptLength + 256, capped
/// at `maxLength`). Appends are slice assignments — `mlx_slice_update`
/// donates the input buffer when refcount permits, so an append is O(n), not
/// O(cache). `update` returns temporal-order zero-copy strided views
/// `[..., 0..<retained, :]`; MLX SDPA accepts strided K/V.
public final class CBv2FullSequenceKV: CBv2SequenceKV, CBv2InnerStateProviding, CBv2Qwen4IndexerRow
{

    /// Extra slots allocated beyond the prompt so the first decode steps
    /// don't immediately grow the buffer.
    static let initialSlack = 256

    public private(set) var absoluteOffset: Int = 0
    public var retainedCount: Int { absoluteOffset }

    /// Hard cap on this sequence's length; growth beyond it is an engine
    /// admission bug and traps.
    public let maxLength: Int

    let kvHeads: Int
    let headDim: Int
    let valueHeadDim: Int
    /// Nil: capacity doubles. Set: capacity grows to `needed` rounded up to
    /// this many rows plus at most one more step (doubling capped there), so
    /// it stays within that bound of the rows held.
    let growthStep: Int?
    /// Set only by a qualified contiguous backend before publishing a fresh row.
    var streamsFullHistory = false

    private var keys: MLXArray?
    private var values: MLXArray?
    /// Appends so far, direct writes among them; a rollback leaves it.
    package private(set) var appends = 0
    /// Keep the rows twice and append to the two copies in turn. MLX copies a buffer whole at an
    /// append while the launches that last read it are still in flight; the copy whose turn it is
    /// was last read one append earlier, and only lacks the rows appended since. Set before the
    /// first append.
    package var appendsInTurn = false
    /// The copy whose turn is next: its first `rows` rows are the history's.
    private var nextCopy: (keys: MLXArray, values: MLXArray, rows: Int)?
    /// The last append's rows, the ones the next copy lacks. Read from the current copy instead,
    /// they would keep it in flight up to its own turn.
    private var lastRows: (keys: MLXArray, values: MLXArray, offset: Int)?
    private var capacity: Int
    package private(set) var directWriteFence: MLXArray?
    private var directBackingRealized = false
    package var directOffsetNeedsSync = false
    // New contiguous-v2 only. The scalar lease owns no rows/arrays, avoiding a
    // cycle; its charge survives every typed row and authorized export alias.
    var checkpointBacking: CBv2ContiguousCheckpointBacking?

    /// Qwen4 QSA indexer sidecar. Lives on the row so `setRows` rebinds can
    /// restore gathered-QSA state after MTP finalize invalidates composition.
    public var qwen4IndexKeys: MLXArray?
    public var qwen4IndexTokenCount: Int?
    public var qwen4IndexPositionIds: MLXArray?
    public var qwen4PooledIndexKeys: MLXArray?
    public var qwen4PooledIndexBlocks: Int = 0

    /// - Parameters:
    ///   - promptLength: expected prompt length, used to size the initial
    ///     allocation (`promptLength + 256`, capped at `maxLength`).
    ///   - maxLength: maximum total tokens this sequence may ever hold.
    ///   - kvHeads: the layer's KV head count, validated against `update` arrays.
    ///   - headDim: the key head dimension, validated against `update` arrays.
    ///   - valueHeadDim: the value head dimension, validated against `update`
    ///     arrays. Nil uses `headDim`.
    ///   - growthStep: nil (default) grows by doubling; a positive step bounds
    ///     growth to the next multiple of the step plus one step.
    public init(
        promptLength: Int, maxLength: Int, kvHeads: Int, headDim: Int, valueHeadDim: Int? = nil,
        growthStep: Int? = nil
    ) {
        precondition(maxLength > 0, "CBv2FullSequenceKV: maxLength must be > 0")
        precondition(
            promptLength <= maxLength,
            "CBv2FullSequenceKV: promptLength \(promptLength) exceeds maxLength \(maxLength)")
        self.maxLength = maxLength
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.valueHeadDim = valueHeadDim ?? headDim
        self.growthStep = growthStep.flatMap { $0 > 0 ? $0 : nil }
        self.capacity = min(maxLength, max(1, promptLength + Self.initialSlack))
    }

    public var byteCount: Int {
        (keys?.nbytes ?? 0) + (values?.nbytes ?? 0)
            + nextCopyBytes
    }
    package var nextCopyBytes: Int {
        nextCopy.map { $0.keys.nbytes + $0.values.nbytes } ?? 0
    }

    /// Adopt newly gathered native buffers without allocating and copying a
    /// second destination. This is request-local storage, never a checkpoint.
    convenience init(
        compactedKeys: MLXArray, compactedValues: MLXArray, retainedCount: Int, maxLength: Int
    ) {
        precondition(compactedKeys.ndim == 4 && compactedValues.ndim == 4)
        let capacity = compactedKeys.dim(2)
        precondition(retainedCount > 0 && retainedCount <= capacity && capacity <= maxLength)
        precondition(compactedKeys.dim(0) == 1 && compactedValues.dim(0) == 1)
        precondition(
            compactedKeys.dim(1) == compactedValues.dim(1)
                && compactedValues.dim(2) == capacity)
        precondition(
            CBv2KVGeometry(
                kvHeads: compactedKeys.dim(1),
                keyHeadDim: compactedKeys.dim(3), valueHeadDim: compactedValues.dim(3)) != nil)
        precondition(
            compactedKeys.dtype == compactedValues.dtype
                && [.float16, .bfloat16, .float32].contains(compactedKeys.dtype))
        self.init(
            promptLength: retainedCount, maxLength: maxLength,
            kvHeads: compactedKeys.dim(1), headDim: compactedKeys.dim(3),
            valueHeadDim: compactedValues.dim(3))
        keys = compactedKeys
        values = compactedValues
        self.capacity = capacity
        absoluteOffset = retainedCount
    }

    /// Transfer an exclusively owned, fully authenticated native destination.
    /// No prefix copy or lazy assignment may retain the staging buffers.
    init(
        restoredKeys: MLXArray, restoredValues: MLXArray, offset: Int,
        maxLength: Int, kvHeads: Int, headDim: Int, valueHeadDim: Int? = nil,
        checkpointBacking: CBv2ContiguousCheckpointBacking? = nil
    ) throws {
        let shape = [1, kvHeads, maxLength, headDim]
        let valueWidth = valueHeadDim ?? headDim
        let valueShape = [1, kvHeads, maxLength, valueWidth]
        guard maxLength > 0, offset > 0, offset <= maxLength,
            CBv2KVGeometry(kvHeads: kvHeads, keyHeadDim: headDim, valueHeadDim: valueWidth) != nil,
            restoredKeys.shape == shape, restoredValues.shape == valueShape,
            restoredKeys.dtype == restoredValues.dtype,
            [.float16, .bfloat16, .float32].contains(restoredKeys.dtype)
        else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
        self.maxLength = maxLength
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.valueHeadDim = valueWidth
        self.growthStep = nil
        self.capacity = maxLength
        self.absoluteOffset = offset
        self.keys = restoredKeys
        self.values = restoredValues
        self.checkpointBacking = checkpointBacking
    }

    deinit {
        keys = nil
        values = nil
        nextCopy = nil
        lastRows = nil
        directWriteFence = nil
        checkpointBacking = nil
    }

    /// A direct kernel writes into realized storage. Its fence orders the next
    /// kernel; ordinary MLX reads and buffer replacement need an explicit wait.
    package func flushDirectWriteFence() {
        guard let fence = directWriteFence else { return }
        eval(fence)
        directWriteFence = nil
    }

    package func prepareDirectWrite(count n: Int, dtype: DType) -> (
        keys: MLXArray, values: MLXArray, frontier: Int, capacity: Int, prev: MLXArray?
    )? {
        guard n > 0, n <= maxLength - absoluteOffset, headDim == valueHeadDim,
            dtype == .bfloat16 || dtype == .float16
        else { return nil }
        let needed = absoluteOffset + n
        if let keys, let values {
            guard keys.dtype == dtype, values.dtype == dtype else { return nil }
            if needed > capacity {
                flushDirectWriteFence()
                ensureCapacity(needed, keyTemplate: keys, valueTemplate: values)
                directBackingRealized = false
            }
        } else {
            let size = min(maxLength, max(capacity, needed))
            let shape = [1, kvHeads, size, headDim]
            guard let k = try? MLXArray.cbv2HostZeros(shape, dtype: dtype),
                let v = try? MLXArray.cbv2HostZeros(shape, dtype: dtype)
            else { return nil }
            keys = k
            values = v
            capacity = size
            directBackingRealized = true
        }
        guard let keys, let values else { return nil }
        if !directBackingRealized {
            eval(keys, values)
            directBackingRealized = true
        }
        return (keys, values, absoluteOffset, capacity, directWriteFence)
    }

    /// Makes the other copy the current one, with the rows it lacks.
    private func takeNextCopy() {
        guard let current = keys, let currentValues = values else { return }
        let next =
            nextCopy
            ?? (
                MLXArray.zeros(current.shape, dtype: current.dtype),
                MLXArray.zeros(currentValues.shape, dtype: currentValues.dtype), 0
            )
        let missing = min(next.rows, absoluteOffset) ..< absoluteOffset
        if !missing.isEmpty {
            let source: (keys: MLXArray, values: MLXArray)
            if let last = lastRows, missing.lowerBound >= last.offset,
                missing.upperBound <= last.offset + last.keys.dim(2)
            {
                let rows = missing.lowerBound - last.offset ..< missing.upperBound - last.offset
                source = (last.keys[.ellipsis, rows, 0...], last.values[.ellipsis, rows, 0...])
            } else {
                source = (
                    current[.ellipsis, missing, 0...], currentValues[.ellipsis, missing, 0...]
                )
            }
            next.keys[.ellipsis, missing, 0...] = source.keys
            next.values[.ellipsis, missing, 0...] = source.values
        }
        if nextCopy != nil { CBv2WayCounts.took(.historyInTurn, missing.count) }
        nextCopy = (current, currentValues, absoluteOffset)
        keys = next.keys
        values = next.values
    }

    package func commitDirectWrite(count n: Int, fence: MLXArray) {
        nextCopy = nil
        lastRows = nil
        precondition(directBackingRealized && n > 0 && n <= capacity - absoluteOffset)
        appends += 1
        absoluteOffset += n
        directWriteFence = fence
        directOffsetNeedsSync = true
    }

    public func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        precondition(
            newKeys.ndim == 4 && newValues.ndim == 4,
            "CBv2FullSequenceKV: K/V must be rank four")
        let n = newKeys.dim(2)
        precondition(
            newKeys.dim(0) == 1 && newValues.dim(0) == 1,
            "CBv2FullSequenceKV holds ONE sequence; got batch \(newKeys.dim(0))")
        precondition(
            newKeys.dim(1) == kvHeads && newValues.dim(1) == kvHeads,
            "CBv2FullSequenceKV: kvHeads mismatch (\(newKeys.dim(1)) != \(kvHeads))")
        precondition(
            newValues.dim(2) == n,
            "CBv2FullSequenceKV: keys/values token count mismatch")
        precondition(
            newKeys.dim(3) == headDim && newValues.dim(3) == valueHeadDim,
            "CBv2FullSequenceKV: K/V head width mismatch")
        // Existing rows retain their allocation dtype; slice assignment casts
        // appended pairs as before. Model phase drift is checked by the native
        // type probe, not by tightening this general-purpose row contract.
        precondition(
            newKeys.dtype == newValues.dtype
                && [.float16, .bfloat16, .float32].contains(newKeys.dtype),
            "CBv2FullSequenceKV: native K/V dtype mismatch")
        precondition(
            absoluteOffset + n <= maxLength,
            "CBv2FullSequenceKV: append past maxLength (\(absoluteOffset) + \(n) > \(maxLength)) — admission bug"
        )

        flushDirectWriteFence()
        if appendsInTurn, absoluteOffset > 0, absoluteOffset + n <= capacity {
            takeNextCopy()
        } else {
            nextCopy = nil
        }
        if appendsInTurn { lastRows = (newKeys, newValues, absoluteOffset) }
        ensureCapacity(absoluteOffset + n, keyTemplate: newKeys, valueTemplate: newValues)

        keys![.ellipsis, absoluteOffset ..< (absoluteOffset + n), 0...] = newKeys
        values![.ellipsis, absoluteOffset ..< (absoluteOffset + n), 0...] = newValues
        appends += 1
        absoluteOffset += n
        directBackingRealized = false
        directOffsetNeedsSync = false

        return (
            keys![.ellipsis, ..<absoluteOffset, 0...],
            values![.ellipsis, ..<absoluteOffset, 0...]
        )
    }

    public func snapshot() -> (keys: MLXArray, values: MLXArray, offset: Int) {
        flushDirectWriteFence()
        guard let keys, let values else {
            return (
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float16),
                MLXArray.zeros([1, kvHeads, 0, valueHeadDim], dtype: .float16),
                absoluteOffset
            )
        }
        return (
            keys[.ellipsis, ..<absoluteOffset, 0...],
            values[.ellipsis, ..<absoluteOffset, 0...],
            absoluteOffset
        )
    }

    /// Plain rollback is already value-exact (see `rollback`: the offset
    /// decrement makes the un-confirmed tail structurally unreachable and
    /// the confirmed prefix is untouched), so speculative begin/commit are
    /// the contract's default no-ops.
    public var supportsSpeculativeWrites: Bool { true }

    /// Rollback the last `n` tokens (speculative rejection). The un-confirmed
    /// tail is structurally unreachable afterwards: every view this class
    /// hands out is sliced to `..<absoluteOffset`, and the tail slots are
    /// overwritten by the next `update` before they can ever be exposed —
    /// so no zeroing pass is needed.
    public func rollback(_ n: Int) {
        precondition(n >= 0, "CBv2FullSequenceKV.rollback: negative n")
        precondition(
            n <= absoluteOffset,
            "CBv2FullSequenceKV.rollback(\(n)) exceeds retained \(absoluteOffset)")
        if n > 0 && directBackingRealized {
            flushDirectWriteFence()
            directOffsetNeedsSync = true
        }
        absoluteOffset -= n
    }

    func cbv2InnerState() -> [MLXArray] {
        [keys, values, directWriteFence].compactMap { $0 }
    }

    /// Doubling (`step` nil), or with a step: `needed` rounded up to the step,
    /// plus at most one more step of the doubled capacity.
    static func grownCapacity(current: Int, needed: Int, step: Int?) -> Int {
        guard let step else { return max(current * 2, needed) }
        let stepped = (needed + step - 1) / step * step
        return max(stepped, min(current * 2, stepped + step))
    }

    // MARK: - Private

    private func ensureCapacity(_ needed: Int, keyTemplate: MLXArray, valueTemplate: MLXArray) {
        if keys == nil {
            capacity = min(maxLength, max(capacity, needed))
            keys = MLXArray.zeros(
                [1, kvHeads, capacity, keyTemplate.dim(3)], dtype: keyTemplate.dtype)
            values = MLXArray.zeros(
                [1, kvHeads, capacity, valueTemplate.dim(3)], dtype: valueTemplate.dtype)
            return
        }
        guard needed > capacity else { return }

        // Grow by doubling, capped at maxLength. The concat copies the old
        // buffer once per doubling — amortized O(1) per appended token.
        let newCapacity = min(
            maxLength,
            Self.grownCapacity(
                current: capacity, needed: needed, step: growthStep))
        let growth = newCapacity - capacity
        keys = concatenated(
            [keys!, MLXArray.zeros([1, kvHeads, growth, keys!.dim(3)], dtype: keys!.dtype)],
            axis: 2)
        values = concatenated(
            [values!, MLXArray.zeros([1, kvHeads, growth, values!.dim(3)], dtype: values!.dtype)],
            axis: 2)
        capacity = newCapacity
    }
}
