// StreamingRingSequenceKV.swift
//
// Opt-in sink-preserving ring KV for long-context full-attention layers.
// Sinks ([0, sinkTokens)) live in fixed slots and are never overwritten;
// later positions share a modular recentWindow ring. Default-off: only the
// explicitly configured contiguous backend creates these rows.
//
// Views returned by update() are in temporal order (sinks, recent history,
// chunk). AttentionV1 reads lastUpdateKeyPositions to build the exact
// sink+window mask; speculative updates stage writes so rollback is exact.

import Foundation
import MLX

public final class CBv2StreamingRingSequenceKV: CBv2SequenceKV, CBv2InnerStateProviding {
    public let geometry: CBv2StreamingRingGeometry
    let kvHeads: Int
    let headDim: Int
    let valueHeadDim: Int

    public private(set) var absoluteOffset: Int
    private var oldestValidRecent: Int

    public var retainedCount: Int {
        geometry.retainedCount(absoluteOffset: absoluteOffset, oldestValidRecent: oldestValidRecent)
    }

    private var keys: MLXArray?
    private var values: MLXArray?
    private var speculativeWriteArmed = false
    private var staged: (keys: MLXArray, values: MLXArray, basePosition: Int)?

    /// Absolute key positions of the views returned by the most recent
    /// update. AttentionV1 uses this to build the exact sink+window mask.
    var lastUpdateKeyPositions: [Int] = []

    public init(
        geometry: CBv2StreamingRingGeometry, kvHeads: Int, headDim: Int,
        valueHeadDim: Int? = nil
    ) {
        precondition(kvHeads > 0 && headDim > 0, "CBv2StreamingRingSequenceKV: invalid geometry")
        self.geometry = geometry
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.valueHeadDim = valueHeadDim ?? headDim
        self.absoluteOffset = 0
        self.oldestValidRecent = geometry.sinkTokens
    }

    deinit {
        keys = nil
        values = nil
        staged = nil
    }

    public func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        precondition(
            newKeys.ndim == 4 && newValues.ndim == 4,
            "CBv2StreamingRingSequenceKV: K/V must be rank four")
        let n = newKeys.dim(2)
        precondition(
            newKeys.dim(0) == 1 && newValues.dim(0) == 1,
            "CBv2StreamingRingSequenceKV holds ONE sequence; got batch \(newKeys.dim(0))")
        precondition(
            newKeys.dim(1) == kvHeads && newValues.dim(1) == kvHeads,
            "CBv2StreamingRingSequenceKV: kvHeads mismatch (\(newKeys.dim(1)) != \(kvHeads))")
        precondition(
            newValues.dim(2) == n,
            "CBv2StreamingRingSequenceKV: keys/values token count mismatch")
        precondition(n > 0, "CBv2StreamingRingSequenceKV: empty update")
        precondition(
            newKeys.dim(3) == headDim && newValues.dim(3) == valueHeadDim,
            "CBv2StreamingRingSequenceKV: K/V head width mismatch")
        precondition(
            newKeys.dtype == newValues.dtype
                && [.float16, .bfloat16, .float32].contains(newKeys.dtype),
            "CBv2StreamingRingSequenceKV: native K/V dtype mismatch")

        if speculativeWriteArmed {
            return stageSpeculativeUpdate(newKeys: newKeys, newValues: newValues, count: n)
        }
        precondition(
            staged == nil,
            "CBv2StreamingRingSequenceKV: plain update with a staged speculative write pending")

        allocateIfNeeded(keyTemplate: newKeys, valueTemplate: newValues)
        let plan = geometry.updatePlan(
            chunkStart: absoluteOffset, count: n, oldestValidRecent: oldestValidRecent)

        var kParts: [MLXArray] = []
        var vParts: [MLXArray] = []
        if plan.sinkHistoryCount > 0 {
            kParts.append(keys![.ellipsis, 0 ..< plan.sinkHistoryCount, 0...])
            vParts.append(values![.ellipsis, 0 ..< plan.sinkHistoryCount, 0...])
        }
        if plan.recentHistoryCount > 0 {
            kParts.append(
                contentsOf: ringSlices(keys!, from: plan.recentHistoryStart, to: plan.chunkStart))
            vParts.append(
                contentsOf: ringSlices(values!, from: plan.recentHistoryStart, to: plan.chunkStart))
        }
        kParts.append(newKeys)
        vParts.append(newValues)
        let returnedKeys = kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2)
        let returnedValues = vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2)

        if plan.sinkWriteCount > 0 {
            let count = plan.sinkWriteCount
            let start = plan.chunkStart
            let keyBuffer = keys!
            let valueBuffer = values!
            keyBuffer[.ellipsis, start ..< (start + count), 0...] =
                newKeys[.ellipsis, 0 ..< count, 0...]
            valueBuffer[.ellipsis, start ..< (start + count), 0...] =
                newValues[.ellipsis, 0 ..< count, 0...]
        }
        if plan.recentWriteCount > 0 {
            let skip = plan.tokenSkipForRecentWrite
            writeRing(
                keys!, tokens: newKeys[.ellipsis, skip..., 0...],
                firstPosition: plan.recentWriteFirstPosition)
            writeRing(
                values!, tokens: newValues[.ellipsis, skip..., 0...],
                firstPosition: plan.recentWriteFirstPosition)
        }

        absoluteOffset = plan.chunkEnd
        oldestValidRecent = plan.oldestValidRecentAfter
        lastUpdateKeyPositions = plan.keyPositions
        return (returnedKeys, returnedValues)
    }

    // MARK: - Speculative (MTP) staging

    public var supportsSpeculativeWrites: Bool { true }

    public func beginSpeculativeWrite() {
        precondition(
            !speculativeWriteArmed,
            "CBv2StreamingRingSequenceKV: beginSpeculativeWrite while already armed")
        precondition(
            staged == nil,
            "CBv2StreamingRingSequenceKV: beginSpeculativeWrite with a staged update pending")
        speculativeWriteArmed = true
    }

    private func stageSpeculativeUpdate(
        newKeys: MLXArray, newValues: MLXArray, count n: Int
    ) -> (MLXArray, MLXArray) {
        let logical = snapshot()
        let snapCount = logical.keys.dim(2)
        let sinkCount = min(geometry.sinkTokens, snapCount)
        let recentCount = snapCount - sinkCount
        let historyRecentCount = min(recentCount, geometry.recentWindow - 1)
        let historyFrom = snapCount - historyRecentCount

        var kParts: [MLXArray] = []
        var vParts: [MLXArray] = []
        if sinkCount > 0 {
            kParts.append(logical.keys[.ellipsis, 0 ..< sinkCount, 0...])
            vParts.append(logical.values[.ellipsis, 0 ..< sinkCount, 0...])
        }
        if historyRecentCount > 0 {
            kParts.append(logical.keys[.ellipsis, historyFrom ..< snapCount, 0...])
            vParts.append(logical.values[.ellipsis, historyFrom ..< snapCount, 0...])
        }
        kParts.append(newKeys)
        vParts.append(newValues)
        let returnedKeys = kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2)
        let returnedValues = vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2)

        let keyPositions =
            Array(0 ..< sinkCount)
            + Array((absoluteOffset - historyRecentCount) ..< absoluteOffset)
            + Array(absoluteOffset ..< (absoluteOffset + n))

        if let existing = staged {
            let confirmed = absoluteOffset - existing.basePosition
            precondition(
                confirmed >= 0 && confirmed <= existing.keys.dim(2),
                "CBv2StreamingRingSequenceKV: staged range out of bounds")
            let existingKeys = existing.keys[.ellipsis, 0 ..< confirmed, 0...]
            let existingValues = existing.values[.ellipsis, 0 ..< confirmed, 0...]
            staged = (
                concatenated([existingKeys, newKeys], axis: 2),
                concatenated([existingValues, newValues], axis: 2),
                existing.basePosition
            )
        } else {
            staged = (newKeys, newValues, absoluteOffset)
        }
        absoluteOffset += n
        lastUpdateKeyPositions = keyPositions
        return (returnedKeys, returnedValues)
    }

    public func commitSpeculativeWrite() {
        speculativeWriteArmed = false
        guard let txn = staged else {
            lastUpdateKeyPositions = []
            return
        }
        staged = nil
        let confirmed = absoluteOffset - txn.basePosition
        if confirmed > 0 {
            allocateIfNeeded(keyTemplate: txn.keys, valueTemplate: txn.values)
            let base = txn.basePosition
            let end = absoluteOffset
            if base < geometry.sinkTokens {
                let sinkEnd = min(end, geometry.sinkTokens)
                let sinkWrite = sinkEnd - base
                if sinkWrite > 0 {
                    let keyBuffer = keys!
                    let valueBuffer = values!
                    keyBuffer[.ellipsis, base ..< (base + sinkWrite), 0...] =
                        txn.keys[.ellipsis, 0 ..< sinkWrite, 0...]
                    valueBuffer[.ellipsis, base ..< (base + sinkWrite), 0...] =
                        txn.values[.ellipsis, 0 ..< sinkWrite, 0...]
                }
            }
            let recentStart = max(base, geometry.sinkTokens)
            let recentCount = max(0, end - recentStart)
            let writeCount = min(recentCount, geometry.recentWindow)
            if writeCount > 0 {
                let skip = confirmed - writeCount
                writeRing(
                    keys!, tokens: txn.keys[.ellipsis, skip ..< confirmed, 0...],
                    firstPosition: end - writeCount)
                writeRing(
                    values!, tokens: txn.values[.ellipsis, skip ..< confirmed, 0...],
                    firstPosition: end - writeCount)
            }
            oldestValidRecent = geometry.recentLowerBound(
                oldestValidRecent: oldestValidRecent, absoluteOffset: absoluteOffset)
        }
        lastUpdateKeyPositions = []
    }

    public func snapshot() -> (keys: MLXArray, values: MLXArray, offset: Int) {
        if let txn = staged {
            return stagedSnapshot(txn)
        }
        guard let keys, let values, retainedCount > 0 else {
            return (
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float16),
                MLXArray.zeros([1, kvHeads, 0, valueHeadDim], dtype: .float16),
                absoluteOffset
            )
        }
        let sinkCount = min(geometry.sinkTokens, absoluteOffset)
        let lower = geometry.recentLowerBound(
            oldestValidRecent: oldestValidRecent, absoluteOffset: absoluteOffset)
        var kParts: [MLXArray] = []
        var vParts: [MLXArray] = []
        if sinkCount > 0 {
            kParts.append(keys[.ellipsis, 0 ..< sinkCount, 0...])
            vParts.append(values[.ellipsis, 0 ..< sinkCount, 0...])
        }
        if lower < absoluteOffset {
            kParts.append(contentsOf: ringSlices(keys, from: lower, to: absoluteOffset))
            vParts.append(contentsOf: ringSlices(values, from: lower, to: absoluteOffset))
        }
        return (
            kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2),
            vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2),
            absoluteOffset
        )
    }

    private func stagedSnapshot(
        _ txn: (keys: MLXArray, values: MLXArray, basePosition: Int)
    ) -> (keys: MLXArray, values: MLXArray, offset: Int) {
        let base = txn.basePosition
        var kParts: [MLXArray] = []
        var vParts: [MLXArray] = []
        if let keys, let values, base > 0 {
            let sinkCount = min(geometry.sinkTokens, base)
            let lower = geometry.recentLowerBound(
                oldestValidRecent: oldestValidRecent, absoluteOffset: base)
            if sinkCount > 0 {
                kParts.append(keys[.ellipsis, 0 ..< sinkCount, 0...])
                vParts.append(values[.ellipsis, 0 ..< sinkCount, 0...])
            }
            if lower < base {
                kParts.append(contentsOf: ringSlices(keys, from: lower, to: base))
                vParts.append(contentsOf: ringSlices(values, from: lower, to: base))
            }
        }
        let confirmed = absoluteOffset - base
        if confirmed > 0 {
            kParts.append(txn.keys[.ellipsis, 0 ..< confirmed, 0...])
            vParts.append(txn.values[.ellipsis, 0 ..< confirmed, 0...])
        }
        guard !kParts.isEmpty else {
            return (
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float16),
                MLXArray.zeros([1, kvHeads, 0, valueHeadDim], dtype: .float16),
                absoluteOffset
            )
        }
        return (
            kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2),
            vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2),
            absoluteOffset
        )
    }

    public func fastForward(to offset: Int) {
        preconditionFailure(
            "CBv2StreamingRingSequenceKV does not support prefix fast-forward; streaming plans disable prefix reuse"
        )
    }

    public func rollback(_ n: Int) {
        precondition(n >= 0, "CBv2StreamingRingSequenceKV.rollback: negative n")
        if let txn = staged {
            precondition(
                n <= absoluteOffset - txn.basePosition,
                "CBv2StreamingRingSequenceKV.rollback(\(n)) exceeds staged range")
            absoluteOffset -= n
            lastUpdateKeyPositions = []
            return
        }
        precondition(
            n <= retainedCount,
            "CBv2StreamingRingSequenceKV.rollback(\(n)) exceeds retained \(retainedCount)")
        absoluteOffset -= n
        if absoluteOffset < oldestValidRecent {
            oldestValidRecent = max(geometry.sinkTokens, absoluteOffset)
        }
        lastUpdateKeyPositions = []
    }

    public var byteCount: Int {
        (keys?.nbytes ?? 0) + (values?.nbytes ?? 0)
            + (staged.map { $0.keys.nbytes + $0.values.nbytes } ?? 0)
    }

    func cbv2InnerState() -> [MLXArray] {
        var roots: [MLXArray] = []
        if let keys { roots.append(keys) }
        if let values { roots.append(values) }
        if let txn = staged {
            roots.append(txn.keys)
            roots.append(txn.values)
        }
        return roots
    }

    // MARK: - Ring geometry

    private func ringSlices(_ array: MLXArray, from: Int, to: Int) -> [MLXArray] {
        guard to > from else { return [] }
        let count = to - from
        precondition(count <= geometry.recentWindow, "ring range exceeds recentWindow")
        precondition(from >= geometry.sinkTokens, "recent ring range starts in sinks")
        let start = geometry.slot(forPosition: from)
        if start + count <= geometry.capacity {
            return [array[.ellipsis, start ..< (start + count), 0...]]
        }
        return [
            array[.ellipsis, start ..< geometry.capacity, 0...],
            array[
                .ellipsis,
                geometry.sinkTokens
                    ..< (geometry.sinkTokens + (count - (geometry.capacity - start))), 0...],
        ]
    }

    private func writeRing(_ buffer: MLXArray, tokens: MLXArray, firstPosition: Int) {
        let n = tokens.dim(2)
        precondition(n <= geometry.recentWindow, "writeRing: more tokens than recentWindow slots")
        precondition(firstPosition >= geometry.sinkTokens, "writeRing: first position is a sink")
        let start = geometry.slot(forPosition: firstPosition)
        if start + n <= geometry.capacity {
            buffer[.ellipsis, start ..< (start + n), 0...] = tokens
        } else {
            let first = geometry.capacity - start
            buffer[.ellipsis, start ..< geometry.capacity, 0...] = tokens[.ellipsis, ..<first, 0...]
            buffer[.ellipsis, geometry.sinkTokens ..< (geometry.sinkTokens + (n - first)), 0...] =
                tokens[.ellipsis, first..., 0...]
        }
    }

    private func allocateIfNeeded(keyTemplate: MLXArray, valueTemplate: MLXArray) {
        guard keys == nil else { return }
        keys = MLXArray.zeros(
            [1, kvHeads, geometry.capacity, keyTemplate.dim(3)], dtype: keyTemplate.dtype)
        values = MLXArray.zeros(
            [1, kvHeads, geometry.capacity, valueTemplate.dim(3)], dtype: valueTemplate.dtype)
    }
}
