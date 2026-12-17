import Foundation
import MLX
import MLXFast
import Testing

@testable import MLXLMCommon

/// `PagedLayerCache.qwen4AttendDense` (`DARKBLOOM_QWEN4_DENSE_DECODE_READ`):
/// a Qwen4 QSA layer's one-row dense decode and MTP verify windows read
/// their K/V through `PagedCoveringRangeGather` (no zero-filled destination;
/// K and V views). The range read is byte-identical to `gatherRange` at every
/// segment size class, across page boundaries and binding passes; the layer's
/// outputs, positions and pages equal `updateAndAttend`'s step for step, as
/// the pool grows mid-test and across an MTP rollback trim; a faulted pool
/// and every case outside one segmented native row decline before any state
/// change.
@Suite("Qwen4 dense decode read", .serialized)
struct Qwen4DenseDecodeReadTests {
    private let headDim = 256
    private let kvHeads = 2
    private let queryHeads = 16
    private var scale: Float { 1.0 / Float(headDim).squareRoot() }

    private var layer: CBv2LayerKind {
        CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads,
            qwen4IndexerCompressRatio: 4)
    }

    private func backend(segmentBytes: Int?, capacity: Int = 128 << 20, maxLength: Int = 4096)
        throws -> PagedKVBackend
    {
        try PagedKVBackend(
            layerKinds: [layer],
            config: PagedKVPoolConfig(
                capacityBytes: capacity, dtype: .bfloat16, maxPrefillChunk: 1024,
                nominalMaxSequenceLength: maxLength, segmentSizeBytes: segmentBytes))
    }

    private func input(_ shape: [Int], seed: UInt64) -> MLXArray {
        let x = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
        eval(x)
        return x
    }

    private func bytes(_ a: MLXArray) -> [UInt8] {
        eval(a)
        return [UInt8](a.asData(access: .copy).data)
    }

    private func bits(_ x: MLXArray) -> [UInt32] {
        x.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    /// The covering read against `gatherRange` over the same range: every
    /// segment size class (64 KiB, 256 KiB, 1 MiB: two binding passes at 16K
    /// tokens, 64 MiB: one segment), page-boundary lengths and a mid start.
    @Test func coveringReadMatchesGatherRange() throws {
        for (segment, lengths) in [
            (64 << 10, [1, 15, 16, 17, 300]), (256 << 10, [129, 2_049]),
            (1 << 20, [16_389]), (64 << 20, [4_441]),
        ] {
            for length in lengths {
                let backend = try backend(
                    segmentBytes: segment, capacity: 160 << 20, maxLength: max(length, 64))
                let state = try backend.makeSequenceState(
                    layerKinds: [layer], promptLength: 0, maxLength: max(length, 64))
                defer { backend.release(state) }
                let row = try #require(state[0] as? PagedSequenceKV)
                row.write(
                    keys: input([kvHeads, length, headDim], seed: UInt64(length)),
                    values: input([kvHeads, length, headDim], seed: UInt64(length) + 1))
                #expect(row.supportsRangeCovering)
                for (start, count) in [(0, length), (length / 3, length - length / 3)]
                where count > 0 {
                    let today = row.gatherRange(start: start, count: count)
                    let covering = try #require(row.gatherRangeCovering(start: start, count: count))
                    #expect(covering.keys.shape == today.keys.shape)
                    #expect(
                        bytes(covering.keys) == bytes(today.keys),
                        "keys segment \(segment) length \(length) start \(start)")
                    #expect(
                        bytes(covering.values) == bytes(today.values),
                        "values segment \(segment) length \(length) start \(start)")
                }
            }
        }
    }

    private struct Pool {
        let backend: PagedKVBackend
        let state: [CBv2SequenceKV?]
        let row: PagedSequenceKV
        let cache: PagedLayerCache
    }

    /// One row prefilled with `prompt` tokens through `updateAndAttend`.
    private func pool(prompt: Int, seed: UInt64, rectangular: Bool) throws -> Pool {
        let backend = try backend(segmentBytes: 256 << 10)
        let state = try backend.makeSequenceState(
            layerKinds: [layer], promptLength: prompt, maxLength: 2048)
        let row = try #require(state[0] as? PagedSequenceKV)
        let cache = try #require(backend.makeLayerCaches().first)
        cache.setRetainsChunkForBorrowers(false)
        cache.setRows([row])
        cache.mtpSerializesRectangularAttention = rectangular
        eval(
            cache.updateAndAttend(
                queries: input([1, queryHeads, prompt, headDim], seed: seed),
                keys: input([1, kvHeads, prompt, headDim], seed: seed + 1),
                values: input([1, kvHeads, prompt, headDim], seed: seed + 2), scale: scale,
                sinks: nil))
        return Pool(backend: backend, state: state, row: row, cache: cache)
    }

    /// One window of `width` tokens on both pools; the dense read must take
    /// it, and the outputs, positions and pages must match.
    private func step(_ today: Pool, _ dense: Pool, width: Int, seed: UInt64, label: String)
        throws
    {
        let q = input([1, queryHeads, width, headDim], seed: seed)
        let k = input([1, kvHeads, width, headDim], seed: seed + 1)
        let v = input([1, kvHeads, width, headDim], seed: seed + 2)
        let a = today.cache.updateAndAttend(
            queries: q, keys: k, values: v, scale: scale, sinks: nil)
        let b = try #require(
            dense.cache.qwen4AttendDense(queries: q, keys: k, values: v, scale: scale),
            "\(label): declined")
        eval(a, b)
        #expect(a.shape == b.shape, "\(label)")
        #expect(bits(a) == bits(b), "\(label): output")
        #expect(today.row.absoluteOffset == dense.row.absoluteOffset, "\(label)")
        #expect(today.row.table == dense.row.table, "\(label)")
        #expect(
            today.cache.positionOffsets.asArray(Int32.self)
                == dense.cache.positionOffsets.asArray(Int32.self), "\(label)")
    }

    /// Decode steps from 370 to 410 keys (page boundaries every 16, a new
    /// 256 KiB segment at 384: the pool grows mid-test).
    @Test func decodeStepsMatchUpdateAndAttend() throws {
        let today = try pool(prompt: 370, seed: 10, rectangular: false)
        let dense = try pool(prompt: 370, seed: 10, rectangular: false)
        defer {
            today.backend.release(today.state)
            dense.backend.release(dense.state)
        }
        let before = Qwen4DenseDecodeReadInvocation.snapshot()
        for t in 0 ..< 40 {
            try step(today, dense, width: 1, seed: 1_000 + UInt64(t) * 3, label: "decode \(t)")
        }
        #expect(Qwen4DenseDecodeReadInvocation.snapshot().decode - before.decode == 40)
    }

    /// MTP verify windows of 3 tokens (the causal vector call) across a page
    /// boundary, an MTP rollback trim of 2 on both rows, then more windows
    /// and decode steps.
    @Test func verifyWindowsAndRollbackMatchTheRectangularPath() throws {
        let today = try pool(prompt: 250, seed: 20, rectangular: true)
        let dense = try pool(prompt: 250, seed: 20, rectangular: true)
        defer {
            today.backend.release(today.state)
            dense.backend.release(dense.state)
        }
        let before = Qwen4DenseDecodeReadInvocation.snapshot()
        for t in 0 ..< 4 {
            try step(today, dense, width: 3, seed: 2_000 + UInt64(t) * 3, label: "verify \(t)")
        }
        today.row.rollback(2)
        dense.row.rollback(2)
        today.cache.setRows([today.row])
        dense.cache.setRows([dense.row])
        #expect(today.row.absoluteOffset == dense.row.absoluteOffset)
        for t in 0 ..< 3 {
            try step(today, dense, width: 3, seed: 3_000 + UInt64(t) * 3, label: "after trim \(t)")
            try step(today, dense, width: 1, seed: 3_500 + UInt64(t) * 3, label: "decode \(t)")
        }
        let after = Qwen4DenseDecodeReadInvocation.snapshot()
        #expect(after.verify - before.verify == 7)
    }

    /// A faulted pool, a second row, a non-Qwen4 kind, a window off the
    /// causal vector call and a verify window outside MTP's rectangular mode
    /// all decline, before any state change.
    @Test func declinesOutsideTheSimpleCase() throws {
        let p = try pool(prompt: 64, seed: 30, rectangular: false)
        defer { p.backend.release(p.state) }
        let q3 = input([1, queryHeads, 3, headDim], seed: 31)
        let k3 = input([1, kvHeads, 3, headDim], seed: 32)
        let frontier = p.row.absoluteOffset
        // Not in MTP's rectangular mode: a 3-token window is a prompt chunk.
        #expect(p.cache.qwen4AttendDense(queries: q3, keys: k3, values: k3, scale: scale) == nil)
        // Width 5 at GQA 8 exceeds the causal vector call's 32 query simdgroups.
        p.cache.mtpSerializesRectangularAttention = true
        let q5 = input([1, queryHeads, 5, headDim], seed: 33)
        let k5 = input([1, kvHeads, 5, headDim], seed: 34)
        #expect(p.cache.qwen4AttendDense(queries: q5, keys: k5, values: k5, scale: scale) == nil)
        #expect(p.row.absoluteOffset == frontier)
        // A faulted pool.
        _ = p.backend.pool.writeValidation.refuse(
            "test fault", expected: .bfloat16, layerIndex: 0)
        let q1 = input([1, queryHeads, 1, headDim], seed: 35)
        let k1 = input([1, kvHeads, 1, headDim], seed: 36)
        #expect(p.cache.qwen4AttendDense(queries: q1, keys: k1, values: k1, scale: scale) == nil)
        #expect(p.row.absoluteOffset == frontier)
        // A non-Qwen4 kind.
        let plainKind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads)
        let plain = try PagedKVBackend(
            layerKinds: [plainKind],
            config: PagedKVPoolConfig(
                capacityBytes: 32 << 20, dtype: .bfloat16, segmentSizeBytes: 256 << 10))
        let plainState = try plain.makeSequenceState(
            layerKinds: [plainKind], promptLength: 0, maxLength: 256)
        defer { plain.release(plainState) }
        let plainCache = try #require(plain.makeLayerCaches().first)
        plainCache.setRows([try #require(plainState[0] as? PagedSequenceKV)])
        #expect(plainCache.qwen4AttendDense(queries: q1, keys: k1, values: k1, scale: scale) == nil)
    }
}
