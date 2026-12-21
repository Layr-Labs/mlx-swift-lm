import Foundation
import MLX
import MLXFast
import Testing

@testable import MLXLMCommon

/// `PagedLayerCache.qwen4AttendRowsDense` (`DARKBLOOM_QWEN4_DENSE_ROWS_READ`):
/// a Qwen4 QSA layer's exact multirow decode step writes every row's column and
/// reads every row's range through `PagedBoundRowsTransfer` (one launch per
/// segment binding batch). The bound write leaves every segment byte-identical
/// to `PagedSegmentTransfers.write` (contiguous, transposed and strided K/V; one
/// and two binding passes); the bound gather equals `gatherCombined` in every
/// output byte, the zero tail included (every segment size class, page
/// boundaries, more than 17 segments, capacity on and off); the layer's outputs,
/// cursors, tables, positions and pages equal `updateAndAttend`'s step for step
/// for 2, 5 and 8 rows as the pool grows, including rows past the one-pass rows
/// SDPA; a dtype fault gives today's fault output and pool; every case outside
/// the multirow decode declines before any state change.
@Suite("Qwen4 dense rows read", .serialized)
struct Qwen4DenseRowsReadTests {
    @Test func stridedSegmentWriteEligibility() {
        let key = PagedKVBackend.stridedSegmentWriteKey
        let kinds = (0 ..< 10).map { index in
            var kind = layer
            kind.modelLayerIndex = 4 * index + 3
            return kind
        }
        func enabled(
            _ value: String?, model: String? = "qwen4_moe", gpu: String = "Apple M5 Ultra",
            layers: [CBv2LayerKind]? = nil
        ) -> Bool {
            PagedKVBackend.usesStridedSegmentWrites(
                modelType: model, gpu: gpu, layers: layers ?? kinds,
                environment: value.map { [key: $0] } ?? [:])
        }
        #expect(enabled("1"))
        #expect(enabled("1", model: "qwen4_moe_text"))
        #expect(!enabled(nil))
        for value in ["0", "", " 1", "true", "off"] { #expect(!enabled(value)) }
        #expect(!enabled("1", model: nil))
        #expect(!enabled("1", model: "qwen4"))
        #expect(!enabled("1", gpu: "Apple M5 Max"))
        #expect(!enabled("1", gpu: ""))
        #expect(!enabled("1", layers: Array(kinds.dropLast())))
        var altered = kinds
        altered[9].modelLayerIndex = 38
        #expect(!enabled("1", layers: altered))
        altered = kinds
        altered[0].queryHeads = 24
        #expect(!enabled("1", layers: altered))
        altered = kinds
        altered[3].valueHeadDim = 128
        #expect(!enabled("1", layers: altered))
    }

    private let headDim = 256
    private let kvHeads = 2
    private let queryHeads = 16
    private var scale: Float { 1.0 / Float(headDim).squareRoot() }

    private var layer: CBv2LayerKind {
        CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads,
            qwen4IndexerCompressRatio: 4)
    }

    private func backend(
        segmentBytes: Int, capacity: Int = 160 << 20, maxLength: Int = 2048,
        prefillChunk: Int = 2048
    ) throws -> PagedKVBackend {
        try PagedKVBackend(
            layerKinds: [layer],
            config: PagedKVPoolConfig(
                capacityBytes: capacity, dtype: .bfloat16, maxPrefillChunk: prefillChunk,
                nominalMaxSequenceLength: maxLength, segmentSizeBytes: segmentBytes))
    }

    private func input(_ shape: [Int], seed: UInt64) -> MLXArray {
        let x = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
        eval(x)
        return x
    }

    /// `[B, H, L, D]` K/V in the layout `layout` names: 0 contiguous, 1 a lazily
    /// transposed view (as the rope / q-k kernels hand them over), 2 a view
    /// whose head dimension is strided.
    private func kv(_ b: Int, _ l: Int, seed: UInt64, layout: Int) -> MLXArray {
        switch layout {
        case 1:
            return input([b, l, kvHeads, headDim], seed: seed).transposed(0, 2, 1, 3)
        case 2:
            return input([b, kvHeads, l, 2 * headDim], seed: seed)[
                .ellipsis, .stride(from: 0, by: 2)]
        default:
            return input([b, kvHeads, l, headDim], seed: seed)
        }
    }

    private func bytes(_ a: MLXArray) -> [UInt8] {
        eval(a)
        return [UInt8](a.asData(access: .copy).data)
    }

    private func bits(_ x: MLXArray) -> [UInt32] {
        x.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    private struct Rows {
        let backend: PagedKVBackend
        let states: [[CBv2SequenceKV?]]
        let rows: [PagedSequenceKV]
        var group: PagedKVGroup { backend.pool.group(backend.pool.groupKey(forLayer: 0)) }
        func release() { for state in states { backend.release(state) } }
    }

    /// Rows whose histories (`prompts`) are written directly, the same bytes
    /// for the same seeds in every pool.
    private func rows(_ backend: PagedKVBackend, prompts: [Int], seed: UInt64) throws -> Rows {
        var states: [[CBv2SequenceKV?]] = []
        var rows: [PagedSequenceKV] = []
        for (index, prompt) in prompts.enumerated() {
            let state = try backend.makeSequenceState(
                layerKinds: [layer], promptLength: 0, maxLength: 2048)
            let row = try #require(state[0] as? PagedSequenceKV)
            let s = seed + UInt64(index) * 10
            row.write(
                keys: input([kvHeads, prompt, headDim], seed: s),
                values: input([kvHeads, prompt, headDim], seed: s + 1))
            states.append(state)
            rows.append(row)
        }
        return Rows(backend: backend, states: states, rows: rows)
    }

    /// Every committed segment's storage bytes, by segment index.
    private func segmentBytes(_ group: PagedKVGroup) -> [Int: [UInt8]] {
        eval(group.writeFence)
        var out: [Int: [UInt8]] = [:]
        for (index, segment) in group.segments { out[index] = bytes(segment.storage) }
        return out
    }

    /// The bound write against `PagedSegmentTransfers.write` of the transposed
    /// K/V: every segment size class, 2 / 5 / 8 rows, one column per row (A1's
    /// decode case, one binding pass) and three per row at 64 KiB segments (24
    /// segments: two binding passes), each K/V layout.
    @Test(arguments: [false, true])
    func boundWriteMatchesSegmentWrite(strided: Bool) throws {
        let prompts = [59, 130, 17, 64, 111, 112, 200, 7]
        for segment in [64 << 10, 256 << 10, 1 << 20, 64 << 20] {
            for (b, l) in [(2, 1), (5, 1), (8, 1)] + (segment == 64 << 10 ? [(8, 3)] : []) {
                for layout in 0 ..< 3 {
                    let label = "segment \(segment) rows \(b) width \(l) layout \(layout)"
                    let today = try rows(
                        try backend(segmentBytes: segment), prompts: Array(prompts[0 ..< b]),
                        seed: 100)
                    let bound = try rows(
                        try backend(segmentBytes: segment), prompts: Array(prompts[0 ..< b]),
                        seed: 100)
                    defer {
                        today.release()
                        bound.release()
                    }
                    let k = kv(b, l, seed: 7 + UInt64(layout), layout: layout)
                    let v = kv(b, l, seed: 17 + UInt64(layout), layout: layout)
                    var todaySlots: [Int32] = []
                    var boundSlots: [Int32] = []
                    for (a, c) in zip(today.rows, bound.rows) {
                        todaySlots += try #require(a.reserveNativeWriteSlots(count: l))
                        boundSlots += try #require(c.reserveNativeWriteSlots(count: l))
                    }
                    #expect(todaySlots == boundSlots, "\(label): slots")
                    PagedSegmentTransfers.write(
                        group: today.group, slots: todaySlots,
                        keys: k.transposed(1, 0, 2, 3).reshaped(kvHeads, b * l, -1),
                        values: v.transposed(1, 0, 2, 3).reshaped(kvHeads, b * l, -1),
                        strided: strided)
                    PagedBoundRowsTransfer.write(
                        group: bound.group, slots: boundSlots, keys: k, values: v)
                    let a = segmentBytes(today.group)
                    let c = segmentBytes(bound.group)
                    #expect(a.keys.sorted() == c.keys.sorted(), "\(label): segments")
                    for index in a.keys.sorted() {
                        #expect(a[index] == c[index], "\(label): segment \(index)")
                    }
                }
            }
        }
    }

    /// The bound gather against `gatherCombined` over the rows' concatenated
    /// slots: every segment size class (64 KiB with a 300-token row: more than
    /// 17 segments, two binding passes), page-boundary lengths, the whole
    /// history and the decode range, capacity off and stepped.
    @Test func boundGatherMatchesGatherCombined() throws {
        for (segment, prompts) in [
            (64 << 10, [1, 15, 16, 17, 300]), (256 << 10, [129, 2_000, 33]),
            (1 << 20, [1_500, 16, 17, 900, 64]), (64 << 20, [700, 1_100]),
        ] {
            let pool = try rows(try backend(segmentBytes: segment), prompts: prompts, seed: 300)
            defer { pool.release() }
            for count in [2, prompts.count] {
                var slots: [Int32] = []
                for row in pool.rows[0 ..< count] {
                    let range = row.decodeAttendRange
                    slots += try #require(
                        row.nativeGatherSlots(start: range.start, count: range.length))
                }
                for capacity in [nil, (slots.count + 1_023) / 1_024 * 1_024, slots.count + 5] {
                    let label =
                        "segment \(segment) rows \(count) capacity \(String(describing: capacity))"
                    let today = PagedSegmentTransfers.gatherCombined(
                        group: pool.group, slots: slots, capacity: capacity)
                    let bound = PagedBoundRowsTransfer.gather(
                        group: pool.group, slots: slots, capacity: capacity)
                    #expect(today.shape == bound.shape, "\(label): shape")
                    #expect(bytes(today) == bytes(bound), "\(label): bytes")
                }
            }
        }
    }

    private struct Bank {
        let backend: PagedKVBackend
        let states: [[CBv2SequenceKV?]]
        let rows: [PagedSequenceKV]
        let cache: PagedLayerCache
        func release() { for state in states { backend.release(state) } }
    }

    /// Rows prefilled one by one through `updateAndAttend`, then bound together.
    private func bank(prompts: [Int], segment: Int, seed: UInt64) throws -> Bank {
        let backend = try backend(segmentBytes: segment)
        let cache = try #require(backend.makeLayerCaches().first)
        cache.setRetainsChunkForBorrowers(false)
        var states: [[CBv2SequenceKV?]] = []
        var rows: [PagedSequenceKV] = []
        for (index, prompt) in prompts.enumerated() {
            let state = try backend.makeSequenceState(
                layerKinds: [layer], promptLength: prompt, maxLength: 2048)
            let row = try #require(state[0] as? PagedSequenceKV)
            let s = seed + UInt64(index) * 10
            cache.setRows([row])
            eval(
                cache.updateAndAttend(
                    queries: input([1, queryHeads, prompt, headDim], seed: s),
                    keys: input([1, kvHeads, prompt, headDim], seed: s + 1),
                    values: input([1, kvHeads, prompt, headDim], seed: s + 2), scale: scale,
                    sinks: nil))
            eval(cache.innerState())
            states.append(state)
            rows.append(row)
        }
        cache.setRows(rows)
        return Bank(backend: backend, states: states, rows: rows, cache: cache)
    }

    /// `steps` decode steps on both layers under the Qwen4 gather scope: the
    /// bound path must take every step, with today's outputs, cursors, tables,
    /// positions and capacity count; afterwards every row's pages hold today's
    /// K/V.
    private func compare(prompts: [Int], segment: Int, steps: Int, seed: UInt64) throws {
        let today = try bank(prompts: prompts, segment: segment, seed: seed)
        let bound = try bank(prompts: prompts, segment: segment, seed: seed)
        defer {
            today.release()
            bound.release()
        }
        let b = prompts.count
        let before = Qwen4DenseRowsReadInvocation.snapshot()
        for t in 0 ..< steps {
            let label = "rows \(b) step \(t)"
            let s = seed + 1_000 + UInt64(t) * 3
            let q = input([b, queryHeads, 1, headDim], seed: s)
            let k = kv(b, 1, seed: s + 1, layout: t % 3)
            let v = kv(b, 1, seed: s + 2, layout: (t + 1) % 3)
            let (x, y) = try PagedGatherCapacity.$qwen4Scope.withValue(true) {
                let x = today.cache.updateAndAttend(
                    queries: q, keys: k, values: v, scale: scale, sinks: nil)
                let y = try #require(
                    bound.cache.qwen4AttendRowsDense(queries: q, keys: k, values: v, scale: scale),
                    "\(label): declined")
                return (x, y)
            }
            eval(x, y)
            eval(today.cache.innerState(), bound.cache.innerState())
            #expect(x.shape == y.shape, "\(label)")
            #expect(bits(x) == bits(y), "\(label): output")
            for (r, (a, c)) in zip(today.rows, bound.rows).enumerated() {
                #expect(a.absoluteOffset == c.absoluteOffset, "\(label) row \(r): cursor")
                #expect(a.table == c.table, "\(label) row \(r): table")
                #expect(a.tableVersion == c.tableVersion, "\(label) row \(r): table version")
            }
            #expect(
                today.cache.positionOffsets.asArray(Int32.self)
                    == bound.cache.positionOffsets.asArray(Int32.self), "\(label): positions")
            #expect(today.cache.hostPositionOffsets == bound.cache.hostPositionOffsets, "\(label)")
            #expect(
                today.cache.sharedGatherCapacityForTesting
                    == bound.cache.sharedGatherCapacityForTesting, "\(label): capacity")
        }
        let after = Qwen4DenseRowsReadInvocation.snapshot()
        #expect(after.calls - before.calls == steps)
        #expect(after.rows - before.rows == steps * b)
        for (r, (a, c)) in zip(today.rows, bound.rows).enumerated() {
            let x = a.gatherRange(start: 0, count: a.absoluteOffset)
            let y = c.gatherRange(start: 0, count: c.absoluteOffset)
            #expect(bytes(x.keys) == bytes(y.keys), "row \(r): keys")
            #expect(bytes(x.values) == bytes(y.values), "row \(r): values")
        }
    }

    /// 40 decode steps for 2, 5 and 8 rows at 256 KiB segments (7 usable pages:
    /// rows allocate pages and new segments mid-test).
    @Test func decodeStepsMatchUpdateAndAttend() throws {
        let prompts = [59, 130, 17, 64, 111, 112, 200, 7]
        for b in [2, 5, 8] {
            try compare(
                prompts: Array(prompts[0 ..< b]), segment: 256 << 10, steps: 40,
                seed: 10 + UInt64(b))
        }
    }

    /// A row past the one-pass rows SDPA (1,023 keys) takes the per-row SDPA
    /// fallback on both paths; at 64 KiB segments every read spans more than 17
    /// segments.
    @Test func longRowsTakeTheSameFallback() throws {
        try compare(prompts: [1_030, 40], segment: 256 << 10, steps: 6, seed: 60)
        try compare(prompts: [300, 290, 18], segment: 64 << 10, steps: 6, seed: 70)
    }

    /// K/V of another dtype: the same fault output and recorded fault as
    /// `updateAndAttend`, and no row moves.
    @Test func dtypeFaultMatchesToday() throws {
        let prompts = [40, 70]
        let today = try bank(prompts: prompts, segment: 256 << 10, seed: 80)
        let bound = try bank(prompts: prompts, segment: 256 << 10, seed: 80)
        defer {
            today.release()
            bound.release()
        }
        let q = input([2, queryHeads, 1, headDim], seed: 81)
        let k = input([2, kvHeads, 1, headDim], seed: 82).asType(.float16)
        let x = today.cache.updateAndAttend(
            queries: q, keys: k, values: k, scale: scale, sinks: nil)
        let y = try #require(
            bound.cache.qwen4AttendRowsDense(queries: q, keys: k, values: k, scale: scale))
        #expect(bits(x) == bits(y))
        #expect(today.backend.pool.writeValidation.isFaulted)
        #expect(bound.backend.pool.writeValidation.isFaulted)
        for (a, c) in zip(today.rows, bound.rows) {
            #expect(a.absoluteOffset == c.absoluteOffset)
        }
        #expect(bound.rows.map(\.absoluteOffset) == prompts)
    }

    /// One row, a verify window, a faulted pool and a non-Qwen4 kind decline,
    /// before any state change.
    @Test func declinesOutsideTheMultirowDecode() throws {
        let p = try bank(prompts: [64, 33], segment: 256 << 10, seed: 90)
        defer { p.release() }
        let frontier = p.rows.map(\.absoluteOffset)
        let q1 = input([2, queryHeads, 1, headDim], seed: 91)
        let k1 = input([2, kvHeads, 1, headDim], seed: 92)
        // A verify window (three tokens per row).
        p.cache.mtpSerializesRectangularAttention = true
        let q3 = input([2, queryHeads, 3, headDim], seed: 93)
        let k3 = input([2, kvHeads, 3, headDim], seed: 94)
        #expect(
            p.cache.qwen4AttendRowsDense(queries: q3, keys: k3, values: k3, scale: scale) == nil)
        p.cache.mtpSerializesRectangularAttention = false
        // One row.
        p.cache.setRows([p.rows[0]])
        #expect(
            p.cache.qwen4AttendRowsDense(
                queries: q1[0 ..< 1], keys: k1[0 ..< 1], values: k1[0 ..< 1], scale: scale) == nil)
        p.cache.setRows(p.rows)
        #expect(p.rows.map(\.absoluteOffset) == frontier)
        // A faulted pool.
        _ = p.backend.pool.writeValidation.refuse("test fault", expected: .bfloat16, layerIndex: 0)
        #expect(
            p.cache.qwen4AttendRowsDense(queries: q1, keys: k1, values: k1, scale: scale) == nil)
        #expect(p.rows.map(\.absoluteOffset) == frontier)
        // A non-Qwen4 kind.
        let plainKind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads)
        let plain = try PagedKVBackend(
            layerKinds: [plainKind],
            config: PagedKVPoolConfig(
                capacityBytes: 32 << 20, dtype: .bfloat16, segmentSizeBytes: 256 << 10))
        let plainStates = try (0 ..< 2).map { _ in
            try plain.makeSequenceState(layerKinds: [plainKind], promptLength: 0, maxLength: 256)
        }
        defer { for state in plainStates { plain.release(state) } }
        let plainCache = try #require(plain.makeLayerCaches().first)
        plainCache.setRows(try plainStates.map { try #require($0[0] as? PagedSequenceKV) })
        #expect(
            plainCache.qwen4AttendRowsDense(queries: q1, keys: k1, values: k1, scale: scale) == nil)
    }
}
