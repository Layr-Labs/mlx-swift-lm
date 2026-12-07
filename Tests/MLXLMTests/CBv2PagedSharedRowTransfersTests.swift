import Foundation
import MLX
import MLXFast
import Testing

@testable import MLXLMCommon

/// Qwen4 exact paged decode for several rows of a segmented pool shares one
/// K/V write and one read pass (`decodeExactSharedTransfers`). Every row's
/// output and every page it leaves behind must equal the row decoded alone.
@Suite(.serialized)
struct CBv2PagedSharedRowTransfersTests {
    private let headDim = 256
    private let kvHeads = 2
    private let queryHeads = 16
    private var scale: Float { 1.0 / Float(headDim).squareRoot() }

    private var layer: CBv2LayerKind {
        CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads,
            qwen4IndexerCompressRatio: 4)
    }

    private func backend() throws -> PagedKVBackend {
        try PagedKVBackend(
            layerKinds: [layer],
            config: PagedKVPoolConfig(
                capacityBytes: 64 << 20, dtype: .bfloat16, maxPrefillChunk: 256,
                nominalMaxSequenceLength: 1024, segmentSizeBytes: 1 << 20))
    }

    private func input(_ shape: [Int], seed: UInt64) -> MLXArray {
        let x = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
        eval(x)
        return x
    }

    private func bits(_ x: MLXArray) -> [UInt32] {
        x.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    @Test func sharedRowTransfersMatchRowsDecodedAlone() throws {
        let prompts = [59, 130, 17, 64]
        let steps = 20
        let shared = try backend()
        let alone = try backend()
        let sharedRows = try prompts.map {
            try #require(
                shared.makeSequenceState(layerKinds: [layer], promptLength: $0, maxLength: 512)[0]
                    as? PagedSequenceKV)
        }
        let aloneRows = try prompts.map {
            try #require(
                alone.makeSequenceState(layerKinds: [layer], promptLength: $0, maxLength: 512)[0]
                    as? PagedSequenceKV)
        }
        defer {
            for row in sharedRows { shared.release([row]) }
            for row in aloneRows { alone.release([row]) }
        }
        let sharedCache = shared.makeLayerCaches()[0]
        let aloneCache = alone.makeLayerCaches()[0]
        // Prefill each row alone in both pools.
        for (index, prompt) in prompts.enumerated() {
            let q = input([1, queryHeads, prompt, headDim], seed: UInt64(100 + index))
            let k = input([1, kvHeads, prompt, headDim], seed: UInt64(200 + index))
            let v = input([1, kvHeads, prompt, headDim], seed: UInt64(300 + index))
            for (cache, row) in [(sharedCache, sharedRows[index]), (aloneCache, aloneRows[index])] {
                cache.setRows([row])
                eval(
                    cache.updateAndAttend(queries: q, keys: k, values: v, scale: scale, sinks: nil))
                eval(cache.innerState())
            }
        }
        let before = PagedSharedRowTransfersInvocation.snapshot()
        for step in 0 ..< steps {
            let rows = prompts.count
            let q = input([rows, queryHeads, 1, headDim], seed: UInt64(1000 + step))
            let k = input([rows, kvHeads, 1, headDim], seed: UInt64(2000 + step))
            let v = input([rows, kvHeads, 1, headDim], seed: UInt64(3000 + step))
            sharedCache.setRows(sharedRows)
            let together = sharedCache.updateAndAttend(
                queries: q, keys: k, values: v, scale: scale, sinks: nil)
            eval(together)
            eval(sharedCache.innerState())
            for row in 0 ..< rows {
                let r = row ..< row + 1
                aloneCache.setRows([aloneRows[row]])
                let one = aloneCache.updateAndAttend(
                    queries: q[r], keys: k[r], values: v[r], scale: scale, sinks: nil)
                eval(one)
                eval(aloneCache.innerState())
                #expect(bits(together[r]) == bits(one), "step=\(step) row=\(row)")
            }
        }
        let after = PagedSharedRowTransfersInvocation.snapshot()
        #expect(after.calls - before.calls == steps)
        #expect(after.rows - before.rows == steps * prompts.count)
        // Every page each row now owns holds the same K/V as the row alone.
        for (sharedRow, aloneRow) in zip(sharedRows, aloneRows) {
            #expect(sharedRow.absoluteOffset == aloneRow.absoluteOffset)
            let a = sharedRow.gatherRange(start: 0, count: sharedRow.absoluteOffset)
            let b = aloneRow.gatherRange(start: 0, count: aloneRow.absoluteOffset)
            eval(a.keys, a.values, b.keys, b.values)
            #expect(bits(a.keys) == bits(b.keys))
            #expect(bits(a.values) == bits(b.values))
        }
    }

    /// MTP cohort verify windows (rectangular, serialized per column) share
    /// the write and read passes too: every column of every row equals the
    /// row's window verified alone.
    @Test func sharedRowTransfersMatchVerifyWindowsAlone() throws {
        let prompts = [59, 200, 31]
        let width = 5
        let shared = try backend()
        let alone = try backend()
        let sharedRows = try prompts.map {
            try #require(
                shared.makeSequenceState(layerKinds: [layer], promptLength: $0, maxLength: 512)[0]
                    as? PagedSequenceKV)
        }
        let aloneRows = try prompts.map {
            try #require(
                alone.makeSequenceState(layerKinds: [layer], promptLength: $0, maxLength: 512)[0]
                    as? PagedSequenceKV)
        }
        defer {
            for row in sharedRows { shared.release([row]) }
            for row in aloneRows { alone.release([row]) }
        }
        let sharedCache = shared.makeLayerCaches()[0]
        let aloneCache = alone.makeLayerCaches()[0]
        for (index, prompt) in prompts.enumerated() {
            let q = input([1, queryHeads, prompt, headDim], seed: UInt64(400 + index))
            let k = input([1, kvHeads, prompt, headDim], seed: UInt64(500 + index))
            let v = input([1, kvHeads, prompt, headDim], seed: UInt64(600 + index))
            for (cache, row) in [(sharedCache, sharedRows[index]), (aloneCache, aloneRows[index])] {
                cache.setRows([row])
                eval(
                    cache.updateAndAttend(queries: q, keys: k, values: v, scale: scale, sinks: nil))
                eval(cache.innerState())
            }
        }
        sharedCache.mtpSerializesRectangularAttention = true
        aloneCache.mtpSerializesRectangularAttention = true
        let before = PagedSharedRowTransfersInvocation.snapshot()
        for round in 0 ..< 3 {
            let rows = prompts.count
            let q = input([rows, queryHeads, width, headDim], seed: UInt64(4000 + round))
            let k = input([rows, kvHeads, width, headDim], seed: UInt64(5000 + round))
            let v = input([rows, kvHeads, width, headDim], seed: UInt64(6000 + round))
            sharedCache.setRows(sharedRows)
            let together = sharedCache.updateAndAttend(
                queries: q, keys: k, values: v, scale: scale, sinks: nil)
            eval(together)
            eval(sharedCache.innerState())
            for row in 0 ..< rows {
                let r = row ..< row + 1
                aloneCache.setRows([aloneRows[row]])
                let one = aloneCache.updateAndAttend(
                    queries: q[r], keys: k[r], values: v[r], scale: scale, sinks: nil)
                eval(one)
                eval(aloneCache.innerState())
                #expect(bits(together[r]) == bits(one), "round=\(round) row=\(row)")
            }
        }
        #expect(PagedSharedRowTransfersInvocation.snapshot().calls - before.calls == 3)
        for (sharedRow, aloneRow) in zip(sharedRows, aloneRows) {
            let a = sharedRow.gatherRange(start: 0, count: sharedRow.absoluteOffset)
            let b = aloneRow.gatherRange(start: 0, count: aloneRow.absoluteOffset)
            eval(a.keys, a.values, b.keys, b.values)
            #expect(bits(a.keys) == bits(b.keys))
            #expect(bits(a.values) == bits(b.values))
        }
    }
}
