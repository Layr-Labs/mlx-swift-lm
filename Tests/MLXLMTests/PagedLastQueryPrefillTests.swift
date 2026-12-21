import MLX
import MLXRandom
import Testing

@testable import MLXLMCommon

@Suite(.serialized, .tags(.kernel))
struct PagedLastQueryPrefillTests {
    @Test(
        "PagedLayerCache updateAndAttendLastQuery matches full-chunk updateAndAttend on frontier row"
    )
    func pagedLastQueryPrefillParity() throws {
        MLXRandom.seed(123)
        let kind = CBv2LayerKind(
            attention: .full, headDim: 64, kvHeads: 2, queryHeads: 4)
        let poolConfig = PagedKVPoolConfig(
            pageSize: 16, capacityBytes: 8 * 1024 * 1024, dtype: .float32, maxPrefillChunk: 128)

        let backendFull = try PagedKVBackend(layerKinds: [kind], config: poolConfig)
        let backendLast = try PagedKVBackend(layerKinds: [kind], config: poolConfig)
        let stateFull = try backendFull.makeSequenceState(
            layerKinds: [kind], promptLength: 64, maxLength: 256)
        let stateLast = try backendLast.makeSequenceState(
            layerKinds: [kind], promptLength: 64, maxLength: 256)
        defer {
            backendFull.release(stateFull)
            backendLast.release(stateLast)
        }
        let rowFull = stateFull[0] as! PagedSequenceKV
        let rowLast = stateLast[0] as! PagedSequenceKV

        let cacheFull = backendFull.makeLayerCaches()[0]
        let cacheLast = backendLast.makeLayerCaches()[0]
        cacheFull.setRows([rowFull])
        cacheLast.setRows([rowLast])
        #expect(cacheLast.supportsLastQueryPrefill)

        let L = 40
        let q = MLXRandom.normal([1, 4, L, 64]).asType(.float32)
        let k = MLXRandom.normal([1, 2, L, 64]).asType(.float32)
        let v = MLXRandom.normal([1, 2, L, 64]).asType(.float32)

        let outFull = cacheFull.updateAndAttend(
            queries: q, keys: k, values: v, scale: 1.0, sinks: nil)
        let outLast = cacheLast.updateAndAttendLastQuery(
            queries: q[0..., 0..., (L - 1)..., 0...], keys: k, values: v, scale: 1.0, sinks: nil)
        eval(outFull, outLast, cacheFull.positionOffsets, cacheLast.positionOffsets)

        let diff = MLX.abs(outFull[0..., 0..., (L - 1)..., 0...] - outLast).max().item(Float.self)
        #expect(diff < 1e-4, "Paged last-query vs full attention frontier mismatch: \(diff)")
        #expect(rowLast.absoluteOffset == L)
        #expect(cacheLast.hostPositionOffsets == [Int32(L)])

        // Verify subsequent decode step also matches identically!
        let qDec = MLXRandom.normal([1, 4, 1, 64]).asType(.float32)
        let kDec = MLXRandom.normal([1, 2, 1, 64]).asType(.float32)
        let vDec = MLXRandom.normal([1, 2, 1, 64]).asType(.float32)
        let decFull = cacheFull.updateAndAttend(
            queries: qDec, keys: kDec, values: vDec, scale: 1.0, sinks: nil)
        let decLast = cacheLast.updateAndAttend(
            queries: qDec, keys: kDec, values: vDec, scale: 1.0, sinks: nil)
        eval(decFull, decLast)
        let decDiff = MLX.abs(decFull - decLast).max().item(Float.self)
        #expect(decDiff < 1e-4, "Post-last-query decode mismatch: \(decDiff)")
    }

    @Test(
        "PagedLayerCache updateAndAttendLastQuery matches updateAndAttend for B>1 with history and gates sliding off"
    )
    func pagedLastQueryPrefillBatchedAndHistoryParity() throws {
        MLXRandom.seed(271)
        let fullKind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 2, queryHeads: 4)
        let slidingKind = CBv2LayerKind(
            attention: .slidingWindow(32), headDim: 64, kvHeads: 2, queryHeads: 4)
        let poolConfig = PagedKVPoolConfig(
            pageSize: 16, capacityBytes: 16 * 1024 * 1024, dtype: .float32, maxPrefillChunk: 128)

        let backendFull = try PagedKVBackend(
            layerKinds: [fullKind, slidingKind], config: poolConfig)
        let backendLast = try PagedKVBackend(
            layerKinds: [fullKind, slidingKind], config: poolConfig)
        let sFull0 = try backendFull.makeSequenceState(
            layerKinds: [fullKind, slidingKind], promptLength: 64, maxLength: 256)
        let sFull1 = try backendFull.makeSequenceState(
            layerKinds: [fullKind, slidingKind], promptLength: 64, maxLength: 256)
        let sLast0 = try backendLast.makeSequenceState(
            layerKinds: [fullKind, slidingKind], promptLength: 64, maxLength: 256)
        let sLast1 = try backendLast.makeSequenceState(
            layerKinds: [fullKind, slidingKind], promptLength: 64, maxLength: 256)
        defer {
            backendFull.release(sFull0)
            backendFull.release(sFull1)
            backendLast.release(sLast0)
            backendLast.release(sLast1)
        }

        let cachesFull = backendFull.makeLayerCaches()
        let cachesLast = backendLast.makeLayerCaches()
        cachesFull[0].setRows([sFull0[0] as! PagedSequenceKV, sFull1[0] as! PagedSequenceKV])
        cachesLast[0].setRows([sLast0[0] as! PagedSequenceKV, sLast1[0] as! PagedSequenceKV])
        cachesLast[1].setRows([sLast0[1] as! PagedSequenceKV, sLast1[1] as! PagedSequenceKV])

        #expect(cachesLast[0].supportsLastQueryPrefill)
        #expect(!cachesLast[1].supportsLastQueryPrefill)

        // Seed history chunk (offset > 0) identically on both backends
        let qHist = MLXRandom.normal([2, 4, 19, 64]).asType(.float32)
        let kHist = MLXRandom.normal([2, 2, 19, 64]).asType(.float32)
        let vHist = MLXRandom.normal([2, 2, 19, 64]).asType(.float32)
        _ = cachesFull[0].updateAndAttend(
            queries: qHist, keys: kHist, values: vHist, scale: 0.25, sinks: nil)
        _ = cachesLast[0].updateAndAttend(
            queries: qHist, keys: kHist, values: vHist, scale: 0.25, sinks: nil)

        // Second chunk: full vs last-query for B=2 over existing history
        let L = 23
        let q2 = MLXRandom.normal([2, 4, L, 64]).asType(.float32)
        let k2 = MLXRandom.normal([2, 2, L, 64]).asType(.float32)
        let v2 = MLXRandom.normal([2, 2, L, 64]).asType(.float32)
        let outFull = cachesFull[0].updateAndAttend(
            queries: q2, keys: k2, values: v2, scale: 0.25, sinks: nil)
        let outLast = cachesLast[0].updateAndAttendLastQuery(
            queries: q2[0..., 0..., (L - 1)..., 0...], keys: k2, values: v2, scale: 0.25, sinks: nil
        )
        eval(outFull, outLast)
        let diff = MLX.abs(outFull[0..., 0..., (L - 1)..., 0...] - outLast).max().item(Float.self)
        #expect(diff < 1e-4, "Batched + history paged last-query mismatch: \(diff)")
        #expect(cachesLast[0].hostPositionOffsets == [Int32(19 + L), Int32(19 + L)])
    }
}
