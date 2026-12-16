// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLMCommon

@Suite("CBv2 paged KV scratch opt-in", .serialized)
struct PagedKVScratchOptInTests {
    private func kind() -> CBv2LayerKind {
        CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
    }

    private func slidingKind() -> CBv2LayerKind {
        CBv2LayerKind(attention: .slidingWindow(256), headDim: 64, kvHeads: 1, queryHeads: 2)
    }

    @Test func switchIsOffUnlessGivenAnOnWord() {
        let key = PagedKVScratchOptIn.environmentKey
        #expect(key == "DARKBLOOM_CBV2_PAGED_SCRATCH_REUSE")
        for value in ["1", "true", "TRUE", " yes ", "\ton\n", "On"] {
            #expect(PagedKVScratchOptIn.enabled(environment: [key: value]))
        }
        for value in ["", "0", "false", "no", "off", "2", "enable", "maybe"] {
            #expect(!PagedKVScratchOptIn.enabled(environment: [key: value]))
        }
        #expect(!PagedKVScratchOptIn.enabled(environment: [:]))
    }

    @Test func rollbackOffUsesParentZeroFillAndReferenceStaysZeroFilled() {
        #expect(PagedKVScratchOptIn.usesZeroFilledScratch(reference: false, enabled: false))
        #expect(!PagedKVScratchOptIn.usesZeroFilledScratch(reference: false, enabled: true))
        #expect(PagedKVScratchOptIn.usesZeroFilledScratch(reference: true, enabled: false))
        #expect(PagedKVScratchOptIn.usesZeroFilledScratch(reference: true, enabled: true))
        let off = PagedKVScratchOptIn.$overrideForTesting.withValue(false) {
            PagedKVScratchOptIn.usesZeroFilledScratch(reference: false)
        }
        let on = PagedKVScratchOptIn.$overrideForTesting.withValue(true) {
            PagedKVScratchOptIn.usesZeroFilledScratch(reference: false)
        }
        let referenceOn = PagedKVScratchOptIn.$overrideForTesting.withValue(true) {
            PagedKVScratchOptIn.usesZeroFilledScratch(reference: true)
        }
        #expect(off)
        #expect(!on)
        #expect(referenceOn)
        #expect(
            !PagedKVScratchOptIn.batchedColumnsZeroFillsScratch(
                reference: false, requested: false, enabled: false, paravirtual: false))
        #expect(
            !PagedKVScratchOptIn.batchedColumnsZeroFillsScratch(
                reference: false, requested: false, enabled: false, paravirtual: true))
        #expect(
            PagedKVScratchOptIn.batchedColumnsZeroFillsScratch(
                reference: false, requested: true, enabled: false, paravirtual: true),
            "env-on paravirtual helper must take the zero-filled guard")
        #expect(
            PagedKVScratchOptIn.batchedColumnsZeroFillsScratch(
                reference: false, requested: true, enabled: true, paravirtual: false))
        #expect(
            PagedKVScratchOptIn.batchedColumnsZeroFillsScratch(
                reference: true, requested: false, enabled: false, paravirtual: false))
        #expect(
            PagedKVScratchOptIn.batchedColumnsZeroFillsScratch(
                reference: true, requested: false, enabled: false, paravirtual: true))
        let helperOff = PagedKVScratchOptIn.$overrideForTesting.withValue(false) {
            PagedKVScratchOptIn.usesZeroFilledScratchForBatchedColumns(reference: false)
        }
        let helperOn = PagedKVScratchOptIn.$overrideForTesting.withValue(true) {
            PagedKVScratchOptIn.usesZeroFilledScratchForBatchedColumns(reference: false)
        }
        let helperReferenceOff = PagedKVScratchOptIn.$overrideForTesting.withValue(false) {
            PagedKVScratchOptIn.usesZeroFilledScratchForBatchedColumns(reference: true)
        }
        #expect(!helperOff)
        #expect(helperOn)
        #expect(helperReferenceOff)
    }

    private struct RunResult {
        let outputs: [Data]
        let keys: [Data]
        let values: [Data]
        let buckets: Int
        let zeroFilledScratch: Bool
    }

    private func run(
        reference: Bool, optIn: Bool, kinds requestedKinds: [CBv2LayerKind]? = nil,
        lengths requestedLengths: [Int]? = nil, dtype: DType = .bfloat16
    ) throws -> RunResult {
        let kinds = requestedKinds ?? [kind()]
        let lengths = requestedLengths ?? [513, 530]
        let maxKVHeads = kinds.map(\.kvHeads).max() ?? 1
        let maxHeadDim =
            kinds.map { max($0.headDim, $0.valueHeadDim) }.max() ?? 64
        let pageBytes = 2 * 16 * maxKVHeads * maxHeadDim * dtype.size
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 64 << 20, dtype: dtype, maxPrefillChunk: 128,
                nominalMaxSequenceLength: 1024, maxBufferLength: 16 << 20,
                segmentSizeBytes: 2 * pageBytes))
        var states: [[CBv2SequenceKV?]] = []
        defer {
            for state in states { backend.release(state) }
        }
        for (index, length) in lengths.enumerated() {
            let state = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: 0, maxLength: 1024)
            states.append(state)
            for (layerIndex, item) in state.enumerated() {
                guard let row = item as? PagedSequenceKV else { continue }
                let seed = UInt64(100 + index * 10 + layerIndex)
                let key = MLXRandom.normal(
                    [kinds[layerIndex].kvHeads, length, maxHeadDim], key: MLXRandom.key(seed)
                ).asType(dtype)
                let value = MLXRandom.normal(
                    [kinds[layerIndex].kvHeads, length, maxHeadDim],
                    key: MLXRandom.key(seed + 5_000)
                ).asType(dtype)
                for start in stride(from: 0, to: length, by: 128) {
                    let count = min(128, length - start)
                    row.write(
                        keys: key[0..., start ..< (start + count), 0...],
                        values: value[0..., start ..< (start + count), 0...])
                }
            }
        }
        let rowsByLayer: [[PagedSequenceKV]] = try (0 ..< kinds.count).map { layerIndex in
            try states.map { state in
                try #require(state[layerIndex] as? PagedSequenceKV)
            }
        }
        for row in rowsByLayer.flatMap({ $0 }) {
            eval(backend.pool.group(row.groupKey).writeFence)
        }
        let layers = try backend.makeLayerCaches().map {
            try #require($0 as? PagedLayerCache)
        }
        let heads = kinds[0].queryHeads
        let kvHeads = kinds[0].kvHeads
        let headDim = kinds[0].headDim
        let queryCount = lengths.count
        let q = MLXRandom.normal([queryCount, heads, 1, headDim], key: MLXRandom.key(301))
            .asType(dtype)
        let stepKey = MLXRandom.normal([queryCount, kvHeads, 1, headDim], key: MLXRandom.key(302))
            .asType(dtype)
        let stepValue = MLXRandom.normal(
            [queryCount, kvHeads, 1, headDim], key: MLXRandom.key(303)
        ).asType(dtype)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(layers.count)
        var bucketCounts: [Int] = []
        var zeroFilledFlags: [Bool] = []
        for (layerIndex, layer) in layers.enumerated() {
            layer.segmentDecodeReference = reference
            layer.setRows(rowsByLayer[layerIndex])
            let output = PagedKVScratchOptIn.$overrideForTesting.withValue(optIn) {
                layer.updateAndAttend(
                    queries: q, keys: stepKey, values: stepValue, scale: 0.125, sinks: nil)
            }
            outputs.append(output)
            bucketCounts.append(layer.segmentDispatchCache.prepared?.plan.buckets.count ?? 0)
            zeroFilledFlags.append(
                PagedKVScratchOptIn.$overrideForTesting.withValue(optIn) {
                    layer.segmentDecodeZeroFillsScratch
                })
        }
        let allRows = rowsByLayer.flatMap { $0 }
        let snapshots = allRows.map { $0.snapshot() }
        for output in outputs { eval(output) }
        for snapshot in snapshots { eval(snapshot.keys, snapshot.values) }
        let result = RunResult(
            outputs: outputs.map { $0.asData(access: .copy).data },
            keys: snapshots.map { $0.keys.asData(access: .copy).data },
            values: snapshots.map { $0.values.asData(access: .copy).data },
            buckets: bucketCounts.max() ?? 0,
            zeroFilledScratch: zeroFilledFlags.allSatisfy { $0 })
        for layer in layers { layer.setRows([]) }
        return result
    }

    private func expectEqual(
        _ other: RunResult, _ parent: RunResult,
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect(other.outputs == parent.outputs, sourceLocation: sourceLocation)
        #expect(other.keys == parent.keys, sourceLocation: sourceLocation)
        #expect(other.values == parent.values, sourceLocation: sourceLocation)
    }

    @Test func optInMatchesZeroFilledReferenceAndRollbackUsesParentPath() throws {
        let parent = try run(reference: false, optIn: false)
        let enabled = try run(reference: false, optIn: true)
        let reference = try run(reference: true, optIn: false)
        let referenceEnabled = try run(reference: true, optIn: true)
        #expect(parent.buckets > 1)
        #expect(enabled.buckets == parent.buckets)
        #expect(parent.zeroFilledScratch)
        #expect(!enabled.zeroFilledScratch)
        #expect(reference.zeroFilledScratch)
        #expect(referenceEnabled.zeroFilledScratch)
        for other in [enabled, reference, referenceEnabled] {
            expectEqual(other, parent)
        }
    }

    @Test func mixedLayersRowsAndDtypesMatchZeroFilledReference() throws {
        for dtype in [DType.bfloat16, .float32] {
            let types = [kind(), slidingKind()]
            let lengths = [511, 513, 600]
            let parent = try run(
                reference: false, optIn: false, kinds: types, lengths: lengths, dtype: dtype)
            let enabled = try run(
                reference: false, optIn: true, kinds: types, lengths: lengths, dtype: dtype)
            let reference = try run(
                reference: true, optIn: false, kinds: types, lengths: lengths, dtype: dtype)
            let referenceEnabled = try run(
                reference: true, optIn: true, kinds: types, lengths: lengths, dtype: dtype)
            #expect(parent.outputs.count == types.count)
            #expect(parent.buckets > 1)
            #expect(enabled.buckets == parent.buckets)
            #expect(parent.zeroFilledScratch)
            #expect(!enabled.zeroFilledScratch)
            #expect(reference.zeroFilledScratch)
            #expect(referenceEnabled.zeroFilledScratch)
            for other in [enabled, reference, referenceEnabled] {
                expectEqual(other, parent)
            }
        }
    }

    private struct BatchedResult {
        let output: Data
        let keys: Data
        let values: Data
    }

    private func runBatchedColumns(
        reference: Bool, optIn: Bool
    ) throws -> BatchedResult {
        let layer = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        let dtype = DType.bfloat16
        let prime = 511
        let columns = 4
        let backend = try PagedKVBackend(
            layerKinds: [layer],
            config: .init(
                capacityBytes: 64 << 20, dtype: dtype, maxPrefillChunk: 128,
                nominalMaxSequenceLength: 1024, maxBufferLength: 16 << 20,
                segmentSizeBytes: 1 << 20))
        let state = try backend.makeSequenceState(
            layerKinds: [layer], promptLength: 0, maxLength: 1024)
        defer { backend.release(state) }
        let row = try #require(state[0] as? PagedSequenceKV)
        let promptKey = MLXRandom.normal([1, prime, 64], key: MLXRandom.key(401)).asType(dtype)
        let promptValue = MLXRandom.normal([1, prime, 64], key: MLXRandom.key(402)).asType(dtype)
        for start in stride(from: 0, to: prime, by: 128) {
            let count = min(128, prime - start)
            row.write(
                keys: promptKey[0..., start ..< (start + count), 0...],
                values: promptValue[0..., start ..< (start + count), 0...])
        }
        let q = MLXRandom.normal([1, 2, columns, 64], key: MLXRandom.key(403)).asType(dtype)
        let k = MLXRandom.normal([1, 1, columns, 64], key: MLXRandom.key(404)).asType(dtype)
        let v = MLXRandom.normal([1, 1, columns, 64], key: MLXRandom.key(405)).asType(dtype)
        eval(q, k, v)
        let cache = try #require(backend.makeLayerCaches()[0] as? PagedLayerCache)
        cache.segmentDecodeReference = reference
        cache.setRows([row])
        cache.mtpSerializesRectangularAttention = true
        cache.mtpBatchesRectangularAttention = true
        let output = PagedMultiQueryAttention.$overrideForTesting.withValue(false) {
            PagedKVScratchOptIn.$overrideForTesting.withValue(optIn) {
                cache.updateAndAttend(
                    queries: q, keys: k, values: v, scale: 0.125, sinks: nil)
            }
        }
        #expect(cache.mtpBatchedAttentionCalls == 1)
        let snapshot = row.snapshot()
        eval(output, snapshot.keys, snapshot.values)
        let result = BatchedResult(
            output: output.asData(access: .copy).data,
            keys: snapshot.keys.asData(access: .copy).data,
            values: snapshot.values.asData(access: .copy).data)
        cache.setRows([])
        return result
    }

    @Test func batchedColumnsHelperMatchesAcrossModesAndReference() throws {
        let parent = try runBatchedColumns(reference: false, optIn: false)
        let enabled = try runBatchedColumns(reference: false, optIn: true)
        let reference = try runBatchedColumns(reference: true, optIn: false)
        let referenceEnabled = try runBatchedColumns(reference: true, optIn: true)
        for other in [enabled, reference, referenceEnabled] {
            #expect(other.output == parent.output)
            #expect(other.keys == parent.keys)
            #expect(other.values == parent.values)
        }
    }
}
