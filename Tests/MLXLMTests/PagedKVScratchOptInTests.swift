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
        let batchedColumnsOff = PagedKVScratchOptIn.$overrideForTesting.withValue(false) {
            PagedKVScratchOptIn.enabled
        }
        let batchedColumnsOn = PagedKVScratchOptIn.$overrideForTesting.withValue(true) {
            PagedKVScratchOptIn.enabled
        }
        #expect(!batchedColumnsOff)
        #expect(batchedColumnsOn)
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
        let maxHeadDim = kinds.map { max($0.headDim, $0.valueHeadDim) }.max() ?? 64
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
                    [kinds[layerIndex].kvHeads, length, maxHeadDim], key: MLXRandom.key(seed + 5_000)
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
}
