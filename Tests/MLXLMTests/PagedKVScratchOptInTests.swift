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
    }

    private struct RunResult {
        let output: Data
        let keys: [Data]
        let values: [Data]
        let buckets: Int
        let zeroFilledScratch: Bool
    }

    private func run(
        reference: Bool, optIn: Bool
    ) throws -> RunResult {
        let dtype = DType.bfloat16
        let kinds = [kind()]
        let pageBytes = 2 * 16 * 64 * dtype.size
        let segmentCount = 2 * (1024 / 16)
        let capacity =
            try segmentCount * Memory.allocationFootprintUpperBound(byteCount: 2 * pageBytes)
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: capacity, dtype: dtype, maxPrefillChunk: 128,
                nominalMaxSequenceLength: 1024, maxBufferLength: 16 << 20,
                segmentSizeBytes: 2 * pageBytes))
        let lengths = [513, 530]
        var states: [[CBv2SequenceKV?]] = []
        defer {
            for state in states { backend.release(state) }
        }
        for (index, length) in lengths.enumerated() {
            let state = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: 0, maxLength: 1024)
            states.append(state)
            let row = try #require(state[0] as? PagedSequenceKV)
            row.write(
                keys: MLXRandom.normal([1, length, 64], key: MLXRandom.key(UInt64(100 + index)))
                    .asType(dtype),
                values: MLXRandom.normal([1, length, 64], key: MLXRandom.key(UInt64(200 + index)))
                    .asType(dtype))
        }
        let rows = try states.map { state in
            try #require(state[0] as? PagedSequenceKV)
        }
        eval(backend.pool.group(rows[0].groupKey).writeFence)
        let layer = try #require(backend.makeLayerCaches()[0] as? PagedLayerCache)
        layer.segmentDecodeReference = reference
        layer.setRows(rows)
        let q = MLXRandom.normal([2, 2, 1, 64], key: MLXRandom.key(301)).asType(dtype)
        let stepKey = MLXRandom.normal([2, 1, 1, 64], key: MLXRandom.key(302)).asType(dtype)
        let stepValue = MLXRandom.normal([2, 1, 1, 64], key: MLXRandom.key(303)).asType(dtype)
        let output = PagedKVScratchOptIn.$overrideForTesting.withValue(optIn) {
            layer.updateAndAttend(
                queries: q, keys: stepKey, values: stepValue, scale: 0.125, sinks: nil)
        }
        let buckets = layer.segmentDispatchCache.prepared?.plan.buckets.count ?? 0
        let zeroFilledScratch = PagedKVScratchOptIn.$overrideForTesting.withValue(optIn) {
            layer.segmentDecodeZeroFillsScratch
        }
        let snapshots = rows.map { $0.snapshot() }
        eval(
            output, snapshots[0].keys, snapshots[0].values,
            snapshots[1].keys, snapshots[1].values)
        let result = RunResult(
            output: output.asData(access: .copy).data,
            keys: snapshots.map { $0.keys.asData(access: .copy).data },
            values: snapshots.map { $0.values.asData(access: .copy).data },
            buckets: buckets,
            zeroFilledScratch: zeroFilledScratch)
        layer.setRows([])
        return result
    }

    @Test func optInMatchesZeroFilledReferenceAndRollbackUsesParentPath() throws {
        let parent = try run(reference: false, optIn: false)
        let enabled = try run(reference: false, optIn: true)
        let reference = try run(reference: true, optIn: false)
        let referenceEnabled = try run(reference: true, optIn: true)
        #expect(parent.buckets > 1)
        #expect(parent.zeroFilledScratch)
        #expect(!enabled.zeroFilledScratch)
        #expect(reference.zeroFilledScratch)
        #expect(referenceEnabled.zeroFilledScratch)
        for other in [enabled, reference, referenceEnabled] {
            #expect(other.output == parent.output)
            #expect(other.keys == parent.keys)
            #expect(other.values == parent.values)
            #expect(other.buckets == parent.buckets)
        }
    }
}
