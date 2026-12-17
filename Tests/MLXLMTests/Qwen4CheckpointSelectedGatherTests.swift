import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Qwen4's prefix reuse is the complete recurrent checkpoint: the model turns
/// KV-only prefix reuse off (`supportsPrefixReuse`) and checkpoint reuse on
/// (`supportsRecurrentCheckpointReuse`), so a prefix hit installs its QSA rows
/// through `PagedKVPool.importCheckpoint` -> `adoptExclusiveCheckpointPages`.
/// That leaves `frozenHighWater` and `baseOffset` at zero, so the row keeps
/// the compact sparse decode path (`supportsQwen4SelectedGather`, S1-S4).
///
/// This pins that: a checkpoint-imported row keeps
/// `supportsQwen4SelectedBlockGather`, and its selected gathers (token
/// indices, and blocks computed in the gather) at the imported frontier and
/// after decode appends past it are the bits of a cold row that wrote the
/// same K/V. Served geometry (2 KV heads of 256, bf16), past the 2,048-key
/// budget, on a page-aligned and a partial frontier, across binding passes.
@Suite("Qwen4 checkpoint-imported selected gather", .serialized)
struct Qwen4CheckpointSelectedGatherTests {
    static let kvHeads = 2
    static let headDim = 256
    /// Three 32 KB pages per segment: a 2.6K row spans many more segments
    /// than one gather pass binds.
    static let segmentBytes = 3 * 2 * kvHeads * CBv2PagedDefaults.pageSize * headDim * 2

    static func kind() -> CBv2LayerKind {
        CBv2LayerKind(attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: 8 * kvHeads)
    }

    static func kv(_ count: Int, seed: UInt64) -> (keys: MLXArray, values: MLXArray) {
        let keys = MLXRandom.normal([kvHeads, count, headDim], key: MLXRandom.key(seed))
            .asType(.bfloat16)
        let values = MLXRandom.normal([kvHeads, count, headDim], key: MLXRandom.key(seed + 1))
            .asType(.bfloat16)
        eval(keys, values)
        return (keys, values)
    }

    /// `prefix` staged as a complete-checkpoint frame (wire layout
    /// `[1, kvHeads, tokens, headDim]`, the page dtype) and imported.
    static func imported(
        backend: PagedKVBackend, admission: AdmissionV2, prefix: (keys: MLXArray, values: MLXArray),
        maximumTokens: Int
    ) throws -> CBv2PagedCheckpointAdoption {
        let kinds = [kind()]
        let position = prefix.keys.dim(1)
        let plan = try CBv2PagedCheckpointStoragePlan(
            layerKinds: kinds, config: backend.pool.config, position: position)
        let lease = try admission.reserveCheckpointStage(
            targetBytes: plan.nativeBytes,
            auxiliaryBytes: try Memory.allocationFootprintUpperBound(byteCount: 8), scratchBytes: 16
        )
        let storage = try CBv2PagedCheckpointStorage(plan: plan) { array in
            try withError { eval(array) }
        }
        let frame: CBv2PagedCheckpointFrame
        do {
            for (isValues, array) in [(false, prefix.keys), (true, prefix.values)] {
                let data = array.asData(access: .copy).data
                var offset = 0
                while offset < data.count {
                    let count = min(1 << 20, data.count - offset)
                    try storage.append(
                        layerIndex: 0, values: isValues, byteOffset: offset,
                        data: data.subdata(in: offset ..< offset + count))
                    offset += count
                }
            }
            let allocationStream = StreamOrDevice.default
            let auxiliary = MLXArray.zeros([4], dtype: .float16, stream: allocationStream)
            try withError {
                eval(auxiliary)
                allocationStream.stream.synchronize()
            }
            frame = try CBv2PagedCheckpointFrame(
                storage: storage, auxiliary: [auxiliary], lease: lease)
        } catch {
            storage.close()
            lease.closeAfterDroppingOwners()
            throw error
        }
        defer { frame.close() }
        return try backend.pool.importCheckpoint(
            frame, admission: admission, requestID: .init(1), layerKinds: kinds,
            maximumTokens: maximumTokens)
    }

    /// Both selected-gather forms of `imported` and `cold` at their current
    /// (equal) length, for decode and verify widths, spread and random
    /// selections.
    static func expectSameGathers(
        imported: PagedSequenceKV, cold: PagedSequenceKV, seed: UInt64
    ) {
        let length = imported.absoluteOffset
        #expect(cold.absoluteOffset == length)
        #expect(imported.frozenHighWater == 0 && imported.baseOffset == 0)
        #expect(imported.supportsQwen4SelectedGather)
        #expect(imported.supportsQwen4SelectedBlockGather)
        for width in [1, 6] {
            for random in [false, true] {
                let offset = length - width
                let selected = Qwen4SelectedBlockGatherTests.selectedBlocks(
                    offset: offset, width: width, seed: random ? seed + UInt64(width) : nil)
                let indices = Qwen4ExpCompactQSA.tokenIndices(
                    selected: selected, offset: offset, keyTokens: length)
                let label = "length=\(length) width=\(width) random=\(random)"
                let a = imported.gatherSelected(indices)
                let b = cold.gatherSelected(indices)
                #expect(a.keys.shape == b.keys.shape, "\(label)")
                #expect(
                    Qwen4SelectedBlockGatherTests.bytes(a.keys)
                        == Qwen4SelectedBlockGatherTests.bytes(b.keys), "keys \(label)")
                #expect(
                    Qwen4SelectedBlockGatherTests.bytes(a.values)
                        == Qwen4SelectedBlockGatherTests.bytes(b.values), "values \(label)")
                let fa = imported.gatherSelectedBlocks(
                    selected, queryOffset: offset, keyTokens: length)
                let fb = cold.gatherSelectedBlocks(selected, queryOffset: offset, keyTokens: length)
                #expect(fa.keys.shape == fb.keys.shape, "\(label)")
                #expect(
                    Qwen4SelectedBlockGatherTests.bytes(fa.keys)
                        == Qwen4SelectedBlockGatherTests.bytes(fb.keys), "block keys \(label)")
                #expect(
                    Qwen4SelectedBlockGatherTests.bytes(fa.values)
                        == Qwen4SelectedBlockGatherTests.bytes(fb.values), "block values \(label)")
            }
        }
    }

    @Test(arguments: [2560, 2601])
    func checkpointImportedRowGathersTheColdRowsBits(_ position: Int) throws {
        let kinds = [Self.kind()]
        let maximumTokens = position + 16
        let seed = UInt64(9_700 + position)
        let prefix = Self.kv(position, seed: seed)
        let suffix = Self.kv(6, seed: seed + 2)

        // Cold twin: an ordinary row that wrote the same K/V.
        let coldBackend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 64 << 20, dtype: .bfloat16, maxPrefillChunk: maximumTokens,
                nominalMaxSequenceLength: maximumTokens, segmentSizeBytes: Self.segmentBytes))
        let coldStates = try coldBackend.makeSequenceState(
            layerKinds: kinds, promptLength: 0, maxLength: maximumTokens)
        defer { coldBackend.release(coldStates) }
        let cold = try #require(coldStates[0] as? PagedSequenceKV)
        cold.write(keys: prefix.keys, values: prefix.values)

        // The same prefix through the complete-checkpoint import.
        let config = PagedKVPoolConfig(
            capacityBytes: 64 << 20, maxPrefillChunk: 64, maxBufferLength: 64 << 20,
            segmentSizeBytes: Self.segmentBytes, layerDTypes: [.bfloat16])
        let backend = try PagedKVBackend(layerKinds: kinds, config: config)
        let admission = AdmissionV2(
            layerKinds: kinds, bytesCapacity: 64 << 20,
            config: .init(
                watermarkFraction: 0, elementBytes: 2, layerElementBytes: [2],
                fixedBytesPerRequest: 8), residency: CBv2PagedKVResidency(config: config))
        backend.pool.bindAdmission(admission)
        let adopted = try Self.imported(
            backend: backend, admission: admission, prefix: prefix, maximumTokens: maximumTokens)
        defer { adopted.release() }
        let row = try #require(adopted.rows.first)
        #expect(row.absoluteOffset == position)
        let plan = PagedSelectedGather.prepare(
            group: backend.pool.group(row.groupKey), pages: row.table)
        #expect(PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs).count > 1)

        // At the imported frontier, after one decode token, after a verify-width append.
        Self.expectSameGathers(imported: row, cold: cold, seed: seed + 10)
        for range in [0 ..< 1, 1 ..< 6] {
            let keys = suffix.keys[0..., range]
            let values = suffix.values[0..., range]
            row.write(keys: keys, values: values)
            cold.write(keys: keys, values: values)
            Self.expectSameGathers(
                imported: row, cold: cold, seed: seed + 20 + UInt64(range.upperBound))
        }
    }
}
