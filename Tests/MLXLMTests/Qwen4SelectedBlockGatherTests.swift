import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Tests of `PagedSelectedBlockGather`: the selected K/V rows of a sparse
/// QSA window, with each slot's token computed in the gather from the
/// selected blocks, must be byte-for-byte the rows of today's two steps
/// (`Qwen4ExpCompactQSA.tokenIndices` then `PagedSequenceKV.gatherSelected`):
/// on monolithic and segmented pools, across argument-binding groups, at
/// decode and verify widths, across the budget crossover and after a
/// rollback. The attention then reads identical bytes, so its output bits
/// cannot change.
@Suite("Qwen4 selected-block gather", .serialized)
struct Qwen4SelectedBlockGatherTests {

    /// Chronological selected blocks per query: a spread over the completed
    /// blocks, or (`seed`) a random sorted subset.
    static func selectedBlocks(offset: Int, width: Int, seed: UInt64?) -> MLXArray {
        var rows: [Int32] = []
        for column in 0 ..< width {
            let complete = (offset + column + 1) / 4
            if let seed, complete > 512 {
                let ranks = MLXRandom.uniform(
                    low: Float(0), high: 1, [complete], key: MLXRandom.key(seed + UInt64(column)))
                let chosen = sorted(argSort(ranks)[0 ..< 512]).asType(.int32)
                rows += chosen.asArray(Int32.self)
            } else {
                rows += (0 ..< 512).map { Int32($0 * max(complete, 1) / 512) }
            }
        }
        return MLXArray(rows, [1, width, 512])
    }

    static func bytes(_ a: MLXArray) -> [UInt8] {
        eval(a)
        return [UInt8](a.asData(access: .copy).data)
    }

    /// Writes `count` random tokens into a fresh row and checks, for every
    /// width, the fused gather against tokenIndices + gatherSelected.
    func check(
        headDim: Int, kvHeads: Int, count: Int, widths: [Int], segmentSizeBytes: Int?,
        expectPasses: ((Int) -> Bool)? = nil, rollback: Int = 0, seed: UInt64
    ) throws {
        let kind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: 8 * kvHeads)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 64 << 20, dtype: .bfloat16, maxPrefillChunk: count,
                nominalMaxSequenceLength: count, segmentSizeBytes: segmentSizeBytes))
        let states = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 0, maxLength: count)
        defer { backend.release(states) }
        let row = try #require(states[0] as? PagedSequenceKV)
        let keys = MLXRandom.normal([kvHeads, count, headDim], key: MLXRandom.key(seed))
            .asType(.bfloat16)
        let values = MLXRandom.normal([kvHeads, count, headDim], key: MLXRandom.key(seed + 1))
            .asType(.bfloat16)
        eval(keys, values)
        row.write(keys: keys, values: values)
        if rollback > 0 { row.rollback(rollback) }
        let length = row.absoluteOffset
        if let expectPasses {
            let plan = PagedSelectedGather.prepare(
                group: backend.pool.group(row.groupKey), pages: row.table)
            let passes = PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs).count
            #expect(expectPasses(passes), "binding passes \(passes)")
        }
        #expect(row.supportsQwen4SelectedBlockGather)
        for width in widths {
            for random in [false, true] {
                let offset = length - width
                let selected = Self.selectedBlocks(
                    offset: offset, width: width, seed: random ? seed + 10 : nil)
                let indices = Qwen4ExpCompactQSA.tokenIndices(
                    selected: selected, offset: offset, keyTokens: length)
                let today = row.gatherSelected(indices)
                let fused = row.gatherSelectedBlocks(
                    selected, queryOffset: offset, keyTokens: length)
                #expect(fused.keys.shape == today.keys.shape)
                #expect(fused.values.shape == today.values.shape)
                #expect(
                    Self.bytes(fused.keys) == Self.bytes(today.keys),
                    "keys width=\(width) random=\(random) length=\(length)")
                #expect(
                    Self.bytes(fused.values) == Self.bytes(today.values),
                    "values width=\(width) random=\(random) length=\(length)")
            }
        }
    }

    /// The served geometry (2 KV heads of 256) on 1 MB segments: a 16K row
    /// spans more segments than one pass binds.
    @Test
    func segmentedRowsAcrossBindingGroupsMatchTokenIndices() throws {
        try check(
            headDim: 256, kvHeads: 2, count: 16_389, widths: [1, 2, 5, 6],
            segmentSizeBytes: 1 << 20, expectPasses: { $0 > 1 }, seed: 9100)
    }

    /// One binding pass (large segments), and the same after a rollback that
    /// leaves selected rows past the logical length.
    @Test
    func singlePassAndRollbackMatchTokenIndices() throws {
        try check(
            headDim: 256, kvHeads: 2, count: 4441, widths: [1, 3, 6],
            segmentSizeBytes: 64 << 20, expectPasses: { $0 == 1 }, seed: 9200)
        try check(
            headDim: 256, kvHeads: 2, count: 4441, widths: [1, 6],
            segmentSizeBytes: 1 << 20, rollback: 5, seed: 9300)
    }

    /// Windows right at the budget crossover, where some queries still have
    /// fewer than 512 complete blocks (their unused slots are zero rows).
    @Test
    func budgetCrossoverWindowsMatchTokenIndices() throws {
        for count in [2050, 2052, 2055] {
            try check(
                headDim: 64, kvHeads: 1, count: count, widths: [1, 2, 6],
                segmentSizeBytes: 64 << 10, seed: 9400 + UInt64(count))
        }
    }

    /// A pool without segments (one key slab and one value slab).
    @Test
    func monolithicRowsMatchTokenIndices() throws {
        try check(
            headDim: 64, kvHeads: 1, count: 2600, widths: [1, 4],
            segmentSizeBytes: nil, seed: 9500)
    }

    @Test
    func fusedGatherSwitchAndModelGate() {
        let key = Qwen4ExpCompactQSA.fusedGatherEnvFlag
        #expect(key == "DARKBLOOM_QWEN4_QSA_FUSED_GATHER")
        #expect(Qwen4ExpCompactQSA.fusedGatherEnabled(environment: [:]))
        for off in ["0", "false", "no", "off", " OFF "] {
            #expect(!Qwen4ExpCompactQSA.fusedGatherEnabled(environment: [key: off]), "\(off)")
        }
        #expect(Qwen4ExpCompactQSA.fusedGatherApplies(modelType: "qwen4_moe", enabled: true))
        #expect(!Qwen4ExpCompactQSA.fusedGatherApplies(modelType: "qwen4_moe", enabled: false))
        #expect(!Qwen4ExpCompactQSA.fusedGatherApplies(modelType: "qwen4_exp", enabled: true))
    }
}
