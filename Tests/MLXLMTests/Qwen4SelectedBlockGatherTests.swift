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
                row.gatherV2 = false
                let parent = row.gatherSelectedBlocks(
                    selected, queryOffset: offset, keyTokens: length)
                row.gatherV2 = true
                let fused = row.gatherSelectedBlocks(
                    selected, queryOffset: offset, keyTokens: length)
                #expect(Self.bytes(fused.keys) == Self.bytes(parent.keys))
                #expect(Self.bytes(fused.values) == Self.bytes(parent.values))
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
    /// `PagedJointSelectedGather`: its own load check, then real rows of one
    /// pool: one request's window in its layout, and two to four requests with
    /// page tables, lengths and segments of their own in one launch, against
    /// each row's own gather.
    @Test(arguments: [1 << 20, 64 << 20])
    func jointGatherMatchesEachRowsOwn(segmentSizeBytes: Int) throws {
        PagedJointSelectedGather.resetForTesting()
        #expect(PagedJointSelectedGather.check())
        let kind = CBv2LayerKind(attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 128 << 20, dtype: .bfloat16, maxPrefillChunk: 5_000,
                nominalMaxSequenceLength: 5_000, segmentSizeBytes: segmentSizeBytes))
        var states: [[(any CBv2SequenceKV)?]] = []
        var rows: [PagedSequenceKV] = []
        for (index, length) in [2_052, 4_117, 4_203, 3_001].enumerated() {
            let state = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 0, maxLength: length)
            states.append(state)
            let row = try #require(state[0] as? PagedSequenceKV)
            let kv = (0 ..< 2).map {
                MLXRandom.normal(
                    [2, length, 256], key: MLXRandom.key(UInt64(9_800 + 2 * index + $0))
                )
                .asType(.bfloat16)
            }
            row.write(keys: kv[0], values: kv[1])
            row.gatherV2 = true
            rows.append(row)
        }
        defer { for state in states { backend.release(state) } }
        let group = backend.pool.group(rows[0].groupKey)
        #expect(PagedJointSelectedGather.accepts(group: group))
        for width in [1, 2, 3, 4] {
            let offsets = rows.map { $0.absoluteOffset - width }
            let selected = rows.indices.map {
                Self.selectedBlocks(
                    offset: offsets[$0], width: width, seed: UInt64(9_900 + 10 * $0 + width))
            }
            let alone = rows.indices.map {
                rows[$0].gatherSelectedBlocks(
                    selected[$0], queryOffset: offsets[$0], keyTokens: rows[$0].absoluteOffset)
            }
            for (index, row) in rows.enumerated() {
                let window = PagedJointSelectedGather.$override.withValue(true) {
                    row.gatherSelectedBlocks(
                        selected[index], queryOffset: offsets[index], keyTokens: row.absoluteOffset)
                }
                #expect(window.keys.shape == alone[index].keys.shape)
                #expect(Self.bytes(window.keys) == Self.bytes(alone[index].keys))
                #expect(Self.bytes(window.values) == Self.bytes(alone[index].values))
            }
            for count in 2 ... 4 {
                let joint = PagedJointSelectedGather.gather(
                    group: group,
                    requests: (0 ..< count).map {
                        rows[$0].jointGatherRequest(
                            offset: offsets[$0], keyTokens: rows[$0].absoluteOffset)
                    }, selected: concatenated(Array(selected[0 ..< count]), axis: 1), width: width)
                guard let joint else {  // more segments than one launch binds
                    #expect(segmentSizeBytes < 64 << 20)
                    continue
                }
                for index in 0 ..< count {
                    let range = index * width ..< (index + 1) * width
                    for (half, own) in [alone[index].keys, alone[index].values].enumerated() {
                        let mine = joint[half ..< half + 1, range].squeezed(axis: 0)
                            .transposed(1, 0, 2, 3).reshaped(own.shape)
                        #expect(
                            Self.bytes(contiguous(mine)) == Self.bytes(own),
                            "requests \(count) width \(width) request \(index) half \(half)")
                    }
                }
            }
        }
    }

    /// The second of three requests is refused after the first has reserved: no
    /// slot is written or gathered, and the call itself records the fault that
    /// makes the engine drop the step.
    @Test func refusedRequestFaultsTheWholeJointWrite() throws {
        #expect(PagedJointSelectedGather.check())
        let kind = CBv2LayerKind(attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16)
        for refused in [nil, 0, 1, 2] as [Int?] {
            let backend = try PagedKVBackend(
                layerKinds: [kind],
                config: .init(
                    capacityBytes: 128 << 20, dtype: .bfloat16, maxPrefillChunk: 5_000,
                    nominalMaxSequenceLength: 5_000, segmentSizeBytes: 64 << 20))
            var states: [[(any CBv2SequenceKV)?]] = []
            defer { for state in states { backend.release(state) } }
            var layers: [PagedLayerCache] = []
            var rows: [PagedSequenceKV] = []
            let offsets = [2_052, 4_117, 3_001]
            let width = 2
            for (index, length) in offsets.enumerated() {
                let state = try backend.makeSequenceState(
                    layerKinds: [kind], promptLength: 0, maxLength: length + 8)
                states.append(state)
                let row = try #require(state[0] as? PagedSequenceKV)
                row.gatherV2 = true
                let kv = MLXRandom.normal(
                    [2, length, 256], key: MLXRandom.key(UInt64(9_700 + index))
                )
                .asType(.bfloat16)
                row.write(keys: kv, values: kv)
                let layer = try #require(backend.makeLayerCaches().first)
                layer.setRetainsChunkForBorrowers(false)
                layer.setRows([row])
                layers.append(layer)
                rows.append(row)
            }
            let group = backend.pool.group(rows[0].groupKey)
            eval(group.writeFence)
            let fence = group.writeFence.item(Int32.self)
            let window = offsets.indices.map {
                MLXRandom.normal([1, 2, width, 256], key: MLXRandom.key(UInt64(9_750 + $0)))
                    .asType(.bfloat16)
            }
            let batch = PagedSelectedBlockBatch(capacity: 3 * width)
            let took = PagedJointSelectedGather.$override.withValue(true) {
                PagedJointSelectedGather.$refusedRequest.withValue(refused) {
                    PagedLayerCache.qwen4UpdateAndGatherSelectedBlocks(
                        together: layers, keys: window, values: window,
                        selected: concatenated(
                            offsets.map {
                                Self.selectedBlocks(offset: $0, width: width, seed: nil)
                            },
                            axis: 1), offsets: offsets, into: batch)
                }
            }
            #expect(took)
            #expect(backend.pool.writeValidation.isFaulted == (refused != nil))
            #expect(layers.allSatisfy { $0.qwen4HasWriteFault == (refused != nil) })
            #expect(batch.count == (refused == nil ? 3 * width : 0))
            #expect((group.writeFence.item(Int32.self) == fence) == (refused != nil))
            if refused != nil {
                #expect(throws: (any Error).self) { try backend.pool.writeValidation.check() }
                backend.pool.writeValidation.clearAfterRetirement()
            }
        }
    }

    /// The two halves as views have the bytes, shape and layout of the copies,
    /// also for a kernel that needs row-contiguous input.
    @Test
    func keysAndValuesAsViewsHaveTheCopiesBytes() {
        let rows = MLXRandom.normal([2, 1, 2, 2_051 * 3, 256], key: MLXRandom.key(7))
            .asType(.bfloat16)
        let copied = PagedSelectedBlockGather.keysAndValues(rows, views: false)
        let viewed = PagedSelectedBlockGather.keysAndValues(rows, views: true)
        for (a, b) in [(copied.keys, viewed.keys), (copied.values, viewed.values)] {
            #expect(a.shape == b.shape && a.dtype == b.dtype)
            #expect(Self.bytes(a) == Self.bytes(b))
            #expect(Self.bytes(contiguous(a + a)) == Self.bytes(contiguous(b + b)))
        }
    }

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

    /// Multi-query batched gather (`L = 1, 4`) across single-pass and
    /// multi-pass segmented pools matches per-row `gatherSelectedBlocks`
    /// byte-for-byte.
    @Test(arguments: [1 << 20, 64 << 20])
    func multiQueryBatchGatherMatchesPerRowGather(segmentSizeBytes: Int) throws {
        let headDim = 256
        let kvHeads = 2
        let lengths = [4_117, 4_203]
        let kind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: 8 * kvHeads)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 64 << 20, dtype: .bfloat16, maxPrefillChunk: 5_000,
                nominalMaxSequenceLength: 5_000, segmentSizeBytes: segmentSizeBytes))
        let statesA = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 0, maxLength: lengths[0])
        let statesB = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 0, maxLength: lengths[1])
        defer {
            backend.release(statesA)
            backend.release(statesB)
        }
        let rows = [
            try #require(statesA[0] as? PagedSequenceKV),
            try #require(statesB[0] as? PagedSequenceKV),
        ]
        for (i, row) in rows.enumerated() {
            let count = lengths[i]
            let keys = MLXRandom.normal(
                [kvHeads, count, headDim], key: MLXRandom.key(UInt64(9600 + i * 2))
            ).asType(.bfloat16)
            let values = MLXRandom.normal(
                [kvHeads, count, headDim], key: MLXRandom.key(UInt64(9601 + i * 2))
            ).asType(.bfloat16)
            eval(keys, values)
            row.write(keys: keys, values: values)
        }
        for width in [1, 4] {
            let batch = PagedSelectedBlockBatch(capacity: rows.count * width)
            var expectedKeys: [MLXArray] = []
            var expectedValues: [MLXArray] = []
            var slots: [Int] = []
            for (i, row) in rows.enumerated() {
                let length = row.absoluteOffset
                let offset = length - width
                let selected = Self.selectedBlocks(
                    offset: offset, width: width, seed: UInt64(9700 + i * 10 + width))
                row.gatherV2 = false
                let alone = row.gatherSelectedBlocks(
                    selected, queryOffset: offset, keyTokens: length)
                row.gatherV2 = true
                let reshapedK = alone.keys
                    .reshaped([kvHeads, width, PagedSelectedBlockGather.slotsPerQuery, headDim])
                    .transposed(1, 0, 2, 3)
                let reshapedV = alone.values
                    .reshaped([kvHeads, width, PagedSelectedBlockGather.slotsPerQuery, headDim])
                    .transposed(1, 0, 2, 3)
                expectedKeys.append(reshapedK)
                expectedValues.append(reshapedV)
                #expect(row.canGatherSelectedBlocks(queries: width, into: batch))
                slots.append(
                    row.gatherSelectedBlocks(
                        selected, queryOffset: offset, keyTokens: length, into: batch))
            }
            #expect(slots == [0, width])
            #expect(batch.count == rows.count * width)
            #expect(!rows[0].canGatherSelectedBlocks(queries: 1, into: batch))
            let gathered = try #require(batch.gathered())
            for (i, slot) in slots.enumerated() {
                let range = slot ..< (slot + width)
                #expect(
                    Self.bytes(gathered.keys[range]) == Self.bytes(expectedKeys[i]),
                    "keys row=\(i) width=\(width) seg=\(segmentSizeBytes)")
                #expect(
                    Self.bytes(gathered.values[range]) == Self.bytes(expectedValues[i]),
                    "values row=\(i) width=\(width) seg=\(segmentSizeBytes)")
            }
        }
    }

    /// Incremental segment ref-counts and cached page-table prefix stay
    /// exact across multi-segment appends, rollbacks dropping segments, and
    /// subsequent re-appends.
    @Test
    func segmentRefCountTrackingMatchesFullScanAcrossAppendRollbackAndReappend() throws {
        let headDim = 64
        let kvHeads = 1
        let maxLength = 2_176
        let kind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: 4)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 8 << 20, dtype: .bfloat16, maxPrefillChunk: maxLength,
                nominalMaxSequenceLength: maxLength, segmentSizeBytes: 64 << 10))
        let states = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 0, maxLength: maxLength)
        defer { backend.release(states) }
        let row = try #require(states[0] as? PagedSequenceKV)
        let group = backend.pool.group(row.groupKey)
        row.gatherV2 = true

        func verify(seed: UInt64, label: String) {
            let length = row.absoluteOffset
            let width = length == 2_048 ? 1 : 3
            let offset = length - width
            let selected = Self.selectedBlocks(offset: offset, width: width, seed: seed)
            let indices = Qwen4ExpCompactQSA.tokenIndices(
                selected: selected, offset: offset, keyTokens: length)
            let fullScan = PagedSelectedGather.prepare(group: group, pages: row.table)
            let reference = PagedSelectedGather.gather(
                group: group, plan: fullScan, indices: indices, length: length)
            let fused = row.gatherSelectedBlocks(selected, queryOffset: offset, keyTokens: length)
            #expect(
                row.selectedGatherPlanForTesting.segmentIDs == fullScan.segmentIDs,
                "\(label) segmentIDs")
            #expect(Self.bytes(fused.keys) == Self.bytes(reference.keys), "\(label) keys")
            #expect(Self.bytes(fused.values) == Self.bytes(reference.values), "\(label) values")
        }

        let initial = maxLength
        let k1 = MLXRandom.normal([kvHeads, initial, headDim], key: MLXRandom.key(9800))
            .asType(.bfloat16)
        let v1 = MLXRandom.normal([kvHeads, initial, headDim], key: MLXRandom.key(9801))
            .asType(.bfloat16)
        eval(k1, v1)
        row.write(keys: k1, values: v1)
        verify(seed: 9810, label: "initial")
        let segmentsBeforeRollback = try #require(row.selectedGatherPlanForTesting.segmentIDs)
        #expect(segmentsBeforeRollback.count > 1)

        let original = row.table
        let append = 128
        row.rollback(append)
        verify(seed: 9820, label: "after rollback")
        let remaining = try #require(row.selectedGatherPlanForTesting.segmentIDs)
        #expect(Set(remaining).isStrictSubset(of: Set(segmentsBeforeRollback)))

        // A second row takes the freed full segment before the first row regrows.
        let otherStates = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 0, maxLength: append)
        defer { backend.release(otherStates) }
        let other = try #require(otherStates[0] as? PagedSequenceKV)
        let poison = MLXArray.full([kvHeads, append, headDim], values: MLXArray(42))
            .asType(.bfloat16)
        other.write(keys: poison, values: poison)
        #expect(!Set(original.suffix(8)).isDisjoint(with: other.table))

        // Re-append fresh tokens spanning new pages and segments.
        let k2 = MLXRandom.normal([kvHeads, append, headDim], key: MLXRandom.key(9830))
            .asType(.bfloat16)
        let v2 = MLXRandom.normal([kvHeads, append, headDim], key: MLXRandom.key(9831))
            .asType(.bfloat16)
        eval(k2, v2)
        row.write(keys: k2, values: v2)
        #expect(row.table.count == original.count)
        #expect(row.table != original)
        #expect(Set(row.table).isDisjoint(with: other.table))
        verify(seed: 9840, label: "after reappend")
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
