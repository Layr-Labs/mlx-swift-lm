import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `Qwen4ExpBatchedSparseQSA` (`DARKBLOOM_QWEN4_SPARSE_ROWS_BATCH`): exact
/// multirow sparse decode rows gather their selected K/V into one shared
/// destination (`PagedSelectedBlockBatch`) and attend in one batched pair of
/// launches. The batched kernels keep every row's one-row bits; each row's
/// slot holds exactly the bytes of its own gather; and the batch path's
/// `PagedLayerCache` / `PagedSequenceKV` siblings keep the write, position
/// and plan-cache bookkeeping of the per-row path step for step. Rows ==
/// solo through the engine is `Qwen4MultirowEngineTests
/// .testSparseDecodeRowsAttendInOneBatchWithRowsAloneTokens`.
@Suite("Qwen4 batched sparse rows", .serialized)
struct Qwen4ExpBatchedSparseQSATests {
    typealias Batched = Qwen4ExpBatchedSparseQSA

    static func bytes(_ a: MLXArray) -> [UInt8] {
        eval(a)
        return [UInt8](a.asData(access: .copy).data)
    }

    /// The batched score and value kernels against the one-row kernels, bit
    /// for bit: A3B's GQA 8 and Flash-Next's 12, bf16 and fp16, the default
    /// 32 value partitions and 8; one row; and a full eight-row cohort with
    /// every tail residue, a row whose selection is short of 512 blocks
    /// (2,046) and rows from the budget crossover to 130K.
    @Test func batchedKernelsKeepEveryRowsOneRowBits() {
        for (gqa, dtype, partitions) in [
            (8, DType.bfloat16, 32), (8, .float16, 32), (12, .bfloat16, 32), (8, .bfloat16, 8),
        ] {
            #expect(
                Batched.check(gqa: gqa, dtype: dtype, partitions: partitions),
                "gqa \(gqa) \(dtype) partitions \(partitions)")
        }
        #expect(Batched.check(gqa: 8, dtype: .bfloat16, partitions: 32, rowOffsets: [2_051]))
        #expect(
            Batched.check(
                gqa: 8, dtype: .bfloat16, partitions: 32,
                rowOffsets: [2_046, 2_051, 2_052, 2_053, 4_441, 16_389, 65_536, 130_001]))
    }

    /// Multi-column MTP verify windows (`B = 2, 4` x `L = 1, 2, 3, 4` and `L = 6`):
    /// flattened `B * L` `attendRows` matches per-row `Qwen4ExpParallelQSA.attend`
    /// bit for bit in bf16 and fp16.
    @Test func batchedKernelsKeepMultiColumnVerifyBits() {
        let offsetsByBatch: [Int: [Int]] = [
            2: [2_051, 16_389],
            4: [2_051, 4_442, 9_003, 33_000],
        ]
        for batch in [2, 4] {
            let offsets = offsetsByBatch[batch]!
            for width in [1, 2, 3, 4, 6] {
                #expect(
                    Batched.check(
                        gqa: 8, dtype: .bfloat16, partitions: 32, rowOffsets: offsets, width: width),
                    "bf16 B=\(batch) L=\(width)")
            }
        }
        #expect(
            Batched.check(
                gqa: 8, dtype: .float16, partitions: 32, rowOffsets: [2_052, 16_389], width: 4),
            "fp16 B=2 L=4")
    }

    @Test func switchAndModelGate() {
        let key = Batched.environmentKey
        #expect(key == "DARKBLOOM_QWEN4_SPARSE_ROWS_BATCH")
        #expect(Batched.applies(modelType: "qwen4_moe", environment: [:]))
        #expect(Batched.applies(modelType: "qwen4_moe_text", environment: [:]))
        #expect(!Batched.applies(modelType: "qwen4_exp", environment: [:]))
        #expect(!Batched.applies(modelType: "qwen3_5_moe", environment: [key: "1"]))
        #expect(!Batched.applies(modelType: nil, environment: [:]))
        for on in ["1", "true", "yes", "on", " ON "] {
            #expect(Batched.applies(modelType: "qwen4_exp", environment: [key: on]), "\(on)")
        }
        for off in ["0", "false", "no", "off", " OFF "] {
            #expect(!Batched.applies(modelType: "qwen4_moe", environment: [key: off]), "\(off)")
        }
        Batched.$enabledOverride.withValue(false) {
            #expect(!Batched.applies(modelType: "qwen4_moe", environment: [:]))
        }
        Batched.$enabledOverride.withValue(true) {
            #expect(Batched.applies(modelType: "qwen4_moe", environment: [key: "0"]))
            #expect(!Batched.applies(modelType: "qwen4_exp", environment: [:]))
        }
    }

    @Test func verifyBatchingIsOptIn() {
        #expect(!Batched.verifyEnabled(environment: [:]))
        #expect(!Batched.verifyEnabled(environment: [Batched.verifyKey: "0"]))
        #expect(Batched.verifyEnabled(environment: [Batched.verifyKey: "1"]))
        for width in 0 ... 7 {
            #expect(Batched.batches(width: width, verify: false) == (width == 1))
            #expect(Batched.batches(width: width, verify: true) == (1 ... 6).contains(width))
        }
    }

    @Test func otherGPUsKeepThePerRowPath() {
        #expect(Batched.verifiedArchitectures == ["applegpu_g17d", "applegpu_g17s"])
        for (architecture, gpu) in [
            ("applegpu_g17d", "Apple M5 Ultra"), ("applegpu_g17s", "Apple M5 Max"),
        ] {
            #expect(Batched.verified(architecture: architecture, gpu: gpu))
            #expect(!Batched.verified(architecture: architecture, gpu: "Apple M5 Pro"))
            #expect(!Batched.verified(architecture: architecture, gpu: "Apple M4 Max"))
            #expect(!Batched.verified(architecture: architecture, gpu: ""))
            #expect(!Batched.verified(architecture: "applegpu_g99x", gpu: gpu))
            Batched.$architectureOverride.withValue(architecture) {
                #expect(Batched.architectureVerified)
            }
        }
        Batched.$architectureOverride.withValue("applegpu_g99x") {
            #expect(!Batched.architectureVerified)
            let result = Batched.preCheck(gqa: 8, dtypes: [.bfloat16])
            #expect(result.checked == 0 && result.failed == 0)
        }
    }

    @Test func noCollectorKeepsThePerRowPath() {
        let backend = try? PagedKVBackend(
            layerKinds: [Self.kind],
            config: .init(capacityBytes: 8 << 20, dtype: .bfloat16, segmentSizeBytes: 1 << 20))
        if let layer = backend?.makeLayerCaches().first {
            let q = MLXArray.zeros([1, 16, 1, 256], dtype: .bfloat16)
            let kv = MLXArray.zeros([1, 2, 1, 256], dtype: .bfloat16)
            #expect(Batched.deferral(queries: q, keys: kv, values: kv, cache: layer) == nil)
        }
    }

    static let kind = CBv2LayerKind(attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16)

    static func randomKV(_ shape: [Int], seed: UInt64) -> (MLXArray, MLXArray) {
        let keys = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
        let values = MLXRandom.normal(shape, key: MLXRandom.key(seed + 1)).asType(.bfloat16)
        eval(keys, values)
        return (keys, values)
    }

    static func decodeSelection(length: Int, seed: UInt64) -> MLXArray {
        Qwen4SelectedBlockGatherTests.selectedBlocks(offset: length - 1, width: 1, seed: seed)
    }

    /// Rows of different lengths (one over more segments than a pass binds,
    /// one at the budget crossover) gathered into one batch with a spare
    /// slot: each slot holds exactly the bytes of the row's own gather.
    @Test func batchGatherWritesEachRowsOwnGatherIntoItsSlot() throws {
        let lengths = [16_389, 4_441, 2_052]
        let backend = try PagedKVBackend(
            layerKinds: [Self.kind],
            config: .init(
                capacityBytes: 128 << 20, dtype: .bfloat16, maxPrefillChunk: 16_389,
                nominalMaxSequenceLength: 16_389, segmentSizeBytes: 1 << 20))
        var rows: [PagedSequenceKV] = []
        var states: [[CBv2SequenceKV?]] = []
        defer { states.forEach { backend.release($0) } }
        for (index, length) in lengths.enumerated() {
            let state = try backend.makeSequenceState(
                layerKinds: [Self.kind], promptLength: 0, maxLength: length)
            states.append(state)
            let row = try #require(state[0] as? PagedSequenceKV)
            let (keys, values) = Self.randomKV([2, length, 256], seed: 7_100 + UInt64(index) * 2)
            row.write(keys: keys, values: values)
            rows.append(row)
        }
        let batch = PagedSelectedBlockBatch(capacity: lengths.count + 1)
        var alone: [(keys: MLXArray, values: MLXArray)] = []
        for (index, row) in rows.enumerated() {
            let length = lengths[index]
            let selected = Self.decodeSelection(length: length, seed: 7_200 + UInt64(index))
            alone.append(
                row.gatherSelectedBlocks(selected, queryOffset: length - 1, keyTokens: length))
            #expect(row.canGatherSelectedBlocks(into: batch))
            let slot = row.gatherSelectedBlocks(
                selected, queryOffset: length - 1, keyTokens: length, into: batch)
            #expect(slot == index)
        }
        let gathered = try #require(batch.gathered())
        #expect(gathered.keys.shape == [lengths.count, 2, 2051, 256])
        for index in rows.indices {
            let slot = index ..< index + 1
            #expect(
                Self.bytes(gathered.keys[slot]) == Self.bytes(alone[index].keys), "keys \(index)")
            #expect(
                Self.bytes(gathered.values[slot]) == Self.bytes(alone[index].values),
                "values \(index)")
        }
    }

    /// The parent's bookkeeping contract: two identical pools, two rows each,
    /// decoding eight steps through per-row `PagedLayerCache` views (as the
    /// batch scope makes them), one through
    /// `qwen4UpdateAndGatherSelectedBlocks` and one through its batch
    /// sibling. Row 0 and row 1 each cross a page boundary (row 0's new page outside its first segments; the counts are
    /// printed). After every step both keep the same positions (host and
    /// device), cursor, page table and version, selected-gather plan cache
    /// (version and segments), group write fence, and gathered bytes.
    @Test func batchPathKeepsTheRowsPositionsAndPlanCacheStepForStep() throws {
        let lengths = [2_557, 2_093]
        let steps = 8
        struct Pool {
            let backend: PagedKVBackend
            var states: [[CBv2SequenceKV?]] = []
            var rows: [PagedSequenceKV] = []
            var layers: [PagedLayerCache] = []
        }
        func make() throws -> Pool {
            var pool = Pool(
                backend: try PagedKVBackend(
                    layerKinds: [Self.kind],
                    config: .init(
                        capacityBytes: 64 << 20, dtype: .bfloat16, maxPrefillChunk: 4_096,
                        nominalMaxSequenceLength: 4_096, segmentSizeBytes: 1 << 20)))
            for (index, length) in lengths.enumerated() {
                let state = try pool.backend.makeSequenceState(
                    layerKinds: [Self.kind], promptLength: 0, maxLength: 4_096)
                pool.states.append(state)
                let row = try #require(state[0] as? PagedSequenceKV)
                let (keys, values) = Self.randomKV(
                    [2, length, 256], seed: 8_100 + UInt64(index) * 2)
                row.write(keys: keys, values: values)
                let layer = try #require(pool.backend.makeLayerCaches().first)
                layer.setRetainsChunkForBorrowers(false)
                layer.setRows([row])
                pool.rows.append(row)
                pool.layers.append(layer)
            }
            return pool
        }
        let perRow = try make()
        let batched = try make()
        defer {
            perRow.states.forEach { perRow.backend.release($0) }
            batched.states.forEach { batched.backend.release($0) }
        }
        let firstVersions = perRow.rows.map(\.tableVersion)
        let firstSegments = perRow.rows.map {
            PagedSelectedGather.prepare(
                group: perRow.backend.pool.group($0.groupKey), pages: $0.table
            ).segmentIDs.count
        }
        for step in 0 ..< steps {
            let batch = PagedSelectedBlockBatch(capacity: lengths.count)
            var alone: [(keys: MLXArray, values: MLXArray)] = []
            for index in lengths.indices {
                let offset = lengths[index] + step
                let (keys, values) = Self.randomKV(
                    [1, 2, 1, 256], seed: 9_000 + UInt64(step * 10 + index) * 2)
                let selected = Self.decodeSelection(
                    length: offset + 1, seed: 9_500 + UInt64(step * 10 + index)
                ).asType(.int32)
                let a = perRow.layers[index]
                let b = batched.layers[index]
                #expect(a.qwen4CanGatherSelectedBlocks(keys: keys, values: values))
                #expect(b.qwen4CanGatherSelectedBlocks(keys: keys, values: values, into: batch))
                alone.append(
                    a.qwen4UpdateAndGatherSelectedBlocks(
                        keys: keys, values: values, selectedBlocks: selected, queryOffset: offset))
                let slot = b.qwen4UpdateAndGatherSelectedBlocks(
                    keys: keys, values: values, selectedBlocks: selected, queryOffset: offset,
                    into: batch)
                #expect(slot == index)
            }
            let gathered = try #require(batch.gathered())
            for index in lengths.indices {
                let a = perRow.layers[index]
                let b = batched.layers[index]
                let rowA = perRow.rows[index]
                let rowB = batched.rows[index]
                let label = "step \(step) row \(index)"
                let expected = Int32(lengths[index] + step + 1)
                #expect(a.hostPositionOffsets == [expected], "\(label)")
                #expect(b.hostPositionOffsets == a.hostPositionOffsets, "\(label)")
                #expect(
                    b.positionOffsets.asArray(Int32.self) == a.positionOffsets.asArray(Int32.self),
                    "\(label)")
                #expect(rowB.absoluteOffset == rowA.absoluteOffset, "\(label)")
                #expect(rowA.absoluteOffset == Int(expected), "\(label)")
                #expect(rowB.table == rowA.table, "\(label)")
                #expect(rowB.tableVersion == rowA.tableVersion, "\(label)")
                let planA = rowA.selectedGatherPlanForTesting
                let planB = rowB.selectedGatherPlanForTesting
                #expect(planA.version == rowA.tableVersion, "\(label)")
                #expect(planB.version == planA.version, "\(label)")
                #expect(planB.segmentIDs == planA.segmentIDs, "\(label)")
                let slot = index ..< index + 1
                #expect(
                    Self.bytes(gathered.keys[slot]) == Self.bytes(alone[index].keys), "\(label)")
                #expect(
                    Self.bytes(gathered.values[slot]) == Self.bytes(alone[index].values),
                    "\(label)")
            }
            let fenceA = perRow.backend.pool.group(perRow.rows[0].groupKey).writeFence
            let fenceB = batched.backend.pool.group(batched.rows[0].groupKey).writeFence
            #expect(fenceB.item(Int32.self) == fenceA.item(Int32.self), "step \(step) fence")
        }
        // Both rows crossed a page boundary (a new page: a new table version
        // and plan); row 0's new page also lies outside its first segments.
        #expect(perRow.rows[0].tableVersion > firstVersions[0])
        #expect(perRow.rows[1].tableVersion > firstVersions[1])
        print(
            "qwen4 sparse rows bookkeeping: row 0 segments \(firstSegments[0]) -> "
                + "\(perRow.rows[0].selectedGatherPlanForTesting.segmentIDs?.count ?? 0), "
                + "row 1 \(firstSegments[1]) -> "
                + "\(perRow.rows[1].selectedGatherPlanForTesting.segmentIDs?.count ?? 0)")
    }

    /// Multi-column `PagedSelectedBlockBatch` gather (`B = 2, 4` x `L = 1, 2, 3, 4`):
    /// each row's `L` queries land in `L` contiguous slots of the shared batch
    /// destination with byte-identical keys and values to per-row gather.
    @Test func batchGatherMultiColumnMatchesPerRowBytes() throws {
        let batchLengths: [[Int]] = [
            [4_441, 2_052],
            [2_053, 4_100, 2_560, 3_333],
        ]
        for (caseIndex, lengths) in batchLengths.enumerated() {
            let backend = try PagedKVBackend(
                layerKinds: [Self.kind],
                config: .init(
                    capacityBytes: 128 << 20, dtype: .bfloat16, maxPrefillChunk: 4_500,
                    nominalMaxSequenceLength: 4_500, segmentSizeBytes: 1 << 20))
            var rows: [PagedSequenceKV] = []
            var states: [[CBv2SequenceKV?]] = []
            defer { states.forEach { backend.release($0) } }
            for (index, length) in lengths.enumerated() {
                let state = try backend.makeSequenceState(
                    layerKinds: [Self.kind], promptLength: 0, maxLength: length)
                states.append(state)
                let row = try #require(state[0] as? PagedSequenceKV)
                let (keys, values) = Self.randomKV(
                    [2, length, 256], seed: 10_100 + UInt64(caseIndex * 10 + index) * 2)
                row.write(keys: keys, values: values)
                rows.append(row)
            }
            let slotsPerQuery = Qwen4ExpCompactQSA.slotsPerQuery
            for row in rows { row.gatherV2 = true }
            for width in [1, 2, 3, 4] {
                let batch = PagedSelectedBlockBatch(capacity: lengths.count * width)
                var alone: [(keys: MLXArray, values: MLXArray)] = []
                for (index, row) in rows.enumerated() {
                    let length = lengths[index]
                    let offset = length - width
                    let selected = Qwen4SelectedBlockGatherTests.selectedBlocks(
                        offset: offset, width: width,
                        seed: 10_500 + UInt64(caseIndex * 100 + width * 10 + index))
                    alone.append(
                        row.gatherSelectedBlocks(selected, queryOffset: offset, keyTokens: length))
                    #expect(row.canGatherSelectedBlocks(queries: width, into: batch))
                    let baseSlot = row.gatherSelectedBlocks(
                        selected, queryOffset: offset, keyTokens: length, into: batch)
                    #expect(baseSlot == index * width)
                }
                let gathered = try #require(batch.gathered())
                #expect(gathered.keys.shape == [lengths.count * width, 2, slotsPerQuery, 256])
                for index in rows.indices {
                    for col in 0 ..< width {
                        let slot = (index * width + col) ..< (index * width + col + 1)
                        let colRange = (col * slotsPerQuery) ..< ((col + 1) * slotsPerQuery)
                        #expect(
                            Self.bytes(gathered.keys[slot])
                                == Self.bytes(alone[index].keys[0..., 0..., colRange, 0...]),
                            "B=\(lengths.count) L=\(width) row=\(index) col=\(col) keys")
                        #expect(
                            Self.bytes(gathered.values[slot])
                                == Self.bytes(alone[index].values[0..., 0..., colRange, 0...]),
                            "B=\(lengths.count) L=\(width) row=\(index) col=\(col) values")
                    }
                }
            }
        }
    }

    /// End-to-end `Collector` + `Qwen4ExpCompactQSA.attend` exactness for
    /// `B = 2, 4` x `L = 1...6` under both Stage A+B (`selects: true`)
    /// and Stage A alone (`selects: false`): output bits and cache offsets match
    /// per-row execution bit for bit.
    @Test func collectorMultiColumnMatchesPerRowBitExact() throws {
        try checkCollector(mixed: false)
    }

    @Test func mixedCollectorScattersOnlyDeferredRows() throws {
        try checkCollector(mixed: true)
    }

    private func checkCollector(mixed: Bool) throws {
        try Batched.$architectureOverride.withValue("applegpu_g17d") {
            let qsaCheck = Batched.preCheck(gqa: 8, dtypes: [.bfloat16], verify: true)
            let selCheck = Qwen4ExpBatchedSparseSelect.preCheck(dtypes: [.bfloat16], verify: true)
            #expect(qsaCheck.checked == 1 && qsaCheck.failed == 0)
            #expect(selCheck.failed == 0)

            let batchLengths: [[Int]] = [
                [2_100, 3_205],
                [2_055, 3_103, 2_560, 2_821],
            ]
            for (caseIndex, lengths) in batchLengths.enumerated() {
                for width in 1 ... 6 {
                    for selects in [true, false] {
                        struct Pool {
                            let backend: PagedKVBackend
                            var states: [[CBv2SequenceKV?]] = []
                            var rows: [PagedSequenceKV] = []
                            var layers: [PagedLayerCache] = []
                        }
                        func makePool() throws -> Pool {
                            var pool = Pool(
                                backend: try PagedKVBackend(
                                    layerKinds: [Self.kind],
                                    config: .init(
                                        capacityBytes: 128 << 20, dtype: .bfloat16,
                                        maxPrefillChunk: 4_096, nominalMaxSequenceLength: 4_096,
                                        segmentSizeBytes: 1 << 20)))
                            for (index, length) in lengths.enumerated() {
                                let state = try pool.backend.makeSequenceState(
                                    layerKinds: [Self.kind], promptLength: 0, maxLength: 4_096)
                                pool.states.append(state)
                                let row = try #require(state[0] as? PagedSequenceKV)
                                row.gatherV2 = true
                                let (keys, values) = Self.randomKV(
                                    [2, length, 256],
                                    seed: 12_000 + UInt64(caseIndex * 20 + index) * 2)
                                row.write(keys: keys, values: values)
                                let layer = try #require(pool.backend.makeLayerCaches().first)
                                layer.setRetainsChunkForBorrowers(false)
                                layer.setRows([row])
                                let totalIdx = length + width
                                layer.qwen4IndexKeys = MLXRandom.normal(
                                    [1, totalIdx, 128],
                                    key: MLXRandom.key(13_000 + UInt64(caseIndex * 20 + index))
                                ).asType(.bfloat16)
                                layer.qwen4IndexTokenCount = totalIdx
                                layer.qwen4IndexPositionIds = Qwen4ExpGatheredQSA.int32Range(
                                    0, totalIdx
                                ).reshaped([1, totalIdx])
                                pool.rows.append(row)
                                pool.layers.append(layer)
                            }
                            return pool
                        }
                        let perRow = try makePool()
                        let batched = try makePool()
                        defer {
                            perRow.states.forEach { perRow.backend.release($0) }
                            batched.states.forEach { batched.backend.release($0) }
                        }
                        let norm: (MLXArray) -> MLXArray = { $0 }
                        let rope: (MLXArray, MLXArray) -> MLXArray = { states, _ in states }
                        let collector = Batched.Collector(
                            rows: lengths.count, width: width, selects: selects)
                        var referenceRows: [MLXArray] = []
                        var placeholders: [MLXArray] = []
                        for (index, length) in lengths.enumerated() {
                            let seed = UInt64(
                                14_000 + caseIndex * 1_000 + width * 100 + index * 10)
                            let queries = MLXRandom.normal(
                                [1, 16, width, 256], key: MLXRandom.key(seed)
                            ).asType(.bfloat16)
                            let (keys, values) = Self.randomKV([1, 2, width, 256], seed: seed + 1)
                            let indexQueries = MLXRandom.normal(
                                [1, width, 4, 128], key: MLXRandom.key(seed + 3)
                            ).asType(.bfloat16)
                            let refOut = try #require(
                                Qwen4ExpCompactQSA.attend(
                                    queries: queries, keys: keys, values: values,
                                    indexQueries: indexQueries, cache: perRow.layers[index],
                                    offset: length, indexerHeadDim: 128,
                                    indexKeyNorm: norm, applyIndexRope: rope,
                                    decodeSelector: true, fusedGather: true,
                                    decodeCore: false, decodeQK: false,
                                    incrementalDecode: false, compactVerify: true))
                            referenceRows.append(refOut.reshaped(1, width, -1))
                            let ph = try Batched.$pending.withValue(
                                Batched.Pending(collector: collector, row: index)
                            ) {
                                try #require(
                                    Qwen4ExpCompactQSA.attend(
                                        queries: queries, keys: keys, values: values,
                                        indexQueries: indexQueries, cache: batched.layers[index],
                                        offset: length, indexerHeadDim: 128,
                                        indexKeyNorm: norm, applyIndexRope: rope,
                                        decodeSelector: true,
                                        fusedGather: !mixed || index.isMultiple(of: 2),
                                        decodeCore: false, decodeQK: false,
                                        incrementalDecode: false, compactVerify: true)
                                ).reshaped(1, width, -1)
                            }
                            placeholders.append(ph)
                        }
                        #expect(
                            collector.entries.map(\.row)
                                == lengths.indices.filter { !mixed || $0.isMultiple(of: 2) },
                            "B=\(lengths.count) L=\(width) selects=\(selects)")
                        let (resolved, whole) = collector.resolve(
                            rows: placeholders, dtype: .bfloat16)
                        #expect((whole == nil) == mixed)
                        let batchedOut = whole ?? concatenated(resolved, axis: 0)
                        let expectedOut = concatenated(referenceRows, axis: 0)
                        #expect(batchedOut.shape == [lengths.count, width, 16 * 256])
                        #expect(
                            Self.bytes(batchedOut) == Self.bytes(expectedOut),
                            "B=\(lengths.count) L=\(width) selects=\(selects) bit-exact mismatch")
                        for index in lengths.indices {
                            #expect(
                                batched.layers[index].hostPositionOffsets
                                    == perRow.layers[index].hostPositionOffsets)
                            #expect(
                                batched.rows[index].absoluteOffset
                                    == perRow.rows[index].absoluteOffset)
                        }
                    }
                }
            }
        }
    }
}
