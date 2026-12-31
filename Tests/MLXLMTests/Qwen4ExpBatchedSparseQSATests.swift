import Foundation
import MLX
import MLXNN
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

    @Test func maxSparseVerifyUsesChipDefaultWithoutBundle() {
        func requested(
            _ raw: String?, model: String = "qwen4_moe", gpu: String = "Apple M5 Max",
            arch: String = "applegpu_g17s"
        ) -> Bool {
            var env = [String: String]()
            env[Batched.verifyKey] = raw
            return Batched.maxVerifyRequested(
                modelType: model, gpu: gpu, architecture: arch, environment: env)
        }
        for raw in ["1", " YES ", "true", "on"] {
            #expect(requested(raw))
            #expect(requested(raw, model: "qwen4_moe_text"))
        }
        #expect(!requested(nil))
        for raw in ["", "0", "false", "no", " OFF ", "01", "2", "invalid"] {
            #expect(!requested(raw))
        }
        #expect(!requested("1", model: "qwen4_moe_other"))
        #expect(!requested("1", model: "qwen4_exp"))
        #expect(!requested("1", arch: "applegpu_g17d"))
        #expect(!requested("1", arch: ""))
        #expect(!requested("1", arch: "unknown"))
        #expect(!requested("1", gpu: "Apple M5 Pro"))
        #expect(!requested("1", gpu: "Apple M5 Ultra", arch: "applegpu_g17d"))
        for width in 2 ... 6 {
            #expect(Batched.batches(width: width, verify: requested("1")))
            #expect(!Batched.batches(width: width, verify: requested("0")))
        }
        #expect(!Batched.batches(width: 7, verify: requested("1")))
        #expect(Batched.batches(width: 1, verify: requested("0")))
    }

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

    /// `DARKBLOOM_QWEN4_SPARSE_BATCH_OPT` `pipe`: batched rows on the
    /// pipelined QK and tile-pos ordered-PV kernels match the unpipelined
    /// one-row kernels bit for bit across GQA, dtype, partitions and widths.
    @Test func pipelinedBatchedRowsKeepOneRowBits() {
        let cases: [(Int, DType, Int, [Int])] = [
            (8, .bfloat16, 32, [1, 2, 3, 4, 5, 6]),
            (8, .bfloat16, 16, [1, 4, 6]),
            (8, .bfloat16, 8, [1, 4, 6]),
            (12, .bfloat16, 32, [1, 2, 3, 4, 5, 6]),
            (8, .float16, 32, [1, 4, 6]),
        ]
        for (gqa, dtype, partitions, widths) in cases {
            for width in widths {
                #expect(
                    Batched.check(
                        gqa: gqa, dtype: dtype, partitions: partitions, width: width,
                        pipelined: true),
                    "gqa \(gqa) \(dtype) partitions \(partitions) width \(width)")
            }
        }
    }

    /// The off path checks exactly the parent kinds and leaves every pipelined
    /// kind unchecked; `all` fills the unpipelined, pipelined and adaptive
    /// partition verdicts, and the wide adaptive grid checks both grids.
    @Test func optimizedPrechecksFillEveryVerdictAndOffLeavesPipelinedUnchecked() {
        try Batched.$architectureOverride.withValue("applegpu_g17d") {
            Batched.resetVerdictsForTesting()
            let base = Batched.preCheck(gqa: 8, dtypes: [.bfloat16], verify: false)
            #expect(base.checked == 1 && base.failed == 0)
            let baseKind = Batched.Kind(
                gqa: 8, dtype: String(describing: DType.bfloat16), partitions: 32)
            #expect(Batched.verdict(baseKind) == true)
            #expect(Batched.pipelinedVerdict(baseKind) == nil)
            let adaptiveKind = Batched.Kind(
                gqa: 8, dtype: String(describing: DType.bfloat16), partitions: 16)
            #expect(Batched.verdict(adaptiveKind) == nil)

            Batched.resetVerdictsForTesting()
            let optimized = Batched.preCheck(
                gqa: 8, dtypes: [.bfloat16], verify: false, optimizations: .all)
            #expect(optimized.failed == 0)
            #expect(optimized.checked == 6)
            for partitions in [32, 16, 8] {
                let kind = Batched.Kind(
                    gqa: 8, dtype: String(describing: DType.bfloat16), partitions: partitions)
                #expect(Batched.verdict(kind) == true, "partitions \(partitions)")
                #expect(Batched.pipelinedVerdict(kind) == true, "pipelined \(partitions)")
            }

            Qwen4ExpBatchedSparseSelect.resetVerdictsForTesting()
            let select = Qwen4ExpBatchedSparseSelect.preCheck(
                dtypes: [.bfloat16], verify: false)
            #expect(select.checked == 4 && select.failed == 0)

            Qwen4ExpWideSelect.resetVerdictsForTesting()
            let wide = Qwen4ExpWideSelect.preCheck(
                dtypes: [.bfloat16], verify: false, adaptiveGrid: true)
            #expect(wide.checked == 4 && wide.failed == 0)
            for bindings in Qwen4ExpBatchedSparseSelect.bindingClasses {
                #expect(Qwen4ExpWideSelect.verified(dtype: .bfloat16, bindings: bindings))
            }
            for queryTokens in 2 ... 6 {
                for subtiles in [1, Qwen4ExpWideSelect.defaultSubtilesPerSimdgroup] {
                    #expect(
                        Qwen4ExpWideSelect.check(
                            dtype: .bfloat16, blocks: [513, 700, 2_049, 4_100],
                            seed: 271 + UInt64(queryTokens), queryTokens: queryTokens,
                            subtilesPerSimdgroup: subtiles),
                        "wide L=\(queryTokens) subtiles \(subtiles)")
                }
            }
        }
    }

    @Test func blockGatherNeedsExactProfile() {
        typealias Gather = Batched.Gather
        let base = [
            Gather.key: "pair", "DARKBLOOM_PREFIX_CACHE": "0", "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
            "DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK": "1", "DARKBLOOM_QWEN4_SPARSE_BATCH_OPT": "all",
            "DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH": "1", "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
        ]
        func choice(_ e: [String: String]) -> PagedSelectedBlockBatch.BlockMode? {
            Gather.requested(e, gpu: "Apple M5 Ultra", arch: "applegpu_g17d")
        }
        #expect(choice(base) == .pair)
        #expect(Gather.requested(base, gpu: "Apple M5 Max", arch: "applegpu_g17s") == nil)
        #expect(Gather.requested(base, gpu: "Apple M5 Ultra", arch: "other") == nil)
        for key in base.keys {
            var e = base
            e[key] = nil
            #expect(choice(e) == nil)
            e[key] = "?"
            #expect(choice(e) == nil)
        }
        var blocks = base
        blocks[Gather.key] = "blocks"
        #expect(choice(blocks) == .blocks)
        var traced = base
        traced[Gather.traceKey] = "1"
        #expect(choice(traced) == .pair)
        traced[Gather.traceKey] = "0"
        #expect(choice(traced) == nil)
        #expect(choice([Gather.traceKey: "1"]) == nil)
        for key in [
            "B3_LONG_TOPK", "B3_ADAPTIVE_TOPK", "B3_GATEUP_REUSE", "QSA_B3_K_FIRST",
            "QSA_BLOCK_BITMAP", "GDN_MULTIROW_DEFERRED", "PLAIN_LONGCTX_STACK",
            "SPARSE_SELECT_WIDE", "MTP_COHORT_ROW_BUDGET", "KERNEL_CHOICE_PINS",
            "HC_FOLD3_WIDTH", "MTP_B3_DRAFT_TILE", "MTP_B3_DRAFT_ARGMAX",
        ] {
            var e = base
            e["DARKBLOOM_QWEN4_" + key] = "0"
            #expect(choice(e) == nil)
        }
    }

    // Directly index the original inputs. No page table, gather or selector
    // helper in the oracle. The appended zero row handles all invalid slots.
    private static func directRows(
        _ source: MLXArray, _ ids: [Int32], offset: Int, width: Int
    ) -> MLXArray {
        let length = offset + width
        var indices = [Int32]()
        for q in 0 ..< width {
            let last = offset + q
            for i in 0 ..< 512 {
                let block = Int(ids[q * 512 + i])
                for j in 0 ..< 4 {
                    let pos = 4 * block + j
                    indices.append(Int32(pos >= 0 && pos <= last ? pos : length))
                }
            }
            for j in 0 ..< 3 {
                let pos = (last + 1) / 4 * 4 + j
                indices.append(Int32(pos <= last ? pos : length))
            }
        }
        let pad = MLXArray.zeros([2, 1, 256], dtype: .bfloat16)
        return concatenated([source, pad], axis: 1).take(MLXArray(indices), axis: 1)
    }

    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"))
    func blockGatherKeepsAllRequestBytes() throws {
        let backend = try PagedKVBackend(
            layerKinds: [Self.kind],
            config: .init(
                capacityBytes: 128 << 20, dtype: .bfloat16, maxPrefillChunk: 16_389,
                nominalMaxSequenceLength: 16_389, segmentSizeBytes: 1 << 20))
        var states = [[CBv2SequenceKV?]]()
        defer { states.forEach { backend.release($0) } }
        let lengths = [2_050, 4_096, 16_389]
        var inputs = [(PagedSequenceKV, MLXArray, MLXArray)]()
        for (i, length) in lengths.enumerated() {
            let state = try backend.makeSequenceState(
                layerKinds: [Self.kind], promptLength: 0, maxLength: length)
            states.append(state)
            let row = try #require(state[0] as? PagedSequenceKV)
            row.gatherV2 = true
            let (k, v) = Self.randomKV([2, length, 256], seed: 83_100 + UInt64(i * 2))
            row.write(keys: k, values: v)
            inputs.append((row, k, v))
            let layout = PagedSelectedGather.prepare(
                group: backend.pool.group(row.groupKey), pages: row.table)
            let passes = PagedSelectedGather.bindingBatches(segmentIDs: layout.segmentIDs)
            if i == 2 { #expect(passes.count > 1) } else { #expect(passes.count == 1) }
        }
        let even = (0 ..< 512).map { Int32(2 * $0) }
        let shifted = Array(even.dropFirst()) + [Int32(1023)]
        var adversarial = (0 ..< 512).map { Int32($0) }
        adversarial[1] = 0
        adversarial[6] = -1
        adversarial[18] = Int32.max
        adversarial[20] = Int32.min
        adversarial[50] = 512
        adversarial.swapAt(79, 211)
        let first = (0 ..< 512).map { Int32(8 * $0) }
        let disjoint = first.map { $0 + 3 }
        let lists = [(adversarial, adversarial), (even, shifted), (first, disjoint)]
        for mode in [PagedSelectedBlockBatch.BlockMode.blocks, .pair] {
            let plan = try #require(
                PagedSelectedBlockBatch.BlockPlan.checked(
                    mode, compare: Qwen4ExpExpertFront.matches))
            for (width, slots) in [(1, 4), (2, 4), (2, 1)] {
                let batch = PagedSelectedBlockBatch(capacity: 3 * width)
                batch.blockPlan = plan
                var expected = [(MLXArray, MLXArray)]()
                for i in inputs.indices {
                    let (row, keys, values) = inputs[i]
                    let offset = lengths[i] - width
                    let ids = lists[i].0 + (width == 1 ? [] : lists[i].1)
                    let selected = MLXArray(ids).reshaped([1, width, 512])
                    let reference = row.gatherSelectedBlocks(
                        selected, queryOffset: offset, keyTokens: lengths[i])
                    let k = Self.directRows(keys, ids, offset: offset, width: width)
                    let v = Self.directRows(values, ids, offset: offset, width: width)
                    #expect(Self.bytes(k) == Self.bytes(reference.keys))
                    #expect(Self.bytes(v) == Self.bytes(reference.values))
                    expected.append((k, v))
                    let slot = row.gatherSelectedBlocks(
                        selected, queryOffset: offset, keyTokens: lengths[i], into: batch,
                        slotsPerThreadgroup: slots)
                    #expect(slot == i * width)
                    #expect(row.absoluteOffset == lengths[i])
                }
                let output = try #require(batch.gathered())
                #expect(batch.blockRequests == (slots == 4 ? 3 : 0))
                #expect(batch.count == 3 * width)
                #expect(output.keys.shape == [3 * width, 2, 2051, 256])
                #expect(output.values.shape == output.keys.shape)
                for i in inputs.indices {
                    for q in 0 ..< width {
                        let slot = i * width + q
                        let range = (q * 2051) ..< ((q + 1) * 2051)
                        #expect(
                            Self.bytes(output.keys[slot]) == Self.bytes(expected[i].0[0..., range]))
                        #expect(
                            Self.bytes(output.values[slot])
                                == Self.bytes(expected[i].1[0..., range]))
                    }
                }
            }
        }
    }

    /// Multi-slot selected-block gather (`slotsPerThreadgroup: 4`): B=2 and
    /// B=4 batches at widths 1, 2 and 4 over lengths that cross segments and
    /// query counts with every mod-4 tail keep the per-row gather's exact
    /// bytes and slot order.
    @Test func multiSlotGatherMatchesPerRowBytes() throws {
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
                row.gatherV2 = true
                let (keys, values) = Self.randomKV(
                    [2, length, 256], seed: 31_100 + UInt64(caseIndex * 10 + index) * 2)
                row.write(keys: keys, values: values)
                rows.append(row)
            }
            let slotsPerQuery = Qwen4ExpCompactQSA.slotsPerQuery
            for width in [1, 2, 4] {
                let batch = PagedSelectedBlockBatch(capacity: lengths.count * width)
                var alone: [(keys: MLXArray, values: MLXArray)] = []
                for (index, row) in rows.enumerated() {
                    let length = lengths[index]
                    let offset = length - width
                    let selected = Qwen4SelectedBlockGatherTests.selectedBlocks(
                        offset: offset, width: width,
                        seed: 31_500 + UInt64(caseIndex * 100 + width * 10 + index))
                    alone.append(
                        row.gatherSelectedBlocks(selected, queryOffset: offset, keyTokens: length))
                    #expect(row.canGatherSelectedBlocks(queries: width, into: batch))
                    let slot = row.gatherSelectedBlocks(
                        selected, queryOffset: offset, keyTokens: length, into: batch,
                        slotsPerThreadgroup: 4)
                    #expect(slot == index * width)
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
                            "multi-slot B=\(lengths.count) L=\(width) row=\(index) col=\(col) keys")
                        #expect(
                            Self.bytes(gathered.values[slot])
                                == Self.bytes(alone[index].values[0..., 0..., colRange, 0...]),
                            "multi-slot B=\(lengths.count) L=\(width) row=\(index) col=\(col) values"
                        )
                    }
                }
            }
        }
    }

    /// End-to-end `Collector` with every optimization part on: batched rows
    /// (B=3/B=4, widths 1/2/4/6, stage A+B and stage A only) on the pipelined
    /// kernels, adaptive partitions, adaptive wide selection and four-slot
    /// gather keep every output bit, cache offset and position advance equal to
    /// the per-row path.
    @Test func optimizedCollectorMatchesPerRowBitsWithEveryPart() throws {
        try Batched.$architectureOverride.withValue("applegpu_g17d") {
            Batched.resetVerdictsForTesting()
            Qwen4ExpBatchedSparseSelect.resetVerdictsForTesting()
            Qwen4ExpWideSelect.resetVerdictsForTesting()
            let qsaCheck = Batched.preCheck(
                gqa: 8, dtypes: [.bfloat16], verify: true, optimizations: .all)
            let selectCheck = Qwen4ExpBatchedSparseSelect.preCheck(
                dtypes: [.bfloat16], verify: true)
            let wideCheck = Qwen4ExpWideSelect.preCheck(
                dtypes: [.bfloat16], verify: true, adaptiveGrid: true)
            #expect(qsaCheck.failed == 0)
            #expect(selectCheck.failed == 0)
            #expect(wideCheck.failed == 0)

            let cases: [(Int, [Int])] = [(3, [1, 2, 3, 4, 5, 6]), (4, [1, 4, 6])]
            for (rows, widths) in cases {
                for width in widths {
                    for selects in [true, false] {
                        try checkOptimizedCollector(
                            rows: rows, width: width, selects: selects)
                    }
                }
            }
        }
    }

    /// One write and one gather for all requests, integers from the host: the
    /// collector's rows keep their one-row bits, with two to four requests.
    @Test func jointKVCollectorMatchesPerRowBits() throws {
        try Batched.$architectureOverride.withValue("applegpu_g17d") {
            Batched.resetVerdictsForTesting()
            Qwen4ExpBatchedSparseSelect.resetVerdictsForTesting()
            Qwen4ExpWideSelect.resetVerdictsForTesting()
            PagedJointSelectedGather.resetForTesting()
            #expect(PagedJointSelectedGather.check())
            for check in [
                Batched.preCheck(gqa: 8, dtypes: [.bfloat16], verify: true, optimizations: .all),
                Qwen4ExpBatchedSparseSelect.preCheck(dtypes: [.bfloat16], verify: true),
                Qwen4ExpWideSelect.preCheck(dtypes: [.bfloat16], verify: true, adaptiveGrid: true),
            ] { #expect(check.failed == 0) }
            try PagedJointSelectedGather.$override.withValue(true) {
                // With CACHE_ATTENTION in the environment nothing would be copied.
                try Qwen4ExpCacheAttention.$override.withValue(false) {
                    try Qwen4ExpHostIndexIntegers.$override.withValue(true) {
                        for (rows, offsets) in [
                            (2, [2_055, 3_102]), (3, [2_100, 3_205, 2_055]),
                            (4, [2_055, 3_103, 2_560, 2_821]),
                        ] {
                            for width in 1 ... 4 {
                                for (flags, segment) in [
                                    (.all, 4), (.pipelined, 64), (.all, 1),
                                ] as [(Qwen4ExpSparseBatchOptimizations.Flags, Int)] {
                                    let before = PagedJointSelectedGather.jointCalls
                                    try checkOptimizedCollector(
                                        rows: rows, width: width, selects: true,
                                        optimizations: flags,
                                        offsets: offsets, jointKV: true, segmentBytes: segment << 20
                                    )
                                    // 1 MB segments hold 256 tokens: more than one launch binds,
                                    // so each request keeps its own gather.
                                    #expect(
                                        PagedJointSelectedGather.jointCalls
                                            == before + (segment > 1 ? 1 : 0))
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// `b3parts16` / `b3parts8`: precheck fills the base 32 verdict and the
    /// requested partition's, B=3 L=1 batched rows keep the per-row bits with
    /// that partition and record its activation, and an unchecked candidate
    /// falls back to the base 32 partitions with no activation counter.
    /// Keys and values read straight from the pages: the same rows with the same
    /// bits as each request alone, and a fence that orders the next write.
    @Test func cacheAttentionCollectorMatchesPerRowBits() throws {
        try Batched.$architectureOverride.withValue("applegpu_g17d") {
            Batched.resetVerdictsForTesting()
            Qwen4ExpBatchedSparseSelect.resetVerdictsForTesting()
            Qwen4ExpWideSelect.resetVerdictsForTesting()
            PagedJointSelectedGather.resetForTesting()
            Qwen4ExpCacheAttention.resetForTesting()
            #expect(PagedJointSelectedGather.check())
            for check in [
                Batched.preCheck(gqa: 8, dtypes: [.bfloat16], verify: true, optimizations: .all),
                Batched.preCheck(
                    gqa: 8, dtypes: [.bfloat16], verify: true, optimizations: .all, depad: true),
                Qwen4ExpBatchedSparseSelect.preCheck(dtypes: [.bfloat16], verify: true),
                Qwen4ExpWideSelect.preCheck(dtypes: [.bfloat16], verify: true, adaptiveGrid: true),
            ] { #expect(check.failed == 0) }
            let kinds = Batched.pipelinedKinds
            #expect(kinds.contains { $0.depad } && kinds.contains { !$0.depad })
            for kind in kinds { #expect(Qwen4ExpCacheAttention.check(kind), "\(kind)") }
            Qwen4ExpAttentionPlaces.resetForTesting()
            for kind in kinds {
                let covered = kind.partitions == 32 && !kind.depad
                #expect(Qwen4ExpAttentionPlaces.check(kind) == covered, "\(kind)")
            }
            try PagedJointSelectedGather.$override.withValue(true) {
                try Qwen4ExpCacheAttention.$override.withValue(true) {
                    for (rows, offsets) in [
                        (2, [2_055, 3_102]), (3, [2_100, 3_205, 2_055]),
                        (4, [2_055, 3_103, 2_560, 2_821]),
                    ] {
                        for width in 1 ... 4 {
                            for (flags, segment) in [
                                (.all, 8), (.pipelined, 64), (.all, 1),
                            ] as [(Qwen4ExpSparseBatchOptimizations.Flags, Int)] {
                                for places in [true, false] {
                                    let taken = Qwen4ExpAttentionPlaces.calls.pages
                                    try Qwen4ExpAttentionPlaces.$override.withValue(places) {
                                        try checkOptimizedCollector(
                                            rows: rows, width: width, selects: true,
                                            optimizations: flags, offsets: offsets, jointKV: true,
                                            segmentBytes: segment << 20)
                                    }
                                    // `.all` may split the values into fewer than 32 parts,
                                    // which keep their kernels; the app runs `pipe`.
                                    let calls = Qwen4ExpAttentionPlaces.calls.pages - taken
                                    #expect(places && segment > 1 ? calls <= 1 : calls == 0)
                                    if flags == .pipelined { #expect(calls == (places ? 1 : 0)) }
                                }
                                let before = Qwen4ExpCacheAttention.calls
                                try checkOptimizedCollector(
                                    rows: rows, width: width, selects: true, optimizations: flags,
                                    offsets: offsets, jointKV: true, segmentBytes: segment << 20)
                                // 1 MB segments hold 256 tokens: more than one launch binds,
                                // so the window keeps the copy.
                                #expect(
                                    Qwen4ExpCacheAttention.calls == before + (segment > 1 ? 1 : 0))
                            }
                        }
                    }
                }
            }
        }
    }

    @Test func b3DecodePartitionOverridesKeepOneRowBitsAndFallBackWhenUnchecked() throws {
        try Batched.$architectureOverride.withValue("applegpu_g17d") {
            Qwen4ExpBatchedSparseSelect.resetVerdictsForTesting()
            let select = Qwen4ExpBatchedSparseSelect.preCheck(
                dtypes: [.bfloat16], verify: false)
            #expect(select.failed == 0)
            for raw in ["b3parts16", "b3parts8"] {
                let flags = Qwen4ExpSparseBatchOptimizations.parse(raw)
                let requested = try #require(flags.decodePartitions)
                Batched.resetVerdictsForTesting()
                let pre = Batched.preCheck(
                    gqa: 8, dtypes: [.bfloat16], verify: false, optimizations: flags)
                #expect(pre.checked == 2 && pre.failed == 0, "\(raw)")
                let baseKind = Batched.Kind(
                    gqa: 8, dtype: String(describing: DType.bfloat16), partitions: 32)
                let kind = Batched.Kind(
                    gqa: 8, dtype: String(describing: DType.bfloat16), partitions: requested)
                #expect(Batched.verdict(baseKind) == true, "\(raw)")
                #expect(Batched.verdict(kind) == true, "\(raw)")
                #expect(Batched.pipelinedVerdict(kind) == nil, "\(raw)")
                for selects in [false, true] {
                    try checkOptimizedCollector(
                        rows: 3, width: 1, selects: selects, optimizations: flags)
                }
            }

            let flags = Qwen4ExpSparseBatchOptimizations.parse("b3parts16")
            Batched.resetVerdictsForTesting()
            let base = Batched.preCheck(gqa: 8, dtypes: [.bfloat16], verify: false)
            #expect(base.checked == 1 && base.failed == 0)
            let unchecked = Batched.Kind(
                gqa: 8, dtype: String(describing: DType.bfloat16), partitions: 16)
            #expect(Batched.verdict(unchecked) == nil)
            for selects in [false, true] {
                try checkOptimizedCollector(
                    rows: 3, width: 1, selects: selects, optimizations: flags)
            }
        }
    }

    /// Run alone on the physical Ultra. A nonexecuted or skipped test provides no parity evidence.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["QSA_JOINT_GPU_PARITY"] == "1"))
    func jointSparseRowsMatchSingleRowsOnUltra() throws {
        let env = Qwen4ExpEnvironment.snapshot
        try #require(env["DARKBLOOM_QWEN4_SPARSE_BATCH_OPT"] == "all")
        try #require(env["DARKBLOOM_QWEN4_QSA_GQA8_DEPAD"] == "1")
        try #require(env["DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"] == "1")
        try #require(env["DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"] == nil)
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
        try #require(Batched.architectureOverride == nil)
        try #require(Batched.enabledOverride == nil)
        try #require(Qwen4ExpQSAGQA8Depad.architectureOverride == nil)
        try #require(Qwen4ExpBatchedSparseSelect.enabledOverride == nil)
        try #require(Qwen4ExpWideSelect.enabledOverride == nil)
        try #require(Qwen4ExpSparseBatchOptimizations.override == nil)
        try #require(Batched.architectureVerified)
        try #require(Batched.pending == nil)

        func resetChecks() {
            Batched.resetVerdictsForTesting()
            Qwen4ExpBatchedSparseSelect.resetVerdictsForTesting()
            Qwen4ExpWideSelect.resetVerdictsForTesting()
            Qwen4ExpSparseBatchOptInvocation.resetForTesting()
        }
        resetChecks()
        defer { resetChecks() }
        var config = Qwen4ExpTextConfiguration()
        config.modelType = "qwen4_moe_text"
        config.hiddenSize = 2_048
        config.attentionHeads = 16
        config.kvHeads = 2
        config.headDim = 256
        let attention = Qwen4ExpAttention(config)
        attention.update(
            parameters: ModuleParameters.unflattened([
                ("q_norm.weight", MLXArray.ones([256], dtype: .bfloat16))
            ]))
        try #require(attention.qNorm.weight.dtype == .bfloat16)
        try #require(attention.maximumBatchRows == Qwen4ExpMultirow.maximumRows)
        try #require(attention.batchedSparseRows && attention.batchedSparseVerify)
        try #require(attention.decodeSelector && attention.selectorV2 && attention.fusedGather)
        try #require(attention.batchedSparseSelect && attention.wideSparseSelect)
        try #require(attention.sparseBatchOptimizations == .all)
        try #require(attention.qsaGQA8Depad)
        try #require(
            Qwen4ExpQSAGQA8Depad.geometryActive(
                gqa: 8, kvHeads: 2, headDim: 256, depad: attention.qsaGQA8Depad))
        try #require(Qwen4ExpQSAGQA8Depad.hPad(gqa: 8, enabled: true) == 8)
        try #require(Qwen4ExpQSAGQA8Depad.warps(gqa: 8, enabled: true) == 1)

        // Six attention kinds (three partition counts, with and without pipeline)
        // plus four narrow and four wide binding classes.
        let preflight = attention.preCheckSparseRows()
        try #require(preflight.checked == 14 && preflight.failed == 0)
        try #require(Qwen4ExpBatchedSparseSelect.verified(dtype: .bfloat16, rows: 3))
        try #require(Qwen4ExpWideSelect.verified(dtype: .bfloat16, bindings: 4))

        // Change only the two sparse optimizations in the paired control.
        var parent = env
        parent.removeValue(forKey: "DARKBLOOM_QWEN4_SPARSE_BATCH_OPT")
        parent.removeValue(forKey: "DARKBLOOM_QWEN4_QSA_GQA8_DEPAD")
        let model = attention.modelType
        let off = Qwen4ExpSparseBatchOptimizations.enabled(modelType: model, environment: parent)
        try #require(off.isEmpty)
        try #require(
            !Qwen4ExpProductionGates.qsaGQA8DepadActive(modelType: model, environment: parent))
        try #require(!Qwen4ExpWideSelect.productionApplies(modelType: model, environment: parent))
        try #require(
            Qwen4ExpProductionGates.sparseVerifyBatchActive(modelType: model, environment: parent))
        let parentCheck = Batched.preCheck(
            gqa: 8, dtypes: [.bfloat16], verify: true, optimizations: off,
            environment: parent, depad: false)
        try #require(parentCheck.checked == 1 && parentCheck.failed == 0)
        for width in [1, 2] {
            let partitions = width == 1 ? 32 : 16
            let kind = Batched.Kind(
                gqa: 8, dtype: String(describing: DType.bfloat16),
                partitions: partitions, depad: true)
            try #require(Batched.verdict(kind) == true)
            try #require(Batched.pipelinedVerdict(kind) == true)
            try #require(Batched.batches(width: width, verify: attention.batchedSparseVerify))
            for offsets in [
                [4_116, 4_117, 4_118], [50_068, 50_069, 50_070],
                [131_071, 131_072, 131_073], [300_175, 300_176, 300_177],
                [4_118, 50_070, 300_177],
            ] {
                try #require(
                    Batched.check(
                        gqa: 8, dtype: .bfloat16, partitions: partitions, rowOffsets: offsets,
                        width: width, pipelined: true, depad: true))
                let control = try checkOptimizedCollector(
                    rows: 3, width: width, selects: attention.batchedSparseSelect,
                    optimizations: off, joint: attention, offsets: offsets)
                let candidate = try checkOptimizedCollector(
                    rows: 3, width: width, selects: attention.batchedSparseSelect,
                    optimizations: attention.sparseBatchOptimizations, joint: attention,
                    offsets: offsets)
                try #require(control.count == 3 * width * 16 * 256 * 2)
                let sameBytes = control == candidate
                try #require(sameBytes)
                print("QSA_JOINT_CHECKED width=\(width) offsets=\(offsets) slots=\(3 * width)")
            }
        }
    }

    /// Recompute the selectors on the same inputs. Use independently selected IDs
    /// from the single-row path to compare every compact K/V slot actually used.
    private func checkSelectedSlots(_ collector: Batched.Collector, reference: [PagedSequenceKV])
        throws
    {
        let width = collector.width
        let entries = collector.entries
        let writes = try entries.map { entry in try #require(entry.pendingWrite) }
        let batch = try #require(collector.batch.gathered())
        let maxBlocks = try #require(writes.map { $0.pooled.dim(1) }.max())
        let grid = Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(
            rows: entries.count, maxBlocks: maxBlocks)
        let wide = Qwen4ExpWideSelect.select(
            indexQueries: writes.map(\.indexQueries), pooled: writes.map(\.pooled),
            maskQOffsets: entries.map(\.offset), subtilesPerSimdgroup: grid)
        let slots = Qwen4ExpCompactQSA.slotsPerQuery
        for (i, entry) in entries.enumerated() {
            let write = writes[i]
            let scores = try #require(
                Qwen4ExpDecodeSelector.scores(
                    queries: write.indexQueries, pooledKeys: write.pooled,
                    maskQOffset: entry.offset, v2: false))
            let ids = try #require(Qwen4ExpDecodeSelector.ascendingTopK(scores, v2: false))
            let columns = (i * width) ..< ((i + 1) * width)
            let active = wide.scores[0, columns, 0 ..< write.pooled.dim(1)]
            let activeBits = active.asArray(Float.self).map(\.bitPattern)
            try #require(activeBits == scores.asArray(Float.self).map(\.bitPattern))
            try #require(wide.selected[0, columns].asArray(Int32.self) == ids.asArray(Int32.self))
            try #require(reference[i].supportsQwen4SelectedBlockGather)
            let compact = reference[i].gatherSelectedBlocks(
                ids.asType(.int32), queryOffset: entry.offset, keyTokens: entry.offset + width)
            for col in 0 ..< width {
                let slot = (i * width + col) ..< (i * width + col + 1)
                let range = (col * slots) ..< ((col + 1) * slots)
                let expectedK = Self.bytes(compact.keys[0..., 0..., range, 0...])
                let expectedV = Self.bytes(compact.values[0..., 0..., range, 0...])
                try #require(Self.bytes(batch.keys[slot]) == expectedK)
                try #require(Self.bytes(batch.values[slot]) == expectedV)
            }
        }
    }

    @discardableResult
    private func checkOptimizedCollector(
        rows: Int, width: Int, selects: Bool,
        optimizations: Qwen4ExpSparseBatchOptimizations.Flags = .all,
        joint: Qwen4ExpAttention? = nil, offsets: [Int]? = nil, jointKV: Bool = false,
        segmentBytes: Int? = nil
    ) throws -> [UInt8] {
        if PagedJointSelectedGather.override == nil {  // not the environment's choice
            return try PagedJointSelectedGather.$override.withValue(jointKV) {
                try checkOptimizedCollector(
                    rows: rows, width: width, selects: selects, optimizations: optimizations,
                    joint: joint, offsets: offsets, jointKV: jointKV)
            }
        }
        let lengths =
            offsets ?? (rows == 3 ? [2_100, 3_205, 2_055] : [2_055, 3_103, 2_560, 2_821])
        let limit = max(4_096, (lengths.max() ?? 0) + width)
        let capacity = max(128 << 20, rows * limit * 2_048 + (64 << 20))
        let segment = segmentBytes ?? (joint == nil ? 1 << 20 : 32 << 20)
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
                        capacityBytes: capacity, dtype: .bfloat16,
                        maxPrefillChunk: 4_096, nominalMaxSequenceLength: limit,
                        segmentSizeBytes: segment)))
            for (index, length) in lengths.enumerated() {
                let state = try pool.backend.makeSequenceState(
                    layerKinds: [Self.kind], promptLength: 0, maxLength: limit)
                pool.states.append(state)
                let row = try #require(state[0] as? PagedSequenceKV)
                row.gatherV2 = true
                let (keys, values) = Self.randomKV(
                    [2, length, 256],
                    seed: 24_000 + UInt64(index) * 2)
                row.write(keys: keys, values: values)
                if joint != nil { try #require(row.absoluteOffset == length) }
                let layer = try #require(pool.backend.makeLayerCaches().first)
                layer.setRetainsChunkForBorrowers(false)
                layer.setRows([row])
                let totalIdx = length + width
                layer.qwen4IndexKeys = MLXRandom.normal(
                    [1, totalIdx, 128],
                    key: MLXRandom.key(25_000 + UInt64(index))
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
        // Each row on its own again, read from the pages (`CACHE_ATTENTION_ALONE`).
        let readsAlone = Qwen4ExpCacheAttention.override == true && joint == nil
        // As today, and written while the blocks are being chosen (`=2`).
        let aloneWays = readsAlone ? [(false, try makePool()), (true, try makePool())] : []
        defer {
            aloneWays.forEach { _, pool in pool.states.forEach { pool.backend.release($0) } }
            perRow.states.forEach { perRow.backend.release($0) }
            batched.states.forEach { batched.backend.release($0) }
        }
        Qwen4ExpSparseBatchOptInvocation.resetForTesting()
        let norm: (MLXArray) -> MLXArray = { $0 }
        let rope: (MLXArray, MLXArray) -> MLXArray = { states, _ in states }
        let pairedOn = joint != nil && optimizations == .all
        let depad = pairedOn && joint?.qsaGQA8Depad == true
        let wide = optimizations.contains(.wideSelect)
        let collector = Batched.Collector(
            rows: rows, width: width, selects: selects, wide: wide,
            optimizations: optimizations, qsaGQA8Depad: depad)
        var referenceRows: [MLXArray] = []
        var placeholders: [MLXArray] = []
        for (index, length) in lengths.enumerated() {
            let seed = UInt64(26_000 + width * 100 + index * 10)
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
            for (early, alone) in aloneWays {
                let before = Qwen4ExpCacheAttention.aloneCalls
                let read = try Qwen4ExpCacheAttention.$aloneOverride.withValue(true) {
                    try Qwen4ExpCacheAttention.$earlyOverride.withValue(early) {
                        try #require(
                            Qwen4ExpCompactQSA.attend(
                                queries: queries, keys: keys, values: values,
                                indexQueries: indexQueries, cache: alone.layers[index],
                                offset: length, indexerHeadDim: 128,
                                indexKeyNorm: norm, applyIndexRope: rope,
                                decodeSelector: true, fusedGather: true,
                                decodeCore: true, decodeQK: true,
                                incrementalDecode: false, compactVerify: true))
                    }
                }
                #expect(
                    Self.bytes(read) == Self.bytes(refOut),
                    "one request, \(length) tokens, \(width) rows, early \(early)")
                // Segments of 1 MB: more than a launch binds, so the copy again.
                #expect(
                    Qwen4ExpCacheAttention.aloneCalls == before + (segment > 1 << 20 ? 1 : 0))
                #expect(alone.rows[index].absoluteOffset == length + width)
            }
            referenceRows.append(refOut.reshaped(1, width, -1))
            let placeholder = try Batched.$pending.withValue(
                Batched.Pending(collector: collector, row: index)
            ) {
                try #require(
                    Qwen4ExpCompactQSA.attend(
                        queries: queries, keys: keys, values: values,
                        indexQueries: indexQueries, cache: batched.layers[index],
                        offset: length, indexerHeadDim: 128,
                        indexKeyNorm: norm, applyIndexRope: rope,
                        decodeSelector: joint?.decodeSelector ?? true,
                        selectorV2: joint?.selectorV2 ?? false, modelType: joint?.modelType ?? "",
                        fusedGather: joint?.fusedGather ?? true,
                        decodeCore: Qwen4ExpDecodePV.coreApplies(
                            joint?.decodeCore ?? false, batchedRow: true),
                        decodeQK: Qwen4ExpDecodePV.coreApplies(
                            joint?.decodeQK ?? false, batchedRow: true),
                        incrementalDecode: joint?.pooledIncrementalDecode ?? false,
                        compactVerify: joint?.compactVerify ?? true,
                        pooledInPlace: joint?.pooledInPlace ?? false,
                        selectorRefresh: joint?.selectorRefresh ?? false,
                        overlayActive: joint?.overlayArmActive ?? false,
                        qsaGQA8Depad: depad)
                ).reshaped(1, width, -1)
            }
            placeholders.append(placeholder)
        }
        #expect(collector.entries.map(\.row) == Array(lengths.indices))
        let beforeBatch = Qwen4ExpBatchedSparseQSAInvocation.snapshot()
        let beforeWide = Qwen4ExpWideSelectInvocation.snapshot()
        let (resolved, whole) = collector.resolve(rows: placeholders, dtype: .bfloat16)
        if joint != nil {
            let observed = Qwen4ExpBatchedSparseQSAInvocation.snapshot()
            try #require(whole != nil)
            try #require(collector.entries.map(\.row) == Array(lengths.indices))
            try #require(collector.entries.map(\.offset) == lengths)
            try #require(observed.batches - beforeBatch.batches == 1)
            try #require(observed.rows - beforeBatch.rows == 3)
            try #require(observed.selections - beforeBatch.selections == 1)
            try #require(Qwen4ExpWideSelectInvocation.snapshot() - beforeWide == (pairedOn ? 1 : 0))
            try #require(collector.batch.count == 3 * width)
            let kind = try #require(collector.kind)
            try #require(kind.gqa == 8 && kind.depad == pairedOn)
            try #require(kind.dtype == String(describing: DType.bfloat16))
            try #require(kind.partitions == (pairedOn && width == 2 ? 16 : 32))
            let counts = Qwen4ExpSparseBatchOptInvocation.snapshot()
            try #require(counts.pipelinedRows == (pairedOn ? 3 * width : 0))
            try #require(counts.gatherSlotRows == (pairedOn ? 3 * width : 0))
            try #require(counts.adaptivePartitionRows == (pairedOn && width == 2 ? 6 : 0))
            try #require(counts.decodePartitionRows == 0)
        }
        let batchedOut = whole ?? concatenated(resolved, axis: 0)
        let expectedOut = concatenated(referenceRows, axis: 0)
        #expect(batchedOut.shape == [rows, width, 16 * 256])
        #expect(
            Self.bytes(batchedOut) == Self.bytes(expectedOut),
            "B=\(rows) L=\(width) selects=\(selects) optimized bit-exact mismatch")
        for index in lengths.indices {
            #expect(
                batched.layers[index].hostPositionOffsets
                    == perRow.layers[index].hostPositionOffsets)
            #expect(
                batched.layers[index].positionOffsets.asArray(Int32.self)
                    == perRow.layers[index].positionOffsets.asArray(Int32.self))
            #expect(
                batched.rows[index].absoluteOffset == perRow.rows[index].absoluteOffset)
        }
        let fenceA = perRow.backend.pool.group(perRow.rows[0].groupKey).writeFence
        let fenceB = batched.backend.pool.group(batched.rows[0].groupKey).writeFence
        if jointKV {  // fewer launches, so fewer steps of the fence
            #expect(fenceB.item(Int32.self) < fenceA.item(Int32.self))
        } else {
            #expect(
                fenceB.item(Int32.self) == fenceA.item(Int32.self),
                "B=\(rows) L=\(width) selects=\(selects) fence")
        }
        if joint != nil {
            try #require(batchedOut.dtype == .bfloat16 && expectedOut.dtype == .bfloat16)
            try #require(batchedOut.shape == [3, width, 16 * 256])
            try #require(expectedOut.shape == batchedOut.shape)
            let matchesSingleRows = Self.bytes(batchedOut) == Self.bytes(expectedOut)
            try #require(matchesSingleRows)
            try #require(fenceB.item(Int32.self) == fenceA.item(Int32.self))
            for i in lengths.indices {
                let rowA = perRow.layers[i]
                let rowB = batched.layers[i]
                try #require(rowB.hostPositionOffsets == rowA.hostPositionOffsets)
                let posA = rowA.positionOffsets.asArray(Int32.self)
                try #require(rowB.positionOffsets.asArray(Int32.self) == posA)
                try #require(!perRow.layers[i].qwen4HasWriteFault)
                try #require(!batched.layers[i].qwen4HasWriteFault)
                try #require(perRow.rows[i].absoluteOffset == lengths[i] + width)
                try #require(batched.rows[i].absoluteOffset == lengths[i] + width)
            }
            try checkSelectedSlots(collector, reference: perRow.rows)
            return Self.bytes(batchedOut)
        }
        let counters = Qwen4ExpSparseBatchOptInvocation.snapshot()
        if optimizations.contains(.pipelined) {
            #expect(counters.pipelinedRows > 0, "pipelined rows B=\(rows) L=\(width)")
        } else {
            #expect(counters.pipelinedRows == 0, "pipelined rows B=\(rows) L=\(width)")
        }
        if optimizations.contains(.gatherSlots), !jointKV {
            #expect(counters.gatherSlotRows > 0, "gather slots B=\(rows) L=\(width)")
        } else {
            #expect(counters.gatherSlotRows == 0, "gather slots B=\(rows) L=\(width)")
        }
        if optimizations.contains(.adaptivePartitions), rows >= 4 || width >= 2 {
            #expect(
                counters.adaptivePartitionRows > 0,
                "adaptive partitions B=\(rows) L=\(width)")
        }
        if let requested = Batched.decodePartitionOverride(
            rows: rows, width: width, base: 32, optimizations: optimizations)
        {
            let candidateKind = Batched.Kind(
                gqa: 8, dtype: String(describing: DType.bfloat16), partitions: requested)
            if Batched.verdict(candidateKind) == true {
                #expect(
                    collector.kind?.partitions == requested,
                    "decode partition override B=\(rows) L=\(width)")
                #expect(
                    counters.decodePartitionRows == rows * width,
                    "decode partition activation B=\(rows) L=\(width)")
            } else {
                #expect(
                    collector.kind?.partitions == 32,
                    "decode partition fallback B=\(rows) L=\(width)")
                #expect(
                    counters.decodePartitionRows == 0,
                    "decode partition fallback B=\(rows) L=\(width)")
            }
        } else {
            #expect(
                counters.decodePartitionRows == 0,
                "no decode partition override B=\(rows) L=\(width)")
        }
        return []
    }
}
