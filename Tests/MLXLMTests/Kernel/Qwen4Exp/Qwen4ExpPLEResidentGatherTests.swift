import Cmlx
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// The GPU row gather of a memory-resident n-gram table
    /// (`Qwen4ExpPLEShardGather`) against the rows of each shard, the
    /// host-ID resident gather and the SSD gather. Every comparison is exact:
    /// all paths dequantize the same packed bytes with the same operation.
    @Suite(.serialized)
    struct Qwen4ExpPLEResidentGatherTests {
        typealias Support = Qwen4ExpKernelSupport
        typealias Mmap = Qwen4ExpPLEMmapTests

        // MARK: Kernel at the checkpoint geometry

        /// 128 shards of random small sizes, 16 head columns of 128 values,
        /// 4-bit group 32. Head 0 spans shards 0-7; head h > 0 starts on the
        /// last row of shard 8h - 1, so it spans 9 shards, as the
        /// Qwen4-35B-A3B table does.
        struct Table {
            let shards: [Embedding]
            let offsets: [Int]
            let ranges: [Range<Int>]
            /// Every row of every shard, dequantized.
            let rows: MLXArray
        }

        static func table(seed: UInt64) -> Table {
            var generator = CBv2SchedSplitMix64(seed: seed)
            let sizes = (0 ..< 128).map { _ in Int.random(in: 3 ... 24, using: &generator) }
            var offsets = [0]
            for size in sizes { offsets.append(offsets[offsets.count - 1] + size) }
            var shards: [Embedding] = []
            var rows: [MLXArray] = []
            for (index, size) in sizes.enumerated() {
                let packed = Support.packed(
                    [size, 128], bits: 4, groupSize: 32, seed: seed &+ UInt64(index))
                shards.append(
                    QuantizedEmbedding(
                        weight: packed.weight, scales: packed.scales, biases: packed.biases,
                        groupSize: 32, bits: 4))
                rows.append(
                    dequantized(
                        packed.weight, scales: packed.scales, biases: packed.biases,
                        groupSize: 32, bits: 4, mode: .affine))
            }
            let bounds = [0] + (1 ..< 16).map { offsets[8 * $0] - 1 } + [offsets[128] - 2]
            let table = concatenated(rows, axis: 0)
            eval(table)
            return Table(
                shards: shards, offsets: offsets,
                ranges: (0 ..< 16).map { bounds[$0] ..< bounds[$0 + 1] }, rows: table)
        }

        /// `rows x columns` ids. Each column lists its range's ends and every
        /// shard boundary inside it first, then random rows of its range.
        static func ids(rows: Int, table: Table, seed: UInt64) -> [[Int]] {
            var generator = CBv2SchedSplitMix64(seed: seed)
            let special = table.ranges.map { range in
                [range.lowerBound, range.upperBound - 1]
                    + table.offsets.filter { range.contains($0) }.flatMap { [$0, $0 - 1] }
                    .filter { range.contains($0) }
            }
            return (0 ..< rows).map { row in
                table.ranges.enumerated().map { column, range in
                    row < special[column].count
                        ? special[column][row] : Int.random(in: range, using: &generator)
                }
            }
        }

        static func expected(_ ids: [[Int]], table: Table) -> MLXArray {
            table.rows[MLXArray(ids.flatMap { $0 }.map { Int32($0) })]
        }

        static func gather(_ table: Table) -> Qwen4ExpPLEShardGather {
            Qwen4ExpPLEShardGather(
                shardOffsets: table.offsets, columnRanges: table.ranges, headEmbedDim: 128)
        }

        static func isAvailable(_ array: MLXArray) -> Bool {
            var available = false
            _ = _mlx_array_is_available(&available, array.ctx)
            return available
        }

        @Test func checkpointHeadsSpanEightOrNineShards() throws {
            var c = Qwen4ExpTextConfiguration()
            c.vocabularySize = 248_320
            c.ngramSize = 3
            c.headsPerNgram = 8
            c.ngramVocabSizeBase = 10_000_000
            c.makeNgramVocabSizeDivisibleBy = 512
            c.splitNgramParts = 128
            c.pleEmbedDim = 2048
            let tables = Qwen4ExpNGramTables(c, pleIndex: 0)
            #expect(tables.paddedVocabSize == 160_003_584)
            #expect(tables.shardSizes.allSatisfy { $0 == 1_250_028 })
            let windows = try #require(Qwen4ExpPLEShardGather(tables: tables).windows)
            #expect(windows.map(\.count) == [8] + Array(repeating: 9, count: 15))
        }

        @Test(arguments: [1, 3, 40])
        func kernelMatchesTheShardRows(rows: Int) throws {
            let table = Self.table(seed: 7100)
            let gather = Self.gather(table)
            let windows = try #require(gather.windows)
            #expect(windows.map(\.count) == [8] + Array(repeating: 9, count: 15))
            let ids = Self.ids(rows: rows, table: table, seed: 7200 + UInt64(rows))
            let gpuIds = MLXArray(ids.flatMap { $0 }.map { Int64($0) }, [rows, 16])
            let actual = try #require(gather.values(gpuIds, shards: table.shards))
            #expect(actual.shape == [rows * 16, 128])
            #expect(actual.dtype == .bfloat16)
            #expect(Support.isEqual(actual, Self.expected(ids, table: table)))
        }

        /// The operands are views of each shard's leading rows, so the kernel
        /// reads rows past the bound view in the shard's own buffer.
        @Test func shardOperandsAreLeadingRowViews() throws {
            let table = Self.table(seed: 7300)
            let shard = try #require(table.shards[5] as? QuantizedEmbedding)
            let weight = try #require(Qwen4ExpPLEShardGather.boundRows(shard.weight))
            let scales = try #require(Qwen4ExpPLEShardGather.boundRows(shard.scales))
            #expect(weight.shape == [1, 16])
            #expect(scales.shape == [2, 4])
            let small = MLXArray.zeros([1, 4], dtype: .bfloat16)
            #expect(Support.isNil(Qwen4ExpPLEShardGather.boundRows(small)))
        }

        /// Ids laid out `[batch, width, columns]` as a strided slice, like
        /// the last `width` positions of a longer history.
        @Test func stridedBatchIdsMatch() throws {
            let table = Self.table(seed: 7400)
            let ids = Self.ids(rows: 8, table: table, seed: 7401)
            let wide = MLXArray(ids.flatMap { $0 }.map { Int64($0) }, [2, 4, 16])
            let window = wide[0..., 1..., 0...]
            let kept = [1, 2, 3, 5, 6, 7].map { ids[$0] }
            let actual = try #require(Self.gather(table).values(window, shards: table.shards))
            #expect(Support.isEqual(actual, Self.expected(kept, table: table)))
        }

        /// A weight update gives the shard a new handle; the next call binds
        /// the new arrays.
        @Test func updatedShardIsBoundAgain() throws {
            let table = Self.table(seed: 7500)
            let gather = Self.gather(table)
            #expect(gather.prepare(shards: table.shards))
            let replacement = Support.packed(
                [table.offsets[6] - table.offsets[5], 128], bits: 4, groupSize: 32, seed: 7501)
            try table.shards[5].update(
                parameters: ModuleParameters.unflattened([
                    "weight": replacement.weight, "scales": replacement.scales,
                    "biases": replacement.biases,
                ]),
                verify: .noUnusedKeys)
            let column = try #require(table.ranges.firstIndex { $0.contains(table.offsets[5]) })
            var row = Self.ids(rows: 1, table: table, seed: 7502)[0]
            row[column] = table.offsets[5]
            let actual = try #require(
                gather.values(
                    MLXArray(row.map { Int64($0) }, [1, 16]), shards: table.shards))
            let fresh = dequantized(
                replacement.weight, scales: replacement.scales, biases: replacement.biases,
                groupSize: 32, bits: 4, mode: .affine)
            #expect(Support.isEqual(actual[column ..< (column + 1)], fresh[0 ..< 1]))
        }

        /// The kernel declines what it cannot serve: a column over more than
        /// 9 shards, unquantized shards, and the CPU device.
        @Test func unsupportedTablesAndDevicesDecline() throws {
            let table = Self.table(seed: 7600)
            let ids = MLXArray(
                Self.ids(rows: 2, table: table, seed: 7601).flatMap { $0 }.map { Int64($0) },
                [2, 16])

            var wide = table.ranges
            wide[3] = table.offsets[20] ..< (table.offsets[30] + 1)
            let tooWide = Qwen4ExpPLEShardGather(
                shardOffsets: table.offsets, columnRanges: wide, headEmbedDim: 128)
            #expect(tooWide.windows == nil)
            #expect(Support.isNil(tooWide.values(ids, shards: table.shards)))

            let dense = (0 ..< 128).map {
                Embedding(
                    embeddingCount: table.offsets[$0 + 1] - table.offsets[$0], dimensions: 128)
                    as Embedding
            }
            let gather = Self.gather(table)
            #expect(!gather.prepare(shards: dense))
            #expect(Support.isNil(gather.values(ids, shards: dense)))

            Device.withDefaultDevice(.cpu) {
                #expect(Support.isNil(Self.gather(table).values(ids, shards: table.shards)))
            }
        }

        // MARK: Resident vs SSD on a synthetic checkpoint

        /// The mmap suite's checkpoint with 8 shards of 11 rows: the 4 head
        /// columns span 2, 3, 3 and 3 shards.
        static func configuration() -> Qwen4ExpTextConfiguration {
            var c = Mmap.configuration()
            c.splitNgramParts = 8
            return c
        }

        static var weightScale: MLXArray { MLXArray([Float(1.5)]).asType(.bfloat16) }

        /// Quantize `module`'s shards and load the checkpoint's packed rows
        /// into them, as the loader does. `prefix` maps a checkpoint key under
        /// `...layers.0.ple.` to `module`'s path.
        static func loadShards(
            _ module: Module, prefix: String, from directory: URL, other: [String: MLXArray]
        ) throws {
            quantize(
                model: module,
                filter: { path, _ -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
                    path.contains("shards.") ? (32, 4, .affine) : nil
                })
            var parameters = other
            let stored = try loadArrays(url: directory.appendingPathComponent("model.safetensors"))
            for (key, value) in stored {
                let local = key.replacingOccurrences(
                    of: "language_model.model.layers.0.ple.", with: "")
                parameters[String(local.dropFirst(prefix.count))] = value
            }
            try module.update(parameters: ModuleParameters.unflattened(parameters), verify: .all)
            eval(module)
        }

        static func residentEmbedding(
            _ c: Qwen4ExpTextConfiguration, from directory: URL, gpuGather: Bool?
        ) throws -> Qwen4ExpNGramEmbedding {
            let embedding = Qwen4ExpNGramEmbedding(
                c, layerIndex: 0, pleIndex: 0, mmap: false, gpuGather: gpuGather)
            try loadShards(
                embedding, prefix: "ple_embedding.", from: directory,
                other: ["ngram_embedding.weight_scale": weightScale])
            return embedding
        }

        static func ssdEmbedding(_ c: Qwen4ExpTextConfiguration) throws -> Qwen4ExpNGramEmbedding {
            let embedding = Qwen4ExpNGramEmbedding(c, layerIndex: 0, pleIndex: 0, mmap: true)
            try embedding.update(
                parameters: ModuleParameters.unflattened([
                    "ngram_embedding.weight_scale": weightScale
                ]),
                verify: .all)
            try embedding.validateExternalResources()
            return embedding
        }

        /// Lazy GPU ids for `batch` rows of `history` tokens, the last
        /// `width` positions of each.
        static func lazyIds(
            batch: Int, history: Int, width: Int, tables: Qwen4ExpNGramTables, seed: UInt64
        ) -> MLXArray {
            var generator = CBv2SchedSplitMix64(seed: seed)
            let tokens = (0 ..< batch * history).map { _ in
                Int64.random(in: 0 ..< 64, using: &generator)
            }
            let lazy = MLXArray(tokens, [batch, history]) + MLXArray(Int64(0))
            return Qwen4ExpNGramIDs.gpuIds(history: lazy, inputWidth: width, tables: tables)
        }

        /// Prefill, decode and verify-window lookups: the GPU gather, the
        /// host-ID resident gather and the SSD gather give the same rows, and
        /// the GPU gather leaves its ids unevaluated (no host sync).
        @Test(arguments: [(1, 9, 7), (2, 3, 1), (3, 6, 4)])
        func residentAndSSDGathersAreBitIdentical(batch: Int, history: Int, width: Int) throws {
            let c = Self.configuration()
            let checkpoint = try Mmap.write(c)
            try Mmap.bound(checkpoint.directory) {
                let ssd = try Self.ssdEmbedding(c)
                let gpu = try Self.residentEmbedding(c, from: checkpoint.directory, gpuGather: true)
                let host = try Self.residentEmbedding(
                    c, from: checkpoint.directory, gpuGather: false)
                #expect(gpu.prepareResidentGather())
                #expect(!host.prepareResidentGather())

                let ids = Self.lazyIds(
                    batch: batch, history: history, width: width, tables: gpu.tables,
                    seed: UInt64(9300 + batch * 100 + width))
                let before = Qwen4ExpPLEResidentGatherInvocation.snapshot()
                let fromGPU = gpu.gather(ids)
                #expect(!Self.isAvailable(ids), "the GPU gather evaluated its ids")
                let fromHost = host.gather(ids)
                let fromSSD = ssd.gather(ids)
                eval(fromGPU, fromHost, fromSSD)
                let after = Qwen4ExpPLEResidentGatherInvocation.snapshot()
                #expect(after.gpu == before.gpu + 1)
                #expect(after.host == before.host + 1)
                #expect(fromGPU.shape == [batch * width, 128])
                #expect(Support.isEqual(fromGPU, fromSSD))
                #expect(Support.isEqual(fromHost, fromSSD))
                #expect(abs(fromGPU).max().item(Float.self) > 0)
                ssd.releaseExternalResources()
            }
        }

        /// `DARKBLOOM_QWEN4_PLE_GPU_GATHER=0`, read when the table is built,
        /// selects the host-ID gather.
        @Test func killSwitchSelectsTheHostGather() throws {
            let flag = Qwen4ExpPLEGPUGather.envFlag
            #expect(Qwen4ExpPLEGPUGather.isEnabled(environment: [:]))
            #expect(Qwen4ExpPLEGPUGather.isEnabled(environment: [flag: "1"]))
            #expect(!Qwen4ExpPLEGPUGather.isEnabled(environment: [flag: "0"]))
            #expect(!Qwen4ExpPLEGPUGather.isEnabled(environment: [flag: " Off "]))
            let c = Self.configuration()
            let checkpoint = try Mmap.write(c)
            try Mmap.bound(checkpoint.directory) {
                let ids = Self.lazyIds(
                    batch: 1, history: 4, width: 2, tables: Qwen4ExpNGramTables(c, pleIndex: 0),
                    seed: 9400)
                let killed = try Support.withEnvironment([flag: "0"]) {
                    try Self.residentEmbedding(c, from: checkpoint.directory, gpuGather: nil)
                }
                #expect(!killed.prepareResidentGather())
                let before = Qwen4ExpPLEResidentGatherInvocation.snapshot()
                let fromHost = killed.gather(ids)
                let after = Qwen4ExpPLEResidentGatherInvocation.snapshot()
                #expect(after.host == before.host + 1)
                #expect(after.gpu == before.gpu)
                let enabled = try Support.withEnvironment([flag: nil]) {
                    try Self.residentEmbedding(c, from: checkpoint.directory, gpuGather: nil)
                }
                #expect(enabled.prepareResidentGather())
                #expect(Support.isEqual(enabled.gather(ids), fromHost))
            }
        }

        /// SSD decode gathers advise their rows' pages before copying, and
        /// `DARKBLOOM_QWEN4_PLE_MADVISE=0` stops it; the rows do not change.
        @Test func ssdGathersAdviseSmallCopies() throws {
            let c = Self.configuration()
            let checkpoint = try Mmap.write(c)
            try Mmap.bound(checkpoint.directory) {
                let ids = [[3, 50, 50, 87]]
                let advised = try Self.ssdEmbedding(c)
                let opened = Qwen4ExpPLEMadvise.snapshot()
                let rows = advised.gather(ids: ids)
                // Rows 3, 50 and 87 sit in 3 shards; each copy advises 3 tensors.
                #expect(Qwen4ExpPLEMadvise.snapshot().willNeedRows == opened.willNeedRows + 9)

                let plain = try Support.withEnvironment([Qwen4ExpPLEMadvise.envFlag: "0"]) {
                    try Self.ssdEmbedding(c)
                }
                let quiet = Qwen4ExpPLEMadvise.snapshot()
                let plainRows = plain.gather(ids: ids)
                #expect(Qwen4ExpPLEMadvise.snapshot() == quiet)
                #expect(Support.isEqual(rows, plainRows))
                advised.releaseExternalResources()
                plain.releaseExternalResources()
            }
        }

        // MARK: PLE layer

        /// A resident layer with the SSD layer's parameters and the
        /// checkpoint's shards.
        static func residentLayer(
            _ c: Qwen4ExpTextConfiguration, like ssd: Qwen4ExpPLELayer, from directory: URL,
            gpuGather: Bool
        ) throws -> Qwen4ExpPLELayer {
            let layer = Qwen4ExpPLELayer(
                c, layerIndex: 0, pleIndex: 0, mmap: false, gpuGather: gpuGather)
            try loadShards(
                layer, prefix: "", from: directory,
                other: Dictionary(uniqueKeysWithValues: ssd.parameters().flattened()))
            layer.prepareResidentGather()
            return layer
        }

        /// One CBv2 step; `registered` is the number of deferred fills the
        /// open scope must collect (the SSD decode slot), or nil for no scope.
        static func step(
            _ layer: Qwen4ExpPLELayer, _ states: [CBv2RecurrentRequestState], hidden: MLXArray,
            ids: MLXArray, registered: Int?, capture keep: Int? = nil
        ) throws -> MLXArray {
            let scope = registered == nil ? nil : CBv2DeferredHostFill.open()
            defer {
                scope?.close()
                scope?.run()
            }
            let transactions = try states.map { try $0.bind() }
            let output = layer.cbv2Forward(
                hidden, inputIds: ids, recurrentState: transactions,
                captureRecurrentWindow: keep != nil)
            if let scope, let registered {
                #expect(scope.registeredCount == registered)
                scope.close()
                scope.run()
            }
            eval([output] + (try transactions.flatMap { try $0.evaluate() }))
            for transaction in transactions {
                if let keep {
                    try transaction.commit(keepPositions: keep)
                } else {
                    try transaction.commit()
                }
            }
            return output
        }

        /// Prefill, decode (with the deferred scope open) and an MTP
        /// capture-verify window through the SSD layer, the resident GPU
        /// layer and the resident host-ID layer: same outputs and committed
        /// state, bit for bit. The legacy `ArraysCache` path agrees too.
        @Test func layerPathsAreBitIdentical() throws {
            let c = Self.configuration()
            let checkpoint = try Mmap.write(c)
            try Mmap.bound(checkpoint.directory) {
                let ssd = try Mmap.layer(c)
                let gpu = try Self.residentLayer(
                    c, like: ssd, from: checkpoint.directory, gpuGather: true)
                let host = try Self.residentLayer(
                    c, like: ssd, from: checkpoint.directory, gpuGather: false)
                let layers = [ssd, gpu, host]
                let spec = c.cbv2RecurrentStateSpec()
                let states = try layers.map { _ in
                    try (0 ..< 2).map { _ in try CBv2RecurrentRequestState(spec: spec) }
                }

                let prompt = MLXArray([Int32(7), 11, 13, 5, 0, 17], [2, 3])
                let promptHidden = Mmap.hidden(width: 3, seed: 9501)
                let token = MLXArray([Int32(19), 23], [2, 1])
                let tokenHidden = Mmap.hidden(width: 1, seed: 9502)
                let window = MLXArray([Int32(23), 29, 31, 37, 41, 43], [2, 3])
                let windowHidden = Mmap.hidden(width: 3, seed: 9503)

                let before = Qwen4ExpPLEResidentGatherInvocation.snapshot()
                var outputs: [[MLXArray]] = []
                for (index, layer) in layers.enumerated() {
                    let slots = index == 0 ? 1 : 0
                    let prefill = try Self.step(
                        layer, states[index], hidden: promptHidden, ids: prompt, registered: nil)
                    let decode = try Self.step(
                        layer, states[index], hidden: tokenHidden, ids: token, registered: slots)
                    let verify = try Self.step(
                        layer, states[index], hidden: windowHidden, ids: window,
                        registered: slots, capture: 2)
                    outputs.append([prefill, decode, verify])
                }
                let after = Qwen4ExpPLEResidentGatherInvocation.snapshot()
                #expect(after.gpu == before.gpu + 3)
                #expect(after.host == before.host + 3)
                for index in 1 ..< layers.count {
                    for (expected, actual) in zip(outputs[0], outputs[index]) {
                        #expect(Support.isEqual(actual, expected), "layer \(index)")
                    }
                    for row in 0 ..< 2 {
                        try Mmap.expectSameState(states[0][row], states[index][row])
                    }
                }

                let legacy = layers.map { layer in
                    let cache = ArraysCache(size: 2)
                    let first = layer(promptHidden, inputIds: prompt, cache: cache)
                    let second = layer(tokenHidden, inputIds: token, cache: cache)
                    eval(first, second)
                    return [first, second]
                }
                for index in 1 ..< layers.count {
                    #expect(Support.isEqual(legacy[index][0], legacy[0][0]))
                    #expect(Support.isEqual(legacy[index][1], legacy[0][1]))
                }
                #expect(Support.isEqual(legacy[0][0], outputs[0][0]))
                ssd.releaseExternalResources()
            }
        }
    }
}
