import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// TESTAUDIT exactness audit (item 7), DECODE S1-S4 (decode-sel 84997c36).
    /// The lane's suites pin each kernel against its kill-switch-off path at a
    /// few key counts and widths. These add the cases the audit asks for, each
    /// comparing the new path with the switched-off one byte for byte:
    /// - key counts at block and budget edges (2,049 ... 2,054 and 4,095 ...
    ///   4,097), at every width W = 1 ... 6, both query-group sizes and both
    ///   partition counts;
    /// - selections of the newest complete blocks, where each verify row's
    ///   causal edge cuts through the selected tail;
    /// - indexer scores with exact ties (repeated pooled keys), through the
    ///   narrow selector and the four-launch one;
    /// - the fused gather at the edge counts, after rollbacks that land on a
    ///   block edge, on rows whose pages interleave with another row's, and on
    ///   a row restored from the prefix cache.
    @Suite(.serialized)
    struct Qwen4ExpDecodeExactnessAuditTests {
        typealias Support = Qwen4ExpKernelSupport

        static let edgeCounts = [2049, 2050, 2051, 2053, 2054, 4095, 4096, 4097]

        static func bytes(_ a: MLXArray) -> [UInt8] {
            eval(a)
            return [UInt8](a.asData(access: .copy).data)
        }

        /// Per query column: a spread over its complete blocks, or its newest
        /// 512 complete blocks (ascending), the selection a local attention
        /// pattern gives.
        static func selection(offset: Int, width: Int, newest: Bool) -> MLXArray {
            let rows = (0 ..< width).flatMap { column -> [Int32] in
                let complete = (offset + column + 1) / 4
                if newest, complete >= 512 {
                    return (0 ..< 512).map { Int32(complete - 512 + $0) }
                }
                return (0 ..< 512).map { Int32($0 * max(complete, 1) / 512) }
            }
            return MLXArray(rows, [1, width, 512])
        }

        /// S3/S3b: the pipelined value and QK kernels against the original
        /// kernels, byte for byte.
        @Test(arguments: [8, 12])
        func pipelinedCoreAtBlockAndBudgetEdges(_ gqa: Int) throws {
            let slots = Qwen4ExpCompactQSA.slotsPerQuery
            var mismatches = 0
            for count in Self.edgeCounts {
                for width in 1 ... 6 where count - width >= 2048 {
                    let offset = count - width
                    let seed = UInt64(41_000 + 7 * gqa + 11 * width + count % 211)
                    let queries = MLXRandom.normal(
                        [1, 2 * gqa, width, 256], key: MLXRandom.key(seed)
                    ).asType(.bfloat16)
                    let keys = MLXRandom.normal(
                        [1, 2, width * slots, 256], key: MLXRandom.key(seed + 1)
                    ).asType(.bfloat16)
                    let values = MLXRandom.normal(
                        [1, 2, width * slots, 256], key: MLXRandom.key(seed + 2)
                    ).asType(.bfloat16)
                    eval(queries, keys, values)
                    for newest in [false, true] {
                        let blocks = Self.selection(offset: offset, width: width, newest: newest)
                        for partitions in [32, 4] {
                            func attend(core: Bool, qk: Bool) throws -> MLXArray {
                                try #require(
                                    Qwen4ExpNativeSparseGQA.attend(
                                        queries: queries, keys: keys, values: values,
                                        selectedBlocks: blocks, qOffset: offset,
                                        compactLogicalKeyTokens: count,
                                        parallelScores: true, parallelValuePartitions: partitions,
                                        parallelFullKV: false, decodeCore: core, decodeQK: qk))
                            }
                            let original = Self.bytes(try attend(core: false, qk: false))
                            for (core, qk) in [(true, false), (false, true), (true, true)] {
                                if Self.bytes(try attend(core: core, qk: qk)) != original {
                                    mismatches += 1
                                    Issue.record(
                                        "gqa=\(gqa) count=\(count) W=\(width) newest=\(newest) partitions=\(partitions) core=\(core) qk=\(qk)"
                                    )
                                }
                            }
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(mismatches == 0)
        }

        /// S1: the narrow selector against the four-launch selector at the edge
        /// counts, for one decode row and W = 2 ... 6 verify windows, with
        /// random pooled keys and with pooled keys repeated in runs of eight
        /// (exact score ties around the top-512 threshold).
        @Test
        func narrowSelectorAtEdgesAndTies() throws {
            var mismatches = 0
            for count in Self.edgeCounts + [8193] {
                let blocks = count / 4
                for ties in [false, true] {
                    let seed = UInt64(42_000 + count % 307 + (ties ? 1 : 0))
                    var pooled = Support.input([1, blocks, 128], seed: seed + 1)
                    if ties {
                        let runs = (blocks + 7) / 8
                        let base = Support.input([1, runs, 128], seed: seed + 2)
                        pooled = MLX.repeated(base, count: 8, axis: 1)[0..., 0 ..< blocks]
                    }
                    eval(pooled)
                    for width in 1 ... 6 where count - width >= 2048 {
                        let queries = Support.input([1, width, 4, 128], seed: seed + UInt64(width))
                        func select(_ narrow: Bool) -> MLXArray {
                            width == 1
                                ? Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                                    indexQueries: queries, pooledIndexKeys: pooled,
                                    keyTokens: count,
                                    indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512,
                                    decodeSelector: narrow)
                                : Qwen4ExpGatheredQSA.verifySelectedBlocks(
                                    indexQueries: queries, pooledIndexKeys: pooled,
                                    keyTokens: count,
                                    indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512,
                                    ratio: 4,
                                    decodeSelector: narrow)
                        }
                        let narrow = select(true)
                        let original = select(false)
                        if !Support.isEqual(narrow, original) || narrow.dtype != original.dtype {
                            mismatches += 1
                            Issue.record("count=\(count) W=\(width) ties=\(ties)")
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(mismatches == 0)
        }

        /// S2: the fused gather against tokenIndices + gatherSelected at the
        /// edge counts and every width, on the served geometry (two KV heads of
        /// 256) with 1 MB segments.
        @Test
        func fusedGatherAtEdgeCounts() throws {
            for count in Self.edgeCounts {
                try Qwen4SelectedBlockGatherTests().check(
                    headDim: 256, kvHeads: 2, count: count,
                    widths: (1 ... 6).filter { count - $0 >= 2048 },
                    segmentSizeBytes: 1 << 20, seed: 43_000 + UInt64(count))
            }
        }

        /// S2 after an MTP rejection: rollbacks that land exactly on a block
        /// edge (4,101 -> 4,096 and 2,054 -> 2,052) and one that lands one key
        /// past the budget (2,055 -> 2,049).
        @Test
        func fusedGatherAfterRollbacksToBlockEdges() throws {
            for (count, rollback) in [(4101, 5), (2054, 2), (2055, 6)] {
                try Qwen4SelectedBlockGatherTests().check(
                    headDim: 256, kvHeads: 2, count: count,
                    widths: (1 ... 6).filter { count - rollback - $0 >= 2048 },
                    segmentSizeBytes: 1 << 20, rollback: rollback, seed: 44_000 + UInt64(count))
            }
        }

        /// S2 on a row whose pages interleave with another row's in the pool
        /// (both written in 300-token chunks, alternately), as rows that share
        /// a pool after prefix-cache restores and churn hold them.
        @Test
        func fusedGatherOnInterleavedPages() throws {
            let kind = CBv2LayerKind(attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16)
            let count = 4097
            let backend = try PagedKVBackend(
                layerKinds: [kind],
                config: .init(
                    capacityBytes: 128 << 20, dtype: .bfloat16, maxPrefillChunk: count,
                    nominalMaxSequenceLength: count, segmentSizeBytes: 1 << 20))
            let first = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 0, maxLength: count)
            let second = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 0, maxLength: count)
            defer {
                backend.release(first)
                backend.release(second)
            }
            let a = try #require(first[0] as? PagedSequenceKV)
            let b = try #require(second[0] as? PagedSequenceKV)
            let keys = MLXRandom.normal([2, count, 256], key: MLXRandom.key(45_001)).asType(
                .bfloat16)
            let values = MLXRandom.normal([2, count, 256], key: MLXRandom.key(45_002)).asType(
                .bfloat16)
            let other = MLXRandom.normal([2, count, 256], key: MLXRandom.key(45_003)).asType(
                .bfloat16)
            eval(keys, values, other)
            var start = 0
            while start < count {
                let end = min(start + 300, count)
                a.write(keys: keys[0..., start ..< end], values: values[0..., start ..< end])
                b.write(keys: other[0..., start ..< end], values: other[0..., start ..< end])
                start = end
            }
            #expect(a.supportsQwen4SelectedBlockGather)
            for width in 1 ... 6 {
                for newest in [false, true] {
                    let offset = count - width
                    let selected = Self.selection(offset: offset, width: width, newest: newest)
                    let indices = Qwen4ExpCompactQSA.tokenIndices(
                        selected: selected, offset: offset, keyTokens: count)
                    let today = a.gatherSelected(indices)
                    let fused = a.gatherSelectedBlocks(
                        selected, queryOffset: offset, keyTokens: count)
                    #expect(
                        Self.bytes(fused.keys) == Self.bytes(today.keys),
                        "keys W=\(width) newest=\(newest)")
                    #expect(
                        Self.bytes(fused.values) == Self.bytes(today.values),
                        "values W=\(width) newest=\(newest)")
                }
            }
        }

        /// S2 on a row restored from the prefix cache: the first 3,001 tokens
        /// adopted (`makeSequenceState(adopting:)`), the rest written, then
        /// the fused gather against tokenIndices + gatherSelected.
        @Test
        func fusedGatherOnAPrefixRestoredRow() throws {
            let kind = CBv2LayerKind(attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16)
            let count = 4097
            let adopted = 3001
            let backend = try PagedKVBackend(
                layerKinds: [kind],
                config: .init(
                    capacityBytes: 128 << 20, dtype: .bfloat16, maxPrefillChunk: count,
                    nominalMaxSequenceLength: count, segmentSizeBytes: 1 << 20))
            let keys = MLXRandom.normal([2, count, 256], key: MLXRandom.key(46_001)).asType(
                .bfloat16)
            let values = MLXRandom.normal([2, count, 256], key: MLXRandom.key(46_002)).asType(
                .bfloat16)
            eval(keys, values)
            let capability = CBv2PrefixReuseCapability.derive(
                layerKinds: [kind], backend: .pagedFP16)
            let plan = try #require(
                capability.plan(matchedBoundary: adopted, maximumSequenceLength: count))
            let prefix: [(keys: MLXArray, values: MLXArray, offset: Int)?] = [
                (
                    MLX.expandedDimensions(keys[0..., ..<adopted], axis: 0),
                    MLX.expandedDimensions(values[0..., ..<adopted], axis: 0), adopted
                )
            ]
            let states = try backend.makeSequenceState(
                adopting: prefix, plan: plan, layerKinds: [kind], maxLength: count)
            defer { backend.release(states) }
            let row = try #require(states[0] as? PagedSequenceKV)
            #expect(row.absoluteOffset == adopted)
            row.write(keys: keys[0..., adopted...], values: values[0..., adopted...])
            #expect(row.absoluteOffset == count)
            #expect(row.supportsQwen4SelectedBlockGather)
            for width in 1 ... 6 {
                for newest in [false, true] {
                    let offset = count - width
                    let selected = Self.selection(offset: offset, width: width, newest: newest)
                    let indices = Qwen4ExpCompactQSA.tokenIndices(
                        selected: selected, offset: offset, keyTokens: count)
                    let today = row.gatherSelected(indices)
                    let fused = row.gatherSelectedBlocks(
                        selected, queryOffset: offset, keyTokens: count)
                    #expect(
                        Self.bytes(fused.keys) == Self.bytes(today.keys),
                        "keys W=\(width) newest=\(newest)")
                    #expect(
                        Self.bytes(fused.values) == Self.bytes(today.values),
                        "values W=\(width) newest=\(newest)")
                }
            }
        }
    }
}
