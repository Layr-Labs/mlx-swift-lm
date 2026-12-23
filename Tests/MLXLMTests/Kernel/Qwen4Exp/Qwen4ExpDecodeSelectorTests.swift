import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of `Qwen4ExpDecodeSelector`, the `qwen4_moe` sparse-QSA block
    /// selector for windows of at most eight query rows. Its two kernels must
    /// reproduce today's four launches exactly:
    /// - the narrow score kernel, every fp32 score bit of the indexer's JIT
    ///   score kernel (`Qwen4ExpNativeIndexer.scores`);
    /// - the ascending top-k, `sorted(topKIndices(scores), axis: -1)
    ///   .asType(.int32)`, ties and masked sentinels included;
    /// - so the decode and verify selectors return the same blocks with the
    ///   switch on and off.
    @Suite(.serialized)
    struct Qwen4ExpDecodeSelectorTests {
        typealias Support = Qwen4ExpKernelSupport

        @Test func gridStrideScoresMatchJIT() throws {
            for blocks in [16_384, 16_385, 131_072, 131_073, 131_104] {
                for dtype in [DType.float16, .bfloat16] {
                    let pooled = Support.input(
                        [1, blocks, 128], dtype: dtype, seed: UInt64(blocks))
                    for heads in [4, 6] {
                        let bank = Support.input([1, 6, heads, 128], dtype: dtype, seed: 703)
                        let queries = heads == 4 ? bank : bank[0..., 0..., 1 ..< 5, 0...]
                        let offset = blocks * 4 - 6
                        let wide = try #require(
                            Qwen4ExpDecodeSelector.scores(
                                queries: queries, pooledKeys: pooled, maskQOffset: offset, v2: true)
                        )
                        let jit = try #require(
                            Qwen4ExpNativeIndexer.scores(
                                queries: queries, pooledKeys: pooled, maskQOffset: offset))
                        let equal = Support.bitPatterns(wide) == Support.bitPatterns(jit)
                        #expect(equal, "blocks=\(blocks) dtype=\(dtype) heads=\(heads)")
                    }
                }
            }
        }

        private static func hostTopK(_ row: [Float]) -> [Int32] {
            let keys = row.map { value -> UInt32 in
                let bits = value == 0 ? UInt32(0) : value.bitPattern
                return bits >> 31 == 1 ? ~bits : bits | 0x8000_0000
            }
            let ranked = row.indices.sorted { a, b in
                keys[a] == keys[b] ? a > b : keys[a] > keys[b]
            }
            return ranked.prefix(512).sorted().map(Int32.init)
        }

        @Test func topKMatchesHostOrderAcrossPartitionsAndRaggedRows() throws {
            let specials: [Float] = [
                Float(bitPattern: 0x7fc0_0001), Float(bitPattern: 0xffc0_0002),
                .infinity, -.infinity, -0.0, 0, 1, 1, 1,
            ]
            for blocks in [513, 8_192, 8_193, 131_073] {
                var ties = [Float](repeating: 1, count: blocks)
                for i in stride(from: 0, to: blocks, by: 331) { ties[i] = 2 }
                let rows = [
                    ties, [Float](repeating: -.infinity, count: blocks),
                    (0 ..< blocks).map { specials[$0 % specials.count] },
                ]
                let scores = MLXArray(rows.flatMap { $0 }, [1, rows.count, blocks])
                let expected = rows.flatMap(Self.hostTopK)
                for _ in 0 ..< 2 {
                    let ids = try #require(Qwen4ExpDecodeSelector.ascendingTopK(scores, v2: true))
                    #expect(ids.asArray(Int32.self) == expected, "blocks=\(blocks)")
                }
            }
            let counts = [513, 8_193, 16_385]
            let result = Qwen4ExpWideSelect.select(
                indexQueries: counts.map { _ in MLXArray.zeros([1, 2, 4, 128], dtype: .bfloat16) },
                pooled: counts.map { MLXArray.zeros([1, $0, 128], dtype: .bfloat16) },
                maskQOffsets: counts.map { 4 * $0 - 2 })
            for (row, count) in counts.enumerated() {
                for col in 0 ..< 2 {
                    let i = 2 * row + col
                    let scores = result.scores[0, i, 0 ..< count].asArray(Float.self)
                    #expect(result.selected[0, i].asArray(Int32.self) == Self.hostTopK(scores))
                }
            }
        }

        @Test
        func appliesToQwen4MoETargetsUnlessSwitchedOff() {
            #expect(Qwen4ExpDecodeSelector.applies(modelType: "qwen4_moe", enabled: true))
            #expect(Qwen4ExpDecodeSelector.applies(modelType: "qwen4_moe_text", enabled: true))
            #expect(!Qwen4ExpDecodeSelector.applies(modelType: "qwen4_moe", enabled: false))
            #expect(!Qwen4ExpDecodeSelector.applies(modelType: "qwen4_exp", enabled: true))
            #expect(!Qwen4ExpDecodeSelector.applies(modelType: "qwen3_5_moe", enabled: true))
            let key = Qwen4ExpDecodeSelector.environmentKey
            #expect(key == "DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR")
            #expect(Qwen4ExpDecodeSelector.enabled(environment: [:]))
            #expect(Qwen4ExpDecodeSelector.enabled(environment: [key: "1"]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!Qwen4ExpDecodeSelector.enabled(environment: [key: off]), "\(off)")
            }
        }

        /// Every score of 1 ... 8 query rows over 513 ... 15,305 pooled
        /// blocks (whole and partial 64-block tiles), with and without masked
        /// columns, contiguous and strided queries, bf16 and fp16.
        @Test
        func narrowScoresKeepTheIndexerKernelBits() throws {
            var mismatches = 0
            for (n, blocks) in [513, 1109, 2061, 15_305].enumerated() {
                for rows in 1 ... 8 {
                    for strided in [false, true] {
                        let seed = UInt64(7100 + 37 * n + 3 * rows + (strided ? 1 : 0))
                        let dtype: DType = rows == 3 ? .float16 : .bfloat16
                        let queries: MLXArray
                        if strided {
                            let wide = Support.input([1, rows, 6, 128], dtype: dtype, seed: seed)
                            queries = wide[0..., 0..., 1 ..< 5, 0...]
                        } else {
                            queries = Support.input([1, rows, 4, 128], dtype: dtype, seed: seed)
                        }
                        let pooled = Support.input([1, blocks, 128], dtype: dtype, seed: seed + 9)
                        // Decode/verify offsets (nothing masked) and an offset
                        // that masks the last blocks of every row.
                        for offset in [4 * blocks + 3 - rows, 4 * blocks - 4 * 40 - rows] {
                            let narrow = try #require(
                                Qwen4ExpDecodeSelector.scores(
                                    queries: queries, pooledKeys: pooled, maskQOffset: offset))
                            let today = try #require(
                                Qwen4ExpNativeIndexer.scores(
                                    queries: queries, pooledKeys: pooled, maskQOffset: offset))
                            #expect(narrow.shape == [1, rows, blocks])
                            if Support.bitPatterns(narrow) != Support.bitPatterns(today) {
                                mismatches += 1
                                Issue.record(
                                    "blocks=\(blocks) rows=\(rows) strided=\(strided) offset=\(offset): max diff \(Support.maxAbsDifference(narrow, today))"
                                )
                            }
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(mismatches == 0)
            #expect(
                Qwen4ExpDecodeSelector.scores(
                    queries: Support.input([1, 9, 4, 128], seed: 7099),
                    pooledKeys: Support.input([1, 600, 128], seed: 7098), maskQOffset: 2400)
                    == nil)
        }

        /// The ascending top-k against today's top-k + sort + cast: random
        /// scores, heavy ties (eight distinct values), signed zeros and the
        /// masked sentinel tail, 1 ... 8 rows, 512 ... 15,305 blocks.
        @Test
        func ascendingTopKIsTheSortedTopK() throws {
            let sentinel = -Float.greatestFiniteMagnitude
            var mismatches = 0
            for (n, blocks) in [512, 513, 1109, 4097, 15_305].enumerated() {
                for rows in [1, 2, 3, 5, 6, 8] {
                    let seed = UInt64(7300 + 31 * n + rows)
                    let random = MLXRandom.normal([1, rows, blocks], key: MLXRandom.key(seed))
                    let ties =
                        MLXRandom.randInt(
                            0 ..< Int32(8), [1, rows, blocks], key: MLXRandom.key(seed + 1)
                        ).asType(.float32) - 4
                    // Signed zeros among random scores: -0 and +0 order the same.
                    let pick = MLXRandom.randInt(
                        0 ..< Int32(3), [1, rows, blocks], key: MLXRandom.key(seed + 2))
                    let zeros = MLX.where(
                        pick .== Int32(0), MLXArray(Float(-0.0)),
                        MLX.where(pick .== Int32(1), MLXArray(Float(0.0)), random))
                    let columns = Qwen4ExpGatheredQSA.int32Range(blocks).reshaped([1, 1, blocks])
                    let masked = MLX.where(
                        columns .>= Int32(blocks - 37), MLXArray(sentinel), random)
                    for (label, scores) in [
                        ("random", random), ("ties", ties), ("zeros", zeros), ("masked", masked),
                    ] {
                        let s = scores.asType(.float32)
                        eval(s)
                        let ascending = try #require(Qwen4ExpDecodeSelector.ascendingTopK(s))
                        let topK = try #require(Qwen4ExpNativeIndexer.topKIndices(s))
                        let today = sorted(topK, axis: -1).asType(.int32)
                        #expect(ascending.dtype == .int32)
                        if !Support.isEqual(ascending, today) {
                            mismatches += 1
                            Issue.record("\(label) blocks=\(blocks) rows=\(rows) differs")
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(mismatches == 0)
            #expect(Qwen4ExpDecodeSelector.ascendingTopK(MLXArray.zeros([1, 1, 511])) == nil)
        }

        /// Partition count schedule and 2-stage multi-TG Top-K bit-exactness
        /// across the 8,192-block boundary through 200K–524K+ context (including
        /// `[0.5, 16)` IEEE-754 exponent-clustered scores, heavy ties, all-equal
        /// rows, signed zeros, and streaming past the 4,096-per-slice reg cache).
        @Test
        func twoStageTopKMatchesCanonicalThroughLongContext() throws {
            #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 512) == 1)
            #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 8_192) == 1)
            #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 8_193) == 5)
            #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 16_384) == 8)
            #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 32_768) == 16)
            #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 50_000) == 25)
            #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 65_536) == 32)
            #expect(Qwen4ExpDecodeSelector.topKPartitions(blocks: 131_073) == 32)

            let sentinel = -Float.greatestFiniteMagnitude
            var mismatches = 0
            for (n, blocks) in [8_192, 8_193, 32_768, 50_000, 131_104].enumerated() {
                let rows = blocks > 65_536 ? 1 : 2
                let seed = UInt64(7900 + 29 * n)
                let random = MLXRandom.normal([1, rows, blocks], key: MLXRandom.key(seed))
                // Clustered positive scores in [0.5, 16.0) where 8-bit top-byte radix collapses.
                let clustered =
                    MLXRandom.uniform(
                        low: Float(0.5), high: Float(16.0), [1, rows, blocks],
                        key: MLXRandom.key(seed + 1))
                let ties =
                    MLXRandom.randInt(
                        0 ..< Int32(4), [1, rows, blocks], key: MLXRandom.key(seed + 2)
                    ).asType(.float32)
                let constant = MLXArray.ones([1, rows, blocks], dtype: .float32)
                let pick = MLXRandom.randInt(
                    0 ..< Int32(3), [1, rows, blocks], key: MLXRandom.key(seed + 3))
                let zeros = MLX.where(
                    pick .== Int32(0), MLXArray(Float(-0.0)),
                    MLX.where(pick .== Int32(1), MLXArray(Float(0.0)), random))
                let columns = Qwen4ExpGatheredQSA.int32Range(blocks).reshaped([1, 1, blocks])
                let masked = MLX.where(
                    columns .>= Int32(blocks - 137), MLXArray(sentinel), clustered)
                for (label, scores) in [
                    ("random", random), ("clustered", clustered), ("ties", ties),
                    ("constant", constant), ("zeros", zeros), ("masked", masked),
                ] {
                    let s = scores.asType(.float32)
                    eval(s)
                    let actual = try #require(Qwen4ExpDecodeSelector.ascendingTopK(s, v2: true))
                    let canonical = try Qwen4ExpKernelSupport.withEnvironment([
                        Qwen4ExpNativeIndexer.compactTopKEnvFlag: "0"
                    ]) { try #require(Qwen4ExpNativeIndexer.topKIndices(s)) }
                    let expected = sorted(canonical, axis: -1).asType(.int32)
                    eval(actual, expected)
                    if !Support.isEqual(actual, expected) {
                        mismatches += 1
                        Issue.record("2-stage \(label) blocks=\(blocks) rows=\(rows) differs")
                    }
                    let flat = actual.asArray(Int32.self)
                    for r in 0 ..< rows {
                        let base = r * Qwen4ExpDecodeSelector.topK
                        for i in 1 ..< Qwen4ExpDecodeSelector.topK {
                            if flat[base + i - 1] >= flat[base + i] {
                                mismatches += 1
                                Issue.record(
                                    "2-stage \(label) blocks=\(blocks) row=\(r) not strictly ascending"
                                )
                                break
                            }
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(mismatches == 0)
        }

        /// Exact `N == 512` boundary and IEEE-754 non-finite (`+inf`, `-inf`,
        /// `NaN`) bit-exactness across both 1-stage (`N <= 8,192`) and 2-stage
        /// (`N > 8,192`) decode Top-K.
        @Test
        func exact512BoundaryAndNonFiniteScoresMatchCanonical() throws {
            // Exact N == 512: every block 0 ..< 512 must be returned ascending
            // regardless of ties, ±0.0, ±inf, or NaN.
            var exact512 = [Float](repeating: 0.0, count: 512)
            for i in 0 ..< 512 {
                switch i % 6 {
                case 0: exact512[i] = -0.0
                case 1: exact512[i] = .infinity
                case 2: exact512[i] = -.infinity
                case 3: exact512[i] = .nan
                case 4: exact512[i] = -Float.greatestFiniteMagnitude
                default: exact512[i] = Float(i) * 0.25 - 40.0
                }
            }
            let s512 = MLXArray(exact512, [1, 1, 512])
            eval(s512)
            let out512 = try #require(Qwen4ExpDecodeSelector.ascendingTopK(s512, v2: true))
            eval(out512)
            #expect(out512.asArray(Int32.self) == (0 ..< Int32(512)).map { $0 })

            // Non-finite (+inf, -inf, NaN) mixed with finite values in both
            // 1-stage (1,024 blocks) and 2-stage (9,000 blocks).
            for blocks in [1_024, 9_000] {
                var row = (0 ..< blocks).map { Float(($0 * 17) % 101) * 0.1 - 5.0 }
                for i in stride(from: 0, to: blocks, by: 23) { row[i] = -.infinity }
                for i in stride(from: 7, to: min(blocks, 7 + 200 * 19), by: 19) {
                    row[i] = .infinity
                }
                for i in stride(from: 11, to: min(blocks, 11 + 150 * 29), by: 29) {
                    row[i] = .nan
                }
                let s = MLXArray(row, [1, 1, blocks])
                eval(s)
                let actual = try #require(Qwen4ExpDecodeSelector.ascendingTopK(s, v2: true))
                let compact = try #require(Qwen4ExpNativeIndexer.topKIndices(s, v2: true))
                let canonical = try Qwen4ExpKernelSupport.withEnvironment([
                    Qwen4ExpNativeIndexer.compactTopKEnvFlag: "0"
                ]) { try #require(Qwen4ExpNativeIndexer.topKIndices(s, v2: true)) }
                eval(actual, compact, canonical)
                let expected = canonical.asArray(UInt32.self).map(Int32.init)
                #expect(actual.asArray(Int32.self) == expected, "blocks=\(blocks) decode")
                #expect(
                    compact.asArray(UInt32.self) == canonical.asArray(UInt32.self),
                    "blocks=\(blocks) prefill compact")
            }
        }

        /// The decode selector (one query row past the budget) returns the
        /// same blocks with the narrow selector on and off.
        @Test
        func decodeSelectedBlocksAreUnchanged() throws {
            for (n, blocks) in [513, 1109, 15_305].enumerated() {
                for tail in [0, 3] {
                    let seed = UInt64(7500 + 11 * n + tail)
                    let keyTokens = 4 * blocks + tail
                    let queries = Support.input([1, 1, 4, 128], seed: seed)
                    let pooled = Support.input([1, blocks, 128], seed: seed + 5)
                    func select(_ on: Bool, v2: Bool = false) -> MLXArray {
                        Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                            indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                            indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512,
                            decodeSelector: on, selectorV2: v2)
                    }
                    let narrow = select(true)
                    let today = select(false)
                    #expect(narrow.dtype == today.dtype)
                    #expect(Support.isEqual(select(true, v2: true), today))
                    #expect(
                        Support.isEqual(narrow, today), "blocks=\(blocks) tail=\(tail)")
                }
            }
        }

        /// Integers from the host: the ramps of several requests side by side,
        /// the budget rule row by row, and blocks read as unsigned.
        @Test
        func hostIndexIntegersAreTheGPUs() {
            typealias Host = Qwen4ExpHostIndexIntegers
            for step in 0 ..< 40 {
                for request in 0 ..< 3 {
                    for length in [1, 2, 3, 16, 17] {
                        let offset = 1_000 * request + 2 * step
                        let today = Qwen4ExpTextPositions.synthesized(
                            offset: offset, length: length)
                        let host = Host.$override.withValue(true) {
                            Qwen4ExpTextPositions.synthesized(offset: offset, length: length)
                        }
                        #expect(host.shape == [1, length] && host.dtype == .int32)
                        #expect(host.asArray(Int32.self) == today.asArray(Int32.self))
                    }
                }
            }
            for rows in 1 ... 6 {
                for keyTokens in 2_040 ... 2_070 {
                    let all = (0 ..< rows).allSatisfy { (keyTokens - rows + $0 + 1) / 4 > 512 }
                    #expect(
                        Host.allPastBudget(keyTokens: keyTokens, rows: rows, ratio: 4, budget: 512)
                            == all)
                }
            }
            let blocks = MLXArray([0, 7, 98_303] as [Int32], [1, 1, 3])
            let unsigned = Host.$override.withValue(true) { Host.unsigned(blocks) }
            #expect(unsigned.dtype == .uint32 && unsigned.asArray(UInt32.self) == [0, 7, 98_303])
        }

        /// The verify selector (2 ... 6 query rows) around the budget
        /// crossover, where some rows still keep `0 ..< 512` and the others
        /// their top-k, and well past it.
        @Test
        func verifySelectedBlocksAreUnchanged() throws {
            for width in 2 ... 6 {
                for keyTokens in [2050, 2052, 2055, 2060, 4437, 61_226] {
                    let blocks = keyTokens / 4
                    guard blocks > 512 else { continue }
                    let seed = UInt64(7700 + 13 * width + keyTokens % 97)
                    let queries = Support.input([1, width, 4, 128], seed: seed)
                    let pooled = Support.input([1, blocks, 128], seed: seed + 3)
                    func select(_ on: Bool, v2: Bool = false) -> MLXArray {
                        Qwen4ExpGatheredQSA.verifySelectedBlocks(
                            indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                            indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512, ratio: 4,
                            decodeSelector: on, selectorV2: v2)
                    }
                    let narrow = select(true)
                    let today = select(false)
                    #expect(narrow.dtype == .int32 && today.dtype == .int32)
                    #expect(Support.isEqual(select(true, v2: true), today))
                    #expect(
                        Support.isEqual(narrow, today), "width=\(width) keyTokens=\(keyTokens)")
                    // The block counts from the host, where every row is past the budget.
                    let host = Qwen4ExpHostIndexIntegers.$override.withValue(true) {
                        select(true, v2: true)
                    }
                    #expect(host.dtype == .int32 && Support.isEqual(host, today))
                }
                Memory.clearCache()
            }
        }
    }
}
