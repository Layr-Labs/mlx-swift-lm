import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `Qwen4ExpWideSelect` (`DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE`, opt-in): the
/// batched sparse rows' selection on the wide score kernel (four SIMD groups
/// per threadgroup, key fragments straight from each row's pooled view) and
/// the 1,024-thread ascending top-k. Each row's scores and 512 blocks are bit
/// for bit its one-row call's: 1 to 8 rows (every binding class), block
/// counts from the 513 at the budget crossover to 32,768 (128K tokens) with
/// every subtile tail, every grid width, tie-heavy rows (all-zero scores,
/// repeated keys, a masked tail), and pooled views that are prefix slices
/// of capacity banks growing between steps. Rows == solo through the engine
/// (a mixed dense / sparse cohort) is `Qwen4MultirowEngineTests
/// .testSparseDecodeRowsWideSelectionKeepRowsAloneTokens`.
///
/// `DARKBLOOM_QWEN4_SELECT_WIDE_BENCH=1` in the test process adds a kernel
/// microbench (Mac A): 4 rows at 8K / 32K / 128K tokens, stage B's kernels
/// vs the wide ones, ABBA rounds with their SE, bits checked every round.
@Suite("Qwen4 wide sparse select", .serialized)
struct Qwen4ExpWideSelectTests {
    typealias Wide = Qwen4ExpWideSelect
    typealias Select = Qwen4ExpBatchedSparseSelect

    @Test func wideSelectionKeepsEveryRowsScoresAndBlocks() {
        let cases: [(DType, [Int])] = [
            (.bfloat16, [513]),
            (.bfloat16, [513, 2_048]),
            (.bfloat16, [2_049, 700, 1_537]),
            (.bfloat16, [513, 2_048, 700, 32_768, 1_537]),
            (.bfloat16, [513, 2_049, 4_100, 700, 32_768, 1_024, 2_047, 513]),
            (.bfloat16, [8_192, 8_191, 8_193, 30_001]),
            (.float16, [1_537, 513, 4_100]),
        ]
        for (index, c) in cases.enumerated() {
            let seed: UInt64 = 900 + UInt64(index) * 13
            let same: Bool = Wide.check(dtype: c.0, blocks: c.1, seed: seed)
            #expect(same, "\(c.0) \(c.1)")
        }
    }

    /// The grid's width (subtiles per SIMD group: one pass of the loop and
    /// several) never changes a bit.
    @Test func gridWidthKeepsTheBits() {
        let blocks: [Int] = [2_049, 9_217, 513, 4_099]
        for perSimdgroup in [1, 2, 3, 4, 8] {
            let same: Bool = Wide.check(
                dtype: .bfloat16, blocks: blocks, seed: 950, subtilesPerSimdgroup: perSimdgroup)
            #expect(same, "\(perSimdgroup) subtiles per SIMD group")
        }
    }

    /// Ties keep today's rule: all-zero queries score every unmasked block 0
    /// (the heads' ReLU sum), keys repeated in runs of 16 tie in groups, and
    /// a mask offset short of the row leaves a tail of sentinel scores.
    @Test func tiesResolveAsToday() {
        let heads = Select.heads
        let width = Select.headDim
        let zeroQueries = MLXArray.zeros([1, 1, heads, width], dtype: .bfloat16)
        let queries = MLXRandom.normal([1, 1, heads, width], key: MLXRandom.key(33))
            .asType(.bfloat16)
        let random = MLXRandom.normal([1, 3_000, width], key: MLXRandom.key(31))
            .asType(.bfloat16)
        let base = MLXRandom.normal([1, 160, 1, width], key: MLXRandom.key(32)).asType(.bfloat16)
        let repeated = broadcast(base, to: [1, 160, 16, width]).reshaped([1, 2_560, width])
        let pairQueries: [MLXArray] = [zeroQueries, queries]
        let pairPooled: [MLXArray] = [random, repeated]
        let pairOffsets: [Int] = [11_999, 10_239]  // 3,000 and 2,560 blocks: 4 N - 1
        let pair: Bool = Wide.check(queries: pairQueries, pooled: pairPooled, offsets: pairOffsets)
        #expect(pair, "all-zero scores and repeated keys")
        let tailQueries: [MLXArray] = [queries]
        let tailPooled: [MLXArray] = [random]
        let tailOffsets: [Int] = [10_399]  // 2,600 blocks unmasked: 400 sentinel scores
        let tail: Bool = Wide.check(queries: tailQueries, pooled: tailPooled, offsets: tailOffsets)
        #expect(tail, "a masked tail of 400 sentinel scores")
        let tripleQueries: [MLXArray] = [zeroQueries, zeroQueries, queries]
        let triplePooled: [MLXArray] = [repeated, random, repeated]
        let tripleOffsets: [Int] = [10_239, 8_002, 10_239]  // row 1: 2,000 of 3,000 blocks unmasked
        let triple: Bool = Wide.check(
            queries: tripleQueries, pooled: triplePooled, offsets: tripleOffsets)
        #expect(triple, "ties in every row of a three-row call")
    }

    /// 2-stage multi-TG wide Top-K across ragged short+long rows (where the
    /// short row has `< 512` elements per slice alongside a 50,000-block row),
    /// including heavy ties and multi-column (`L = 2, 4, 6`) verify windows.
    @Test func wideSelectionTwoStageRaggedAndMultiColumnKeepTheBits() {
        let heads = Select.heads
        let width = Select.headDim
        // Ragged 2-stage with short row (513 blocks -> slice_count <= 512) beside 50K blocks.
        #expect(
            Wide.check(dtype: .bfloat16, blocks: [513, 50_000], seed: 970),
            "ragged 513 + 50,000")
        #expect(
            Wide.check(dtype: .bfloat16, blocks: [513, 8_192, 8_193, 50_000], seed: 971),
            "ragged across 8,192 threshold")
        // Multi-column verify windows across both 1-stage and 2-stage.
        for queryTokens in [2, 4, 6] {
            #expect(
                Wide.check(
                    dtype: .bfloat16, blocks: [513, 9_217, 2_049, 16_385],
                    seed: 980 + UInt64(queryTokens), queryTokens: queryTokens),
                "bf16 L=\(queryTokens)")
        }
        #expect(
            Wide.check(
                dtype: .float16, blocks: [700, 12_001], seed: 990, queryTokens: 4),
            "fp16 L=4")
        // Tie-heavy 2-stage ragged rows (all-zero queries -> all scores == 0.0).
        let zeroQueries = MLXArray.zeros([1, 1, heads, width], dtype: .bfloat16)
        let shortPooled = MLXRandom.normal([1, 513, width], key: MLXRandom.key(991))
            .asType(.bfloat16)
        let longPooled = MLXRandom.normal([1, 16_385, width], key: MLXRandom.key(992))
            .asType(.bfloat16)
        #expect(
            Wide.check(
                queries: [zeroQueries, zeroQueries], pooled: [shortPooled, longPooled],
                offsets: [513 * 4 - 1, 16_385 * 4 - 1]),
            "2-stage ragged all-zero ties")
    }

    /// Three rows decoding 21 steps; row 0's pooled bank (`Qwen4ExpPooledIndex
    /// .extend`, as decode extends it) grows from its 2,048-block allocation
    /// to a larger one mid-test. Every step, every row's wide scores and
    /// blocks equal its one-row selection over its current logical view.
    @Test func capacityViewsKeepTheirSelection() throws {
        let ratio = 4
        let tokens: [Int] = [8_200, 2_403, 6_001]
        var raw: [MLXArray] = []
        var positions: [MLXArray] = []
        for (row, count) in tokens.enumerated() {
            raw.append(
                MLXRandom.normal(
                    [1, count, Select.headDim], key: MLXRandom.key(1_700 + UInt64(row))
                )
                .asType(.bfloat16))
            positions.append(Qwen4ExpGatheredQSA.int32Range(0, count).reshaped([1, count]))
        }
        let norm: (MLXArray) -> MLXArray = { $0 }
        let rope: (MLXArray, MLXArray) -> MLXArray = { states, _ in states }
        var banks: [(keys: MLXArray?, blocks: Int)] = Array(repeating: (nil, 0), count: 3)
        var capacities: [Int] = []
        for step in 0 ..< 21 {
            let row1: Int = tokens[1] - 20 + step
            let lengths: [Int] = [8_180 + step, row1, tokens[2]]
            var pooled: [MLXArray] = []
            var queries: [MLXArray] = []
            for row in 0 ..< 3 {
                let length = lengths[row]
                banks[row] = Qwen4ExpPooledIndex.extend(
                    stored: banks[row].keys, storedBlocks: banks[row].blocks,
                    indexKeys: raw[row][0..., 0 ..< length, 0...],
                    indexPositionIds: positions[row][0..., 0 ..< length],
                    compressRatio: ratio, indexKeyNorm: norm, applyIndexRope: rope)
                pooled.append(
                    try #require(
                        Qwen4ExpPooledIndex.logicalKeys(banks[row].keys, blocks: banks[row].blocks))
                )
                queries.append(
                    MLXRandom.normal(
                        [1, 1, Select.heads, Select.headDim],
                        key: MLXRandom.key(1_800 + UInt64(step * 3 + row))
                    ).asType(.bfloat16))
            }
            let bank: MLXArray = try #require(banks[0].keys)
            capacities.append(bank.dim(1))
            let offsets: [Int] = lengths.map { (length: Int) -> Int in length - 1 }
            let same: Bool = Wide.check(queries: queries, pooled: pooled, offsets: offsets)
            #expect(same, "step \(step)")
        }
        let first: Int = capacities.first ?? 0
        let last: Int = capacities.last ?? 0
        #expect(first == 2_048)
        #expect(last > 2_048)
    }

    /// Stage B's select takes the wide kernels only where `wide` is set and
    /// the kind is verified; either way the same scores and blocks.
    @Test func stageBTakesTheWideKernelsOnlyWhenVerified() throws {
        Wide.resetVerdictsForTesting()
        defer { Wide.resetVerdictsForTesting() }
        let counts: [Int] = [2_049, 700, 9_217]
        var queries: [MLXArray] = []
        var pooled: [MLXArray] = []
        for (row, count) in counts.enumerated() {
            queries.append(
                MLXRandom.normal(
                    [1, 1, Select.heads, Select.headDim], key: MLXRandom.key(2_000 + UInt64(row))
                ).asType(.bfloat16))
            pooled.append(
                MLXRandom.normal(
                    [1, count, Select.headDim], key: MLXRandom.key(2_100 + UInt64(row))
                ).asType(.bfloat16))
        }
        let offsets: [Int] = counts.map { (count: Int) -> Int in count * 4 - 1 }
        let before = Qwen4ExpWideSelectInvocation.snapshot()
        let today = Select.select(
            indexQueries: queries, pooled: pooled, maskQOffsets: offsets, wide: true)
        let afterUnverified: Int = Qwen4ExpWideSelectInvocation.snapshot()
        #expect(afterUnverified == before, "unverified kinds keep stage B")
        _ = Wide.preCheck(dtypes: [.bfloat16])
        guard Qwen4ExpBatchedSparseQSA.architectureVerified else { return }
        let verified: Bool = Wide.verified(dtype: .bfloat16, bindings: 4)
        #expect(verified)
        let wide = Select.select(
            indexQueries: queries, pooled: pooled, maskQOffsets: offsets, wide: true)
        let afterWide: Int = Qwen4ExpWideSelectInvocation.snapshot()
        #expect(afterWide == before + 1)
        let plain = Select.select(
            indexQueries: queries, pooled: pooled, maskQOffsets: offsets, wide: false)
        let afterPlain: Int = Qwen4ExpWideSelectInvocation.snapshot()
        #expect(afterPlain == before + 1)
        eval(today.scores, today.selected, wide.scores, wide.selected, plain.scores, plain.selected)
        for (row, count) in counts.enumerated() {
            let todayScores: [Float] = today.scores[0, row, 0 ..< count].asArray(Float.self)
            let wideScores: [Float] = wide.scores[0, row, 0 ..< count].asArray(Float.self)
            let plainScores: [Float] = plain.scores[0, row, 0 ..< count].asArray(Float.self)
            let todayBits: [UInt32] = todayScores.map(\.bitPattern)
            let wideBits: [UInt32] = wideScores.map(\.bitPattern)
            let plainBits: [UInt32] = plainScores.map(\.bitPattern)
            let todayBlocks: [Int32] = today.selected[0, row].asArray(Int32.self)
            let wideBlocks: [Int32] = wide.selected[0, row].asArray(Int32.self)
            #expect(wideBits == todayBits, "row \(row) scores")
            #expect(plainBits == todayBits, "row \(row) stage B scores")
            #expect(wideBlocks == todayBlocks, "row \(row) blocks")
        }
    }

    @Test func switchAndModelGate() {
        let key = Wide.environmentKey
        #expect(key == "DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE")
        // Opt-in: unset is off.
        #expect(!Wide.applies(modelType: "qwen4_moe", environment: [:]))
        for on in ["1", "true", "yes", "on", " ON "] {
            #expect(Wide.applies(modelType: "qwen4_moe", environment: [key: on]), "\(on)")
            #expect(Wide.applies(modelType: "qwen4_moe_text", environment: [key: on]), "\(on)")
        }
        for off in ["0", "false", "no", "off", "2", ""] {
            #expect(!Wide.applies(modelType: "qwen4_moe", environment: [key: off]), "\(off)")
        }
        #expect(!Wide.applies(modelType: "qwen3_5_moe", environment: [key: "1"]))
        Wide.$enabledOverride.withValue(true) {
            #expect(Wide.applies(modelType: "qwen4_moe", environment: [:]))
        }
        let scoreThreads: Int = Wide.scoreThreads
        let topKThreads: Int = Wide.topKThreads
        #expect(scoreThreads == 128)
        #expect(topKThreads == 1_024)
        // The wide top-k is 1,024-thread 3-pass 11-bit coalesced radix (2,048
        // bins), with a 2-stage multi-TG stage-1 kernel for N > 8,192.
        #expect(Wide.topKSource.contains("constexpr int THREADS = 1024;"))
        #expect(Wide.topKSource.contains("constexpr int BINS = 2048;"))
        #expect(!Wide.topKSource.contains("constexpr int THREADS = 256;"))
        #expect(Select.topKSource.contains("constexpr int THREADS = 256;"))
        #expect(Wide.topKStage1Source.contains("const uint K = uint(row_blocks[row]);"))
        let narrowGroups: Int = Wide.threadgroupsPerRow(maxBlocks: 513, subtilesPerSimdgroup: 2)
        let wideGroups: Int = Wide.threadgroupsPerRow(maxBlocks: 8_192, subtilesPerSimdgroup: 2)
        #expect(narrowGroups == 3)
        #expect(wideGroups == 32)
    }

    /// Mac A kernel microbench (`DARKBLOOM_QWEN4_SELECT_WIDE_BENCH=1`): 4 rows
    /// at 8K / 32K / 128K tokens (2,048 / 8,192 / 32,768 blocks, rows 7 blocks
    /// apart), stage B's two launches vs the wide two from the same prepared
    /// operands. Each sample is 20 selections evaluated together, wall time
    /// per selection; 12 ABBA rounds; the paired delta and its SE. Every
    /// round's first selection of each arm is compared bit for bit.
    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SELECT_WIDE_BENCH"] == "1"))
    func wideSelectionBench() throws {
        let rows = 4
        let iterations = 20
        let rounds = 12
        func microseconds(_ body: () -> MLXArray) -> Double {
            var outputs: [MLXArray] = []
            outputs.reserveCapacity(iterations)
            let start: UInt64 = DispatchTime.now().uptimeNanoseconds
            for _ in 0 ..< iterations { outputs.append(body()) }
            eval(outputs)
            Stream().synchronize()
            let elapsed: UInt64 = DispatchTime.now().uptimeNanoseconds - start
            let nanoseconds: Double = Double(elapsed)
            return nanoseconds / 1e3 / Double(iterations)
        }
        func meanSE(_ v: [Double]) -> (Double, Double) {
            let n: Double = Double(v.count)
            let sum: Double = v.reduce(0, +)
            let mean: Double = sum / n
            let squares: [Double] = v.map { (x: Double) -> Double in (x - mean) * (x - mean) }
            let dof: Double = Double(max(1, v.count - 1))
            let variance: Double = squares.reduce(0, +) / dof
            let se: Double = (variance / n).squareRoot()
            return (mean, se)
        }
        for tokens in [8_192, 32_768, 131_072] {
            let blocks = tokens / 4
            var queries: [MLXArray] = []
            var pooled: [MLXArray] = []
            var offsets: [Int] = []
            for row in 0 ..< rows {
                let count: Int = blocks - row * 7
                queries.append(
                    MLXRandom.normal(
                        [1, 1, Select.heads, Select.headDim],
                        key: MLXRandom.key(3_000 + UInt64(row))
                    ).asType(.bfloat16))
                pooled.append(
                    MLXRandom.normal(
                        [1, count, Select.headDim], key: MLXRandom.key(3_100 + UInt64(row))
                    ).asType(.bfloat16))
                offsets.append(count * 4 - 1)
            }
            let operands = Select.operands(
                indexQueries: queries, pooled: pooled, maskQOffsets: offsets)
            eval([operands.queries, operands.params] + operands.keys)
            func bitsEqual(_ perSimdgroup: Int) -> Bool {
                let today = Select.select(operands, wide: false)
                let wide = Wide.select(operands, subtilesPerSimdgroup: perSimdgroup)
                eval(today.scores, today.selected, wide.scores, wide.selected)
                for row in 0 ..< rows {
                    let count = pooled[row].dim(1)
                    guard
                        today.scores[0, row, 0 ..< count].asArray(Float.self).map(\.bitPattern)
                            == wide.scores[0, row, 0 ..< count].asArray(Float.self).map(
                                \.bitPattern),
                        today.selected[0, row].asArray(Int32.self)
                            == wide.selected[0, row].asArray(Int32.self)
                    else { return false }
                }
                return true
            }
            for perSimdgroup in [2, 1, 4] {
                var today: [Double] = []
                var wide: [Double] = []
                var equal = true
                // Warm-up: both arms' pipelines and buffers.
                for _ in 0 ..< 3 {
                    _ = microseconds { () -> MLXArray in
                        Select.select(operands, wide: false).selected
                    }
                    _ = microseconds { () -> MLXArray in
                        Wide.select(operands, subtilesPerSimdgroup: perSimdgroup).selected
                    }
                }
                let count: Int = perSimdgroup == 2 ? rounds : rounds / 2
                for round in 0 ..< count {
                    equal = equal && bitsEqual(perSimdgroup)
                    let a: () -> Double = {
                        microseconds { () -> MLXArray in
                            Select.select(operands, wide: false).selected
                        }
                    }
                    let b: () -> Double = {
                        microseconds { () -> MLXArray in
                            Wide.select(operands, subtilesPerSimdgroup: perSimdgroup).selected
                        }
                    }
                    if round % 2 == 0 {
                        today.append(a())
                        wide.append(b())
                    } else {
                        wide.append(b())
                        today.append(a())
                    }
                }
                let deltas: [Double] = zip(wide, today).map { (pair: (Double, Double)) -> Double in
                    pair.0 - pair.1
                }
                let t: (Double, Double) = meanSE(today)
                let w: (Double, Double) = meanSE(wide)
                let d: (Double, Double) = meanSE(deltas)
                let percent: Double = 100 * d.0 / t.0
                let head: String =
                    "[qwen4-select-wide-bench] rows=\(rows) tokens=\(tokens) blocks=\(blocks) "
                let shape: String = "subtiles_per_sg=\(perSimdgroup) rounds=\(count) "
                let numbers: String = String(
                    format:
                        "today=%.2f+-%.2f us wide=%.2f+-%.2f us delta=%+.2f+-%.2f us (%+.1f%%) ",
                    t.0, t.1, w.0, w.1, d.0, d.1, percent)
                let bitsWord: String = equal ? "equal" : "DIFFERENT"
                let line: String = head + shape + numbers + "bits=" + bitsWord + "\n"
                FileHandle.standardError.write(Data(line.utf8))
                print(line, terminator: "")
                #expect(equal, "tokens \(tokens) subtiles \(perSimdgroup)")
            }
        }
    }
}
