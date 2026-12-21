import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// `QSA_SCORE_HIST`: the prefill NAX score kernel also fills a per-row
/// top-11-bit score-key histogram, and the two-pass top-k reads that
/// histogram instead of the score matrix for its first pass. The score bits
/// and the top-512 indices must equal the parent path exactly.
final class Qwen4ExpQSAScoreHistTests: XCTestCase {

    func testScoreHistFlagDefaultsOff() {
        XCTAssertFalse(Qwen4ExpQSAIndexerNax.scoreHistEnabled(environment: [:]))
        for off in ["", " ", "0", "false", "no", "off", "1024"] {
            XCTAssertFalse(
                Qwen4ExpQSAIndexerNax.scoreHistEnabled(
                    environment: [Qwen4ExpQSAIndexerNax.scoreHistEnvFlag: off]), off)
        }
        for on in ["1", "true", "yes", "on", " ON "] {
            XCTAssertTrue(
                Qwen4ExpQSAIndexerNax.scoreHistEnabled(
                    environment: [Qwen4ExpQSAIndexerNax.scoreHistEnvFlag: on]), on)
        }
        XCTAssertNil(
            Qwen4ExpNativeIndexer.scoresWithHistogram(
                queries: MLXArray.zeros([1, 32, 3, 128], dtype: .bfloat16),
                pooledKeys: MLXArray.zeros([1, 600, 128], dtype: .bfloat16),
                maskQOffset: 0, compressRatio: 4, inexactPrefill: true,
                environment: [Qwen4ExpQSAIndexerNax.scoreHistEnvFlag: "1"]))
    }

    private func orderedKey(_ value: Float) -> UInt32 {
        var bits = value.bitPattern
        if (bits & 0x7fff_ffff) == 0 { bits = 0 }
        return (bits & 0x8000_0000) != 0 ? ~bits : (bits | 0x8000_0000)
    }

    func testScoreHistFusedScoresAndHistogramMatchParent() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(Qwen4ExpHCPrefillNax.available, "needs Neural Accelerators")
        let histFlag = Qwen4ExpQSAIndexerNax.scoreHistEnvFlag
        let naxFlag = Qwen4ExpQSAIndexerNax.envFlag
        let flat = Qwen4ExpPrefillTopKTwoPass.environmentKey
        let wideKey = Qwen4ExpPrefillTopKWide.environmentKey
        let bins = Qwen4ExpQSAIndexerNax.scoreHistBins

        for (dtype, rows, blocks, offset, seed) in [
            (DType.bfloat16, 64, 4096, 15_600, UInt64(131_001)),
            (DType.float16, 37, 2048, 7_700, UInt64(131_002)),
        ] {
            let queries = (MLXRandom.normal([1, rows, 4, 128], key: MLXRandom.key(seed)) * 0.3)
                .asType(dtype)
            let pooled = (MLXRandom.normal([1, blocks, 128], key: MLXRandom.key(seed + 1)) * 0.3)
                .asType(dtype)
            eval(queries, pooled)

            let baseline = try Qwen4ExpKernelSupport.withEnvironment([
                naxFlag: "1", histFlag: "0",
            ]) {
                try XCTUnwrap(
                    Qwen4ExpNativeIndexer.scores(
                        queries: queries, pooledKeys: pooled, maskQOffset: offset,
                        compressRatio: 4, inexactPrefill: true))
            }
            let off = try Qwen4ExpKernelSupport.withEnvironment([
                naxFlag: "1", histFlag: "0",
            ]) {
                try XCTUnwrap(
                    Qwen4ExpNativeIndexer.scoresWithHistogram(
                        queries: queries, pooledKeys: pooled, maskQOffset: offset,
                        compressRatio: 4, inexactPrefill: true))
            }
            XCTAssertNil(off.histogram, "\(dtype) histogram must stay off")

            var lazyTop: MLXArray?
            let lazy = try Qwen4ExpKernelSupport.withEnvironment([
                naxFlag: "1", histFlag: "1",
            ]) {
                let pair = try XCTUnwrap(
                    Qwen4ExpNativeIndexer.scoresWithHistogram(
                        queries: queries, pooledKeys: pooled, maskQOffset: offset,
                        compressRatio: 4, inexactPrefill: true))
                let histogram = try XCTUnwrap(pair.histogram, "\(dtype) histogram missing")
                XCTAssertEqual(histogram.shape, [1, rows, bins])
                XCTAssertEqual(histogram.dtype, .uint32)
                lazyTop = try Qwen4ExpKernelSupport.withEnvironment([
                    flat: "1024", wideKey: nil,
                ]) {
                    try XCTUnwrap(
                        Qwen4ExpNativeIndexer.topKIndices(
                            pair.scores, v2: true, histogram: histogram))
                }
                return (pair.scores, histogram)
            }
            // Graph-ordered path: top-k consumes the still-lazy mutated hist
            // and the scores output of the fused kernel in one evaluation.
            let histTop1024 = try XCTUnwrap(lazyTop)
            let parentTop = try Qwen4ExpKernelSupport.withEnvironment([
                flat: nil, wideKey: nil,
            ]) {
                try XCTUnwrap(Qwen4ExpNativeIndexer.topKIndices(lazy.0, v2: true))
            }
            let histTop512 = try Qwen4ExpKernelSupport.withEnvironment([
                flat: "512", wideKey: nil,
            ]) {
                try XCTUnwrap(
                    Qwen4ExpNativeIndexer.topKIndices(
                        lazy.0, v2: true, histogram: lazy.1))
            }
            eval(baseline, off.scores, lazy.0, lazy.1, histTop1024, histTop512, parentTop)
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(lazy.0),
                Qwen4ExpKernelSupport.bitPatterns(baseline), "\(dtype) fused scores bits")
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(off.scores),
                Qwen4ExpKernelSupport.bitPatterns(baseline), "\(dtype) off scores bits")

            let histValues = lazy.1.asArray(UInt32.self)
            let scoreValues = lazy.0.asArray(Float.self)
            for r in 0 ..< rows {
                var expected = [UInt32](repeating: 0, count: bins)
                let base = r * blocks
                for c in 0 ..< blocks {
                    expected[Int(orderedKey(scoreValues[base + c]) >> 21)] += 1
                }
                let actual = Array(histValues[(r * bins) ..< ((r + 1) * bins)])
                XCTAssertEqual(actual, expected, "\(dtype) row \(r) histogram")
                XCTAssertEqual(actual.reduce(0, +), UInt32(blocks), "\(dtype) row \(r) total")
            }

            let parentValues = parentTop.asArray(UInt32.self)
            XCTAssertEqual(
                histTop1024.asArray(UInt32.self), parentValues,
                "\(dtype) top-k with histogram threads=1024")
            XCTAssertEqual(
                histTop512.asArray(UInt32.self), parentValues,
                "\(dtype) top-k with histogram threads=512")
            Memory.clearCache()
        }
    }

    func testTwoPassHistogramKernelMatchesParentOnTiesAndOverflow() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let flat = Qwen4ExpPrefillTopKTwoPass.environmentKey
        let wideKey = Qwen4ExpPrefillTopKWide.environmentKey
        let sentinel = -Float.greatestFiniteMagnitude
        var cases: [(String, MLXArray)] = []
        let columns = 8192
        let rows = 32
        cases.append(
            (
                "random",
                MLXRandom.normal([1, rows, columns], key: MLXRandom.key(133_001))
            ))
        cases.append(("constant", MLXArray.ones([1, rows, columns], dtype: .float32)))
        cases.append(
            (
                "ties",
                floor(MLXRandom.normal([1, rows, columns], key: MLXRandom.key(133_002)) * 4) / 4
            ))
        do {
            var grid = [Float](repeating: -1, count: rows * 4096)
            for r in 0 ..< rows {
                let base = r * 4096
                for i in 0 ..< 100 { grid[base + (i * 37) % 4096] = 10 + Float(i) }
                var placed = 0
                var index = (r * 11) % 5
                while placed < 3_000 {
                    if grid[base + index] == -1 {
                        grid[base + index] = Float(bitPattern: Float(5).bitPattern &+ UInt32(placed % 200))
                        placed += 1
                    }
                    index = (index + 7) % 4096
                }
            }
            cases.append(("bucket overflow ties", MLXArray(grid, [1, rows, 4096])))
        }
        do {
            let base = MLXRandom.normal([1, rows, columns], key: MLXRandom.key(133_003))
            let visible = MLXRandom.randInt(
                Int32(0) ..< Int32(columns), [1, rows, 1], key: MLXRandom.key(133_004))
            let ids = Qwen4ExpGatheredQSA.int32Range(columns).reshaped([1, 1, columns])
            cases.append(
                (
                    "masked",
                    MLX.where(ids .< visible, base, MLXArray(sentinel)).asType(.float32)
                ))
        }
        for (label, rawScores) in cases {
            let scores = rawScores.asType(.float32)
            eval(scores)
            let values = scores.asArray(Float.self)
            let cols = scores.dim(2)
            var bins = [UInt32](repeating: 0, count: rows * 2048)
            for r in 0 ..< rows {
                let base = r * cols
                for c in 0 ..< cols {
                    bins[r * 2048 + Int(orderedKey(values[base + c]) >> 21)] += 1
                }
            }
            let hist = MLXArray(bins, [1, rows, 2048]).asType(.uint32)
            eval(hist)
            let parent = try Qwen4ExpKernelSupport.withEnvironment([flat: nil, wideKey: nil]) {
                try XCTUnwrap(Qwen4ExpNativeIndexer.topKIndices(scores, v2: true))
            }
            eval(parent)
            let parentValues = parent.asArray(UInt32.self)
            for threads in ["512", "1024"] {
                let fused = try Qwen4ExpKernelSupport.withEnvironment([
                    flat: threads, wideKey: nil,
                ]) {
                    try XCTUnwrap(
                        Qwen4ExpNativeIndexer.topKIndices(
                            scores, v2: true, histogram: hist))
                }
                eval(fused)
                XCTAssertEqual(
                    fused.asArray(UInt32.self), parentValues,
                    "\(label) histogram top-k threads=\(threads)")
            }
            Memory.clearCache()
        }
    }

    func testScoreHistFallsBackWithWideNATile() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(Qwen4ExpHCPrefillNax.available, "needs Neural Accelerators")
        let histFlag = Qwen4ExpQSAIndexerNax.scoreHistEnvFlag
        let naxFlag = Qwen4ExpQSAIndexerNax.envFlag
        let wideTile = Qwen4ExpQSAIndexerNax.wideTileEnvFlag
        let rows = 32
        let blocks = 2048
        let offset = 7_700
        let queries = (MLXRandom.normal([1, rows, 4, 128], key: MLXRandom.key(132_001)) * 0.3)
            .asType(.bfloat16)
        let pooled = (MLXRandom.normal([1, blocks, 128], key: MLXRandom.key(132_002)) * 0.3)
            .asType(.bfloat16)
        eval(queries, pooled)
        let wide = try Qwen4ExpKernelSupport.withEnvironment([
            naxFlag: "1", histFlag: "0", wideTile: "96",
        ]) {
            try XCTUnwrap(
                Qwen4ExpNativeIndexer.scores(
                    queries: queries, pooledKeys: pooled, maskQOffset: offset,
                    compressRatio: 4, inexactPrefill: true))
        }
        let fused = try Qwen4ExpKernelSupport.withEnvironment([
            naxFlag: "1", histFlag: "1", wideTile: "96",
        ]) {
            try XCTUnwrap(
                Qwen4ExpNativeIndexer.scoresWithHistogram(
                    queries: queries, pooledKeys: pooled, maskQOffset: offset,
                    compressRatio: 4, inexactPrefill: true))
        }
        XCTAssertNil(fused.histogram)
        eval(wide, fused.scores)
        XCTAssertEqual(
            Qwen4ExpKernelSupport.bitPatterns(fused.scores),
            Qwen4ExpKernelSupport.bitPatterns(wide))
    }
}
