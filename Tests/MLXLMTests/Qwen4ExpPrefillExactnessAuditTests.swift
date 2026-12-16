import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// TESTAUDIT exactness audit (item 7), PREFILL stack (32fc78c0 staged scores,
/// a535f655 compact top-512, d1eaa3f1). Each case compares the new kernel
/// with its kill-switch-off kernel bit for bit:
/// - compact top-512 at the threshold bucket's edges: 1,535 / 1,536 / 1,537
///   keys sharing the threshold's top 24 bits (the last overflows the
///   threadgroup bucket), equal ties and ties that differ only in the low
///   byte, signed zeros at the threshold, a 512th/513th exact tie, rows with
///   exactly 512 and fewer than 512 unmasked columns, and rows of 513
///   columns;
/// - staged indexer scores at prompt-chunk boundaries: query offsets that
///   start a chunk one before, on and after a block and a 64-block tile edge,
///   with 63 / 64 / 65 / 127-row chunks.
/// Like the lane's suite, these need DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1.
final class Qwen4ExpPrefillExactnessAuditTests: XCTestCase {
    func testMixedLayerDefaultAndRollbackAreModelScoped() {
        let key = "DARKBLOOM_QWEN4_MIXED_PREFILL_LAYERS"
        var config = Qwen4ExpTextConfiguration()
        config.modelType = "qwen4_moe_text"
        config.hiddenSize = 2048
        config.hiddenLayers = 40
        config.numExperts = 256
        config.numExpertsPerTok = 8
        Qwen4ExpKernelSupport.withEnvironment([
            key: nil, Qwen4ExpMultirow.environmentKey: "1",
            "DARKBLOOM_QWEN4_COMPANY_INVARIANT_PREFILL": "1",
        ]) {
            for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"] {
                XCTAssertEqual(
                    config.cbv2Capabilities(gpu: gpu).mixedPrefillLayers,
                    Qwen4ExpTextConfiguration.defaultM5MixedPrefillLayers)
            }
            XCTAssertEqual(config.cbv2Capabilities(gpu: "Apple M4 Max").mixedPrefillLayers, 0)
            XCTAssertEqual(config.cbv2Capabilities(gpu: "").mixedPrefillLayers, 0)
            for value in ["0", "-1", "40", "invalid", "2", "39"] {
                Qwen4ExpKernelSupport.withEnvironment([key: value]) {
                    let expected = ["2": 2, "39": 39][value] ?? 0
                    XCTAssertEqual(
                        config.cbv2Capabilities(gpu: "Apple M5 Ultra").mixedPrefillLayers, expected)
                }
            }
            Qwen4ExpKernelSupport.withEnvironment([key: "3"]) {
                XCTAssertEqual(config.cbv2Capabilities(gpu: "Apple M4 Max").mixedPrefillLayers, 3)
                config.hiddenLayers = 48
                XCTAssertEqual(config.cbv2Capabilities(gpu: "Apple M5 Ultra").mixedPrefillLayers, 0)
            }
        }
    }

    private func compactAndCanonical(_ scores: MLXArray) throws -> ([UInt32], [UInt32]) {
        let scores = scores.asType(.float32)
        eval(scores)
        let compact = try XCTUnwrap(Qwen4ExpNativeIndexer.topKIndices(scores, v2: true))
        let canonical = try Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpNativeIndexer.compactTopKEnvFlag: "0"
        ]) { try XCTUnwrap(Qwen4ExpNativeIndexer.topKIndices(scores, v2: true)) }
        eval(compact, canonical)
        return (compact.asArray(UInt32.self), canonical.asArray(UInt32.self))
    }

    func testCompactTopKAtTheThresholdBucketsEdges() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let columns = 4096
        let sentinel = -Float.greatestFiniteMagnitude
        var cases: [(String, [Float])] = []
        // 100 clear winners, `ties` keys at the threshold, the rest below
        // (including around the 768-entry candidate cache boundary and above).
        for ties in [767, 768, 769, 1_535, 1_536, 1_537, 2_000] {
            for distinctLowBits in [false, true] {
                var row = [Float](repeating: -1, count: columns)
                for i in 0 ..< 100 { row[(i * 37) % columns] = 10 + Float(i) }
                var placed = 0
                var index = 5
                while placed < ties {
                    if row[index] == -1 {
                        let base: Float = 5
                        row[index] =
                            distinctLowBits
                            ? Float(bitPattern: base.bitPattern &+ UInt32(placed % 200)) : base
                        placed += 1
                    }
                    index = (index + 7) % columns
                }
                cases.append(("ties=\(ties) lowbits=\(distinctLowBits)", row))
            }
        }
        // +0 and -0 at the threshold.
        var zeros = [Float](repeating: -1, count: columns)
        for i in 0 ..< 400 { zeros[i * 3] = 1 }
        for i in 0 ..< 600 { zeros[i * 5 + 1] = i.isMultiple(of: 2) ? 0 : -0.0 }
        cases.append(("signed zeros", zeros))
        // The 512th and 513th values tie exactly; nothing else does.
        var pair = (0 ..< columns).map { Float($0) * 0.001 }
        pair[columns - 513] = pair[columns - 512]
        cases.append(("512th/513th tie", pair))
        // Exactly 512 unmasked columns, and 300 unmasked (the rest are the
        // masked sentinel, which then ties at the threshold).
        for unmasked in [512, 300] {
            var row = [Float](repeating: sentinel, count: columns)
            for i in 0 ..< unmasked { row[(i * 11) % columns] = Float(i % 17) - 8 }
            cases.append(("\(unmasked) unmasked", row))
        }
        func assertStrictlyAscending(_ values: [UInt32], rows: Int, label: String) {
            for r in 0 ..< rows {
                let base = r * Qwen4ExpNativeIndexer.topK
                for i in 1 ..< Qwen4ExpNativeIndexer.topK {
                    XCTAssertLessThan(
                        values[base + i - 1], values[base + i],
                        "\(label) row \(r) not strictly ascending at \(i)")
                }
            }
        }
        for (label, row) in cases {
            let (compact, canonical) = try compactAndCanonical(MLXArray(row, [1, 1, columns]))
            XCTAssertEqual(compact, canonical, label)
            assertStrictlyAscending(compact, rows: 1, label: label)
        }
        // 513-column rows and 200K-scale 50,000-column rows (clustered [0.5, 16), random, ties).
        let extra: [(String, Int, MLXArray)] = [
            ("513 random", 8, MLXRandom.normal([1, 8, 513], key: MLXRandom.key(50_001))),
            ("513 equal", 8, MLXArray.ones([1, 8, 513], dtype: .float32)),
            (
                "513 two values", 8,
                floor(
                    MLXRandom.uniform(
                        low: Float(0), high: Float(2), [1, 8, 513], key: MLXRandom.key(50_002)))
            ),
            (
                "50000 clustered", 4,
                MLXRandom.uniform(
                    low: Float(0.5), high: Float(16.0), [1, 4, 50_000], key: MLXRandom.key(50_003))
            ),
            (
                "50000 ties", 4,
                floor(
                    MLXRandom.uniform(
                        low: Float(0), high: Float(8), [1, 4, 50_000], key: MLXRandom.key(50_004)))
            ),
        ]
        for (label, rows, scores) in extra {
            let (compact, canonical) = try compactAndCanonical(scores)
            XCTAssertEqual(compact, canonical, label)
            assertStrictlyAscending(compact, rows: rows, label: label)
        }
    }

    func testStagedIndexerScoresAtChunkBoundaries() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        var mismatches: [String] = []
        // (chunk rows, offset of the chunk's first query): around a block edge
        // (offsets 4n - 1, 4n, 4n + 1) and a 64-block tile edge (256 tokens).
        for rows in [63, 64, 65, 127] {
            for offset in [2047, 2048, 2049, 4095, 4096, 4097, 8191] {
                let keyTokens = offset + rows
                let blocks = keyTokens / 4
                let seed = UInt64(51_000 + 13 * rows + offset % 251)
                let queries = (MLXRandom.normal([1, rows, 4, 128], key: MLXRandom.key(seed)) * 0.3)
                    .asType(.bfloat16)
                let pooled =
                    (MLXRandom.normal([1, blocks, 128], key: MLXRandom.key(seed + 1)) * 0.3)
                    .asType(.bfloat16)
                eval(queries, pooled)
                let staged = try XCTUnwrap(
                    Qwen4ExpNativeIndexer.scores(
                        queries: queries, pooledKeys: pooled, maskQOffset: offset))
                let canonical = try Qwen4ExpKernelSupport.withEnvironment([
                    Qwen4ExpNativeIndexer.stagedScoreEnvFlag: "0"
                ]) {
                    try XCTUnwrap(
                        Qwen4ExpNativeIndexer.scores(
                            queries: queries, pooledKeys: pooled, maskQOffset: offset))
                }
                eval(staged, canonical)
                if staged.shape != canonical.shape
                    || Qwen4ExpKernelSupport.bitPatterns(staged)
                        != Qwen4ExpKernelSupport.bitPatterns(canonical)
                {
                    mismatches.append("rows=\(rows) offset=\(offset)")
                }
            }
            Memory.clearCache()
        }
        XCTAssertEqual(mismatches, [])
    }
}
