import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// `QSA_TOPK_TWO_PASS`: two score-matrix reads instead of three, exact same
/// selected set and ascending order as the parent 3-pass compact kernel and
/// the 512/1,024-thread wide kernel. Like the lane's suite, the GPU parity
/// tests need DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1.
final class Qwen4ExpPrefillTopKTwoPassTests: XCTestCase {

    func testFlagDefaultsOffAndSelectsThreads() {
        XCTAssertNil(Qwen4ExpPrefillTopKTwoPass.requestedThreads(environment: [:]))
        for off in ["", " ", "0", "false", "no", "off", "96", "2048"] {
            XCTAssertNil(
                Qwen4ExpPrefillTopKTwoPass.requestedThreads(
                    environment: [Qwen4ExpPrefillTopKTwoPass.environmentKey: off]), off)
        }
        XCTAssertEqual(
            Qwen4ExpPrefillTopKTwoPass.requestedThreads(
                environment: [Qwen4ExpPrefillTopKTwoPass.environmentKey: "512"]), 512)
        for on in ["1", "true", "yes", "on", "1024", " 1024 "] {
            XCTAssertEqual(
                Qwen4ExpPrefillTopKTwoPass.requestedThreads(
                    environment: [Qwen4ExpPrefillTopKTwoPass.environmentKey: on]), 1024, on)
        }
        XCTAssertNil(
            Qwen4ExpPrefillTopKTwoPass.topKIndices(
                MLXArray.zeros([1, 4, 2048], dtype: .float32),
                environment: [Qwen4ExpPrefillTopKTwoPass.environmentKey: "1024"]))
        XCTAssertNil(
            Qwen4ExpPrefillTopKTwoPass.topKIndices(
                MLXArray.zeros([1, 32, 511], dtype: .float32),
                environment: [Qwen4ExpPrefillTopKTwoPass.environmentKey: "1024"]))
        XCTAssertNil(
            Qwen4ExpPrefillTopKTwoPass.topKIndices(
                MLXArray.zeros([1, 32, 2048], dtype: .float32), environment: [:]))
    }

    private func assertStrictlyAscending(_ values: [UInt32], rows: Int, label: String) {
        for r in 0 ..< rows {
            let base = r * Qwen4ExpNativeIndexer.topK
            for i in 1 ..< Qwen4ExpNativeIndexer.topK {
                XCTAssertLessThan(
                    values[base + i - 1], values[base + i],
                    "\(label) row \(r) not strictly ascending at \(i)")
            }
        }
    }

    func testTwoPassTopKMatchesParentAndWide() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let flat = Qwen4ExpPrefillTopKTwoPass.environmentKey
        let wideKey = Qwen4ExpPrefillTopKWide.environmentKey
        let sentinel = -Float.greatestFiniteMagnitude
        var cases: [(String, MLXArray)] = []
        for columns in [512, 513, 2048, 8192, 50_000] {
            let rows = columns >= 50_000 ? 32 : 37
            cases.append(
                (
                    "random rows=\(rows) cols=\(columns)",
                    MLXRandom.normal(
                        [1, rows, columns], key: MLXRandom.key(UInt64(121_000 + columns)))
                ))
        }
        // Masked sentinel columns, including rows with fewer than 512 visible
        // blocks (so sentinels are selected and tie at the threshold).
        do {
            let rows = 40
            let columns = 4096
            let base = MLXRandom.normal([1, rows, columns], key: MLXRandom.key(122_001))
            let visible = MLXRandom.randInt(
                Int32(0) ..< Int32(columns), [1, rows, 1], key: MLXRandom.key(122_002))
            let ids = Qwen4ExpGatheredQSA.int32Range(columns).reshaped([1, 1, columns])
            cases.append(
                (
                    "masked",
                    MLX.where(ids .< visible, base, MLXArray(sentinel)).asType(.float32)
                ))
        }
        // Exact ties at and above the threshold (bucket overflow > CAP and
        // tie splits), signed zeros, and constant rows.
        for (label, values) in [
            ("ties", floor(MLXRandom.normal([1, 32, 8192], key: MLXRandom.key(123_001)) * 4) / 4),
            ("constant", MLXArray.ones([1, 32, 8192], dtype: .float32)),
            ("uniform 2", MLXArray.ones([1, 32, 8192], dtype: .float32) * 2),
            ("zeros", MLXArray.zeros([1, 32, 2048], dtype: .float32)),
        ] {
            cases.append((label, values.asType(.float32)))
        }
        do {
            var row = [Float](repeating: 0, count: 2048)
            for i in stride(from: 0, to: row.count, by: 2) { row[i] = -0.0 }
            var grid = [Float]()
            grid.reserveCapacity(32 * 2048)
            for _ in 0 ..< 32 { grid.append(contentsOf: row) }
            cases.append(("signed zeros", MLXArray(grid, [1, 32, 2048])))
        }
        do {
            // 100 winners, 3,000 keys sharing the threshold top 11 bits (CAP
            // overflow), and the rest below. Distinct low bits exercise the
            // 512th/513th tie split and the overflow fallback.
            let columns = 8192
            let rows = 32
            var grid = [Float](repeating: -1, count: rows * columns)
            for r in 0 ..< rows {
                let base = r * columns
                for i in 0 ..< 100 {
                    grid[base + (i * 37) % columns] = 10 + Float(i)
                }
                var placed = 0
                var index = (r * 13) % 7
                while placed < 3_000 {
                    if grid[base + index] == -1 {
                        grid[base + index] = Float(bitPattern: Float(5).bitPattern &+ UInt32(placed % 200))
                        placed += 1
                    }
                    index = (index + 7) % columns
                }
            }
            cases.append(("bucket overflow ties", MLXArray(grid, [1, rows, columns])))
        }
        do {
            // 512th/513th exact tie, replicated over 32 rows.
            let columns = 2048
            let rows = 32
            var row = (0 ..< columns).map { Float($0) * 0.001 }
            row[columns - 513] = row[columns - 512]
            var grid = [Float]()
            grid.reserveCapacity(rows * columns)
            for _ in 0 ..< rows { grid.append(contentsOf: row) }
            cases.append(("512th/513th tie", MLXArray(grid, [1, rows, columns])))
        }

        for (label, rawScores) in cases {
            let scores = rawScores.asType(.float32)
            eval(scores)
            let matrix = scores.asArray(Float.self)
            let rows = scores.dim(1)
            let columns = scores.dim(2)
            guard rows >= 32, columns >= 512 else { continue }

            let parent = try Qwen4ExpKernelSupport.withEnvironment([
                flat: nil, wideKey: nil,
            ]) {
                try XCTUnwrap(Qwen4ExpNativeIndexer.topKIndices(scores, v2: true))
            }
            let wide = try Qwen4ExpKernelSupport.withEnvironment([
                flat: nil, wideKey: "1024",
            ]) {
                try XCTUnwrap(Qwen4ExpNativeIndexer.topKIndices(scores, v2: true))
            }
            eval(parent, wide)
            let parentValues = parent.asArray(UInt32.self)
            let wideValues = wide.asArray(UInt32.self)
            XCTAssertEqual(parentValues, wideValues, "\(label) wide parent")
            assertStrictlyAscending(parentValues, rows: rows, label: "\(label) parent")

            for threads in ["512", "1024"] {
                let twoPass = try Qwen4ExpKernelSupport.withEnvironment([
                    flat: threads, wideKey: nil,
                ]) {
                    try XCTUnwrap(Qwen4ExpNativeIndexer.topKIndices(scores, v2: true))
                }
                eval(twoPass)
                let values = twoPass.asArray(UInt32.self)
                XCTAssertEqual(values, parentValues, "\(label) two-pass \(threads)")
                XCTAssertEqual(values, wideValues, "\(label) two-pass \(threads) wide")
                assertStrictlyAscending(values, rows: rows, label: "\(label) two-pass \(threads)")

                // Check the selected values are exactly the top 512 (highest
                // index tie rule) against a CPU reference on the small rows.
                if rows <= 37, columns <= 8192 {
                    for r in 0 ..< min(rows, 2) {
                        let base = r * columns
                        let rowValues = Array(matrix[base ..< base + columns])
                        var reference = Array(0 ..< columns)
                        reference.sort { a, b in
                            let ka = Qwen4ExpPrefillTopKTwoPassTests.orderedKey(rowValues[a])
                            let kb = Qwen4ExpPrefillTopKTwoPassTests.orderedKey(rowValues[b])
                            return ka != kb ? ka > kb : a > b
                        }
                        let expected = Array(reference.prefix(512)).sorted()
                        let actual = Array(values[(r * 512) ..< ((r + 1) * 512)]).map(Int.init)
                        XCTAssertEqual(actual, expected, "\(label) row \(r) two-pass \(threads)")
                    }
                }
            }
            Memory.clearCache()
        }
    }

    private static func orderedKey(_ value: Float) -> UInt32 {
        var bits = value.bitPattern
        if (bits & 0x7fff_ffff) == 0 { bits = 0 }
        return (bits & 0x8000_0000) != 0 ? ~bits : (bits | 0x8000_0000)
    }
}
