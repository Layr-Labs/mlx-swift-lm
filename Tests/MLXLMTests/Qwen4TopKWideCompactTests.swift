import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `Qwen4ExpTopKWideCompact` (`DARKBLOOM_QWEN4_QSA_TOPK_WIDE_COMPACT=1`):
/// the legacy-order top-512 kernel's 1,024-thread register-cached variant
/// returns the parent kernel's exact indices for rows up to 8,192 blocks
/// (`DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0` restores canonical).
@Suite("Qwen4 wide compact top-k", .serialized)
struct Qwen4TopKWideCompactTests {
    typealias Wide = Qwen4ExpTopKWideCompact
    typealias Indexer = Qwen4ExpNativeIndexer

    @Test func switchIsExactOneOptIn() {
        #expect(Wide.environmentKey == "DARKBLOOM_QWEN4_QSA_TOPK_WIDE_COMPACT")
        #expect(!Wide.isEnabled(environment: [:]))
        #expect(Wide.isEnabled(environment: [Wide.environmentKey: "1"]))
        #expect(Wide.isEnabled(environment: [Wide.environmentKey: " 1\n"]))
        for value in ["", "0", "true", "on", "yes", "2", "1 1", "01"] {
            #expect(!Wide.isEnabled(environment: [Wide.environmentKey: value]), "\(value)")
        }
        #expect(Wide.maxCachedBlocks == 8_192 && Wide.threads == 1_024)
        let on = [Wide.environmentKey: "1"]
        #expect(
            Wide.applies(
                columns: 512, v2: false, compact: true, environment: on))
        #expect(
            Wide.applies(
                columns: Wide.maxCachedBlocks, v2: false, compact: true, environment: on))
        #expect(
            !Wide.applies(
                columns: Wide.maxCachedBlocks + 1, v2: false, compact: true, environment: on))
        #expect(
            !Wide.applies(
                columns: 512, v2: true, compact: true, environment: on))
        #expect(
            !Wide.applies(
                columns: 512, v2: false, compact: false, environment: on))
        #expect(
            !Wide.applies(
                columns: 512, v2: false, compact: true, environment: [:]))
    }

    private static func hostTopK(_ row: [Float]) -> [UInt32] {
        let keys = row.map { value -> UInt32 in
            let bits = value == 0 ? UInt32(0) : value.bitPattern
            return bits >> 31 == 1 ? ~bits : bits | 0x8000_0000
        }
        let ranked = row.indices.sorted { a, b in
            keys[a] == keys[b] ? a > b : keys[a] > keys[b]
        }
        return ranked.prefix(512).sorted(by: >).map(UInt32.init)
    }

    private static func rows() -> [(String, MLXArray)] {
        let sentinel = -Float.greatestFiniteMagnitude
        var cases: [(String, MLXArray)] = []
        for columns in [512, 513, 1_024, 2_048, 4_096, 8_192] {
            cases.append(
                (
                    "random \(columns)",
                    MLXRandom.normal([1, 8, columns], key: MLXRandom.key(UInt64(2_000 + columns)))
                ))
        }
        cases.append(
            (
                "ties 8192",
                floor(MLXRandom.normal([1, 4, 8_192], key: MLXRandom.key(2_901)) * 4) / 4
            ))
        cases.append(("constant 2048", MLXArray.ones([1, 3, 2_048], dtype: .float32)))
        var specials = [Float](repeating: 1, count: 4_096)
        for i in 0 ..< 1_100 { specials[(i * 7) % 4_096] = Float(i % 3) - 1 }
        let specialValues: [Float] = [
            Float(bitPattern: 0x7fc0_0001), Float(bitPattern: 0xffc0_0002),
            .infinity, -.infinity, -0.0, 0, sentinel, 1,
        ]
        for i in 0 ..< 512 { specials[(i * 11) % 4_096] = specialValues[i % specialValues.count] }
        cases.append(("specials", MLXArray(specials, [1, 1, 4_096])))
        var masked = [Float](repeating: sentinel, count: 2_048)
        for i in 0 ..< 700 { masked[(i * 13) % 2_048] = Float(i) * 0.01 }
        cases.append(("masked", MLXArray(masked, [1, 1, 2_048])))
        // Past the register cache bound: stays on the parent compact kernel.
        cases.append(
            (
                "past bound 8193",
                MLXRandom.normal([1, 2, 8_193], key: MLXRandom.key(2_902))
            ))
        return cases
    }

    @Test func wideCompactMatchesParentAndHostOrder() throws {
        let scoreCases = Self.rows()
        for (label, scores) in scoreCases {
            let scores = scores.asType(.float32)
            eval(scores)
            let columns = scores.dim(2)
            Qwen4ExpTopKWideCompactInvocation.reset()
            let parent = try Qwen4ExpKernelSupport.withEnvironment([
                Wide.environmentKey: nil,
                Indexer.compactTopKEnvFlag: nil,
            ]) {
                try #require(Indexer.topKIndices(scores))
            }
            let parentCalls = Qwen4ExpTopKWideCompactInvocation.snapshot()
            let compactCanonical = try Qwen4ExpKernelSupport.withEnvironment([
                Wide.environmentKey: nil,
                Indexer.compactTopKEnvFlag: "0",
            ]) {
                try #require(Indexer.topKIndices(scores))
            }
            let wide = try Qwen4ExpKernelSupport.withEnvironment([
                Wide.environmentKey: "1",
                Indexer.compactTopKEnvFlag: nil,
            ]) {
                try #require(Indexer.topKIndices(scores))
            }
            let wideCalls = Qwen4ExpTopKWideCompactInvocation.snapshot() - parentCalls
            let wideCompactOff = try Qwen4ExpKernelSupport.withEnvironment([
                Wide.environmentKey: "1",
                Indexer.compactTopKEnvFlag: "0",
            ]) {
                try #require(Indexer.topKIndices(scores))
            }
            let callsAfterCompactOff =
                Qwen4ExpTopKWideCompactInvocation.snapshot() - parentCalls - wideCalls
            let wideV2 = try Qwen4ExpKernelSupport.withEnvironment([
                Wide.environmentKey: "1",
                Indexer.compactTopKEnvFlag: nil,
            ]) {
                try #require(Indexer.topKIndices(scores, v2: true))
            }
            let callsAfterV2 =
                Qwen4ExpTopKWideCompactInvocation.snapshot() - parentCalls - wideCalls
                - callsAfterCompactOff
            eval(parent, compactCanonical, wide, wideCompactOff, wideV2)
            #expect(
                wide.asArray(UInt32.self) == parent.asArray(UInt32.self),
                "\(label): wide vs parent")
            #expect(
                wideCompactOff.asArray(UInt32.self) == compactCanonical.asArray(UInt32.self),
                "\(label): compact off stays canonical")
            #expect(parentCalls == 0, "\(label): parent must not launch wide")
            #expect(
                wideCalls == (columns <= Wide.maxCachedBlocks ? 1 : 0),
                "\(label): wide launches \(wideCalls)")
            #expect(callsAfterCompactOff == 0, "\(label): compact off must not launch wide")
            #expect(callsAfterV2 == 0, "\(label): v2 must not launch wide")
            if columns <= Wide.maxCachedBlocks {
                let values = wide.asArray(UInt32.self)
                let rows = scores.dim(1)
                for row in 0 ..< rows {
                    let base = row * Indexer.topK
                    let ids = Array(values[base ..< base + Indexer.topK])
                    #expect(
                        zip(ids, ids.dropFirst()).allSatisfy { $0 > $1 },
                        "\(label) row \(row): strictly descending")
                    let host = Self.hostTopK(scores[0, row].asArray(Float.self))
                    #expect(ids == host, "\(label) row \(row): host order")
                }
            }
        }
    }

    @Test func decodeSelectionIsUnchangedByTheWideTopK() throws {
        for (index, blocks) in [513, 2_048, 8_192].enumerated() {
            let queries = MLXRandom.normal(
                [1, 1, 4, 128], key: MLXRandom.key(3_000 + UInt64(index))
            ).asType(.bfloat16)
            let pooled = MLXRandom.normal(
                [1, blocks, 128], key: MLXRandom.key(3_100 + UInt64(index))
            ).asType(.bfloat16)
            let parent = Qwen4ExpKernelSupport.withEnvironment([Wide.environmentKey: nil]) {
                Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                    indexQueries: queries, pooledIndexKeys: pooled, keyTokens: blocks * 4,
                    indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512)
            }
            let wide = Qwen4ExpKernelSupport.withEnvironment([Wide.environmentKey: "1"]) {
                Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                    indexQueries: queries, pooledIndexKeys: pooled, keyTokens: blocks * 4,
                    indexerHeadDim: 128, maxBlocks: blocks, blockBudget: 512)
            }
            eval(parent, wide)
            #expect(
                wide.asArray(Int32.self) == parent.asArray(Int32.self),
                "blocks=\(blocks)")
        }
    }

    /// Opt-in synthetic benchmark (`DARKBLOOM_QWEN4_TOPK_BENCH=1`): runs
    /// `DARKBLOOM_QWEN4_TOPK_BATCH` launches per arm after a warm-up and
    /// prints throughput ms/call for parent and wide arms.
    @Test func benchParentAgainstWideCompact() throws {
        guard ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_TOPK_BENCH"] == "1" else {
            return
        }
        let batch =
            Int(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_TOPK_BATCH"] ?? "") ?? 64
        let iterations = 4
        for columns in [513, 2_048, 8_192, 8_193] {
            for rows in [1, 8] {
                let scores = MLXRandom.normal(
                    [1, rows, columns], key: MLXRandom.key(UInt64(columns + rows))
                ).asType(.float32)
                eval(scores)
                for arm in ["parent", "wide"] {
                    let enabled = arm == "wide"
                    let elapsed = try Qwen4ExpKernelSupport.withEnvironment([
                        Wide.environmentKey: enabled ? "1" : nil,
                        Indexer.compactTopKEnvFlag: nil,
                    ]) { () throws -> Double in
                        var sink: [MLXArray] = []
                        sink.reserveCapacity(batch)
                        for _ in 0 ..< 16 {
                            sink = [try #require(Indexer.topKIndices(scores))]
                            eval(sink[0])
                        }
                        sink.removeAll(keepingCapacity: true)
                        let start = Date()
                        for _ in 0 ..< (iterations * batch) {
                            sink.append(try #require(Indexer.topKIndices(scores)))
                        }
                        eval(sink)
                        let seconds = Date().timeIntervalSince(start)
                        return seconds * 1_000 / Double(iterations * batch)
                    }
                    print(
                        "[qwen4-topk-wide-compact] arm=\(arm) rows=\(rows) columns=\(columns) "
                            + "ms_per_call=\(String(format: "%.4f", elapsed))"
                    )
                }
            }
        }
    }
}
