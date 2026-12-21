import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// `Qwen4ExpNGramIDKernel` (`qwen4_moe`, `DARKBLOOM_QWEN4_PLE_ID_KERNEL`):
    /// the PLE n-gram ids of decode steps and verify windows in one launch
    /// must equal `Qwen4ExpNGramIDs.gpuIds` (the MLX ops) and the host ids,
    /// over random and EOS-heavy windows, segment boundaries at and before
    /// the position, wrapping multiplies, several PLE layers and n-gram
    /// geometries.
    @Suite(.serialized)
    struct Qwen4ExpNGramIDKernelTests {

        struct SplitMix: RandomNumberGenerator {
            var state: UInt64
            mutating func next() -> UInt64 {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                return z ^ (z >> 31)
            }
        }

        /// The embedded Flash-Next text config, with `ngram_size` /
        /// `heads_per_ngram` replaced when given.
        static func tables(ngramSize: Int? = nil, headsPerNgram: Int? = nil, pleIndex: Int)
            throws -> Qwen4ExpNGramTables
        {
            var root =
                try JSONSerialization.jsonObject(
                    with: Data(Qwen4ExpConfigurationTests.embeddedFlashNextConfig.utf8))
                as! [String: Any]
            var text = root["text_config"] as! [String: Any]
            if let ngramSize { text["ngram_size"] = ngramSize }
            if let headsPerNgram { text["heads_per_ngram"] = headsPerNgram }
            root["text_config"] = text
            let data = try JSONSerialization.data(withJSONObject: root)
            let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data).textConfig
            return Qwen4ExpNGramTables(config, pleIndex: pleIndex)
        }

        /// Histories `[length]` for one row: random ids, EOS-heavy, all EOS,
        /// EOS just at / before the newest positions, extreme ids.
        static func histories(length: Int, eos: Int, rng: inout SplitMix) -> [[Int]] {
            var rows: [[Int]] = []
            for _ in 0 ..< 6 {
                rows.append((0 ..< length).map { _ in Int.random(in: 0 ..< 248_320, using: &rng) })
            }
            for _ in 0 ..< 6 {
                rows.append(
                    (0 ..< length).map { _ in
                        Int.random(in: 0 ..< 10, using: &rng) < 3
                            ? eos : Int.random(in: 0 ..< 248_320, using: &rng)
                    })
            }
            rows.append([Int](repeating: eos, count: length))
            for back in 0 ..< min(length, 4) {
                var row = (0 ..< length).map { 1_000 + $0 }
                row[length - 1 - back] = eos
                rows.append(row)
            }
            rows.append((0 ..< length).map { $0 % 2 == 0 ? Int(Int32.max) : 0 })
            rows.append(
                (0 ..< length).map { _ in Int.random(in: 0 ... Int(Int32.max), using: &rng) })
            return rows
        }

        static func check(tables: Qwen4ExpNGramTables, label: String, rng: inout SplitMix)
            throws -> Int
        {
            var mismatches = 0
            let widths = [1, 2, 3, 5, 6, 8, 16] + (Qwen4ExpNGramIDKernel.promptEnabled ? [17] : [])
            for width in widths {
                let length = tables.contextLen + width
                let rows = histories(length: length, eos: tables.eosTokenId, rng: &rng)
                // One row at a time (against the host ids too), then all rows
                // as one batch.
                for row in rows {
                    let history = MLXArray(row.map { Int64($0) }).reshaped([1, length])
                    let fused = try #require(
                        Qwen4ExpNGramIDKernel.apply(
                            history: history, inputWidth: width, tables: tables))
                    let ops = Qwen4ExpNGramIDs.gpuIds(
                        history: history, inputWidth: width, tables: tables)
                    let host = Qwen4ExpNGramIDs.ids(history: row, inputWidth: width, tables: tables)
                    #expect(fused.shape == [1, width, tables.ngramHeads])
                    let got = fused.reshaped(-1).asArray(Int64.self)
                    if got != ops.reshaped(-1).asArray(Int64.self)
                        || got.map({ Int($0) }) != host.flatMap({ $0 })
                    {
                        mismatches += 1
                        Issue.record("\(label) width \(width) history \(row)")
                    }
                }
                let batch = MLXArray(rows.flatMap { $0 }.map { Int64($0) })
                    .reshaped([rows.count, length])
                let fused = try #require(
                    Qwen4ExpNGramIDKernel.apply(history: batch, inputWidth: width, tables: tables))
                let ops = Qwen4ExpNGramIDs.gpuIds(history: batch, inputWidth: width, tables: tables)
                if fused.reshaped(-1).asArray(Int64.self) != ops.reshaped(-1).asArray(Int64.self) {
                    mismatches += 1
                    Issue.record("\(label) width \(width) batch of \(rows.count)")
                }
            }
            return mismatches
        }

        @Test(arguments: [0, 1, 3])
        func idsEqualTheMLXOpsAndTheHost(_ pleIndex: Int) throws {
            var rng = SplitMix(state: UInt64(7_300 + pleIndex))
            var mismatches = 0
            for (ngram, heads) in [(nil, nil), (2, 8), (5, 4)] as [(Int?, Int?)] {
                let tables = try Self.tables(
                    ngramSize: ngram, headsPerNgram: heads, pleIndex: pleIndex)
                mismatches += try Self.check(
                    tables: tables,
                    label: "ple \(pleIndex) ngram \(tables.ngramSize) x \(tables.headsPerNgram)",
                    rng: &rng)
            }
            #expect(mismatches == 0)
        }

        @Test
        func outsideTheWindowContractKeepsTheOps() throws {
            let tables = try Self.tables(pleIndex: 0)
            // The prompt kernel extends the 16-token decode limit to 16K.
            let width = Qwen4ExpNGramIDKernel.promptEnabled ? 16_385 : 17
            let wide = MLXArray((0 ..< (tables.contextLen + width)).map { Int64($0) })
                .reshaped([1, tables.contextLen + width])
            #expect(
                Qwen4ExpKernelSupport.isNil(
                    Qwen4ExpNGramIDKernel.apply(history: wide, inputWidth: width, tables: tables)))
            let narrow = MLXArray([Int32(1), 2, 3]).reshaped([1, 3])
            #expect(
                Qwen4ExpKernelSupport.isNil(
                    Qwen4ExpNGramIDKernel.apply(history: narrow, inputWidth: 1, tables: tables)))
        }

        @Test
        func switchAndModelGate() {
            let key = Qwen4ExpNGramIDKernel.environmentKey
            #expect(key == "DARKBLOOM_QWEN4_PLE_ID_KERNEL")
            #expect(Qwen4ExpNGramIDKernel.enabled(environment: [:]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!Qwen4ExpNGramIDKernel.enabled(environment: [key: off]), "\(off)")
            }
            #expect(Qwen4ExpNGramIDKernel.applies(modelType: "qwen4_moe", enabled: true))
            #expect(!Qwen4ExpNGramIDKernel.applies(modelType: "qwen4_moe", enabled: false))
            for modelType in ["qwen4_exp", "qwen4_exp_text", "qwen3_5_moe"] {
                #expect(!Qwen4ExpNGramIDKernel.applies(modelType: modelType, enabled: true))
            }
            #expect(!Qwen4ExpNGramIDKernel.applies(modelType: nil, enabled: true))
        }
    }
}
