import CryptoKit
import Foundation
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXNN
import MLXRandom
import Tokenizers
import XCTest

@_spi(GemmaEncoder) @testable import MLXLLM
@testable import MLXLMCommon

/// v2 coverage for the certified Gemma 4 LM head: the default-off multi-row and
/// temperature-only sub-switches, per-row greedy and `softmax(F/T)/noise` race
/// certification, mixed rows, engine-level token parity, and fallback edges.
final class Gemma4CertifiedHeadV2Tests: XCTestCase {

    private enum Fixture {
        static let vocabSize = 512
        static let hiddenSize = 256
        static let modelSeed: UInt64 = 0xC0FFEE
    }

    /// The head certifies one row only on a chip whose MLX row limit it does not know (GitHub's
    /// runners): the known multi-row failures exist there and nowhere else.
    private static var isLimitedToOneRow: Bool {
        Gemma4CertifiedHead.safeBatchRows(
            columns: Fixture.hiddenSize, vocabulary: Fixture.vocabSize) == 1
    }

    private func requireGPU(file: StaticString = #filePath, line: UInt = #line) throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu,
            "certified head kernels require the GPU", file: file, line: line)
    }

    private func makeConfiguration(tieWordEmbeddings: Bool = true) throws
        -> Gemma4TextConfiguration
    {
        let json = """
            {
              "model_type": "gemma4_text",
              "hidden_size": \(Fixture.hiddenSize),
              "num_hidden_layers": 2,
              "intermediate_size": 512,
              "num_attention_heads": 4,
              "head_dim": 64,
              "global_head_dim": 64,
              "global_partial_rotary_factor": 0.25,
              "rms_norm_eps": 0.000001,
              "vocab_size": \(Fixture.vocabSize),
              "vocab_size_per_layer_input": \(Fixture.vocabSize),
              "num_key_value_heads": 1,
              "num_global_key_value_heads": 1,
              "num_kv_shared_layers": 0,
              "hidden_size_per_layer_input": 0,
              "sliding_window": 64,
              "sliding_window_pattern": 1,
              "max_position_embeddings": 256,
              "attention_k_eq_v": false,
              "final_logit_softcapping": 30.0,
              "use_double_wide_mlp": false,
              "layer_types": ["sliding_attention", "full_attention"],
              "tie_word_embeddings": \(tieWordEmbeddings)
            }
            """
        return try JSONDecoder.json5().decode(
            Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func makeTinyModel(
        seed: UInt64 = Fixture.modelSeed,
        tieWordEmbeddings: Bool = true,
        bits: Int = 8
    ) throws -> Gemma4TextModel {
        let config = try makeConfiguration(tieWordEmbeddings: tieWordEmbeddings)
        let model = withRandomState(MLXRandom.RandomState(seed: seed)) {
            Gemma4TextModel(config)
        }
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        quantize(model: model, groupSize: 64, bits: bits) { _, module in
            module is Embedding
        }
        model.train(false)
        eval(model)
        return model
    }

    /// Hidden rows equal to embedding rows `0..<rows`: each row's full-product
    /// argmax is its own vocabulary row with a large margin, so multi-row
    /// greedy certification is deterministic.
    private func embeddingRowHidden(_ model: Gemma4TextModel, rows: Int) throws -> MLXArray {
        let packed = try XCTUnwrap(model.model.embedTokens as? QuantizedEmbedding)
        let biases = try XCTUnwrap(packed.biases)
        let w = dequantized(
            packed.weight[0 ..< rows], scales: packed.scales[0 ..< rows],
            biases: biases[0 ..< rows], groupSize: 64, bits: 8, mode: .affine,
            dtype: .float32)
        let hidden = w.asType(.bfloat16).reshaped([rows, 1, Fixture.hiddenSize])
        eval(hidden)
        return hidden
    }

    private func syntheticHidden(rows: Int, seed: UInt64, scale: Float) -> MLXArray {
        let values =
            MLXRandom.normal(
                [rows, Fixture.hiddenSize], key: MLXRandom.key(seed)) * scale
        let hidden = values.asType(.bfloat16).reshaped([rows, 1, Fixture.hiddenSize])
        eval(hidden)
        return hidden
    }

    private func samplerNoise(rows: Int, vocab: Int, seed: UInt64) -> MLXArray {
        let uniform = MLXRandom.uniform(
            low: Float(0), high: Float(1), [rows, vocab], key: MLXRandom.key(seed))
        let noise = SamplerV2.exponentialNoise(fromUniform: uniform)
        eval(noise)
        return noise
    }

    private func reference(
        _ fullLogits: MLXArray, greedy: [Bool], temperature: MLXArray?, noise: MLXArray?
    ) -> (tokens: [Int32], flags: [Int32]) {
        let logits = fullLogits[0..., -1, 0...].asType(.float32)
        var chosen = argMax(logits, axis: -1).asType(.int32)
        if let noise {
            let x = temperature.map { logits / $0 } ?? logits
            let raced = argMax(softmax(x, axis: -1) / noise, axis: -1).asType(.int32)
            chosen = which(MLXArray(greedy), chosen, raced)
        }
        let flags = isNaN(sum(logits - logits, axes: [1])).asType(.int32)
        eval(chosen, flags)
        return (chosen.asArray(Int32.self), flags.asArray(Int32.self))
    }

    private struct DirectOutcome {
        let request: CBv2CertifiedTokenRequest
        let baselineLogits: MLXArray
        let returnedLogits: MLXArray
        let referenceTokens: [Int32]
        let referenceFlags: [Int32]
        let stats: Gemma4ModelCertifiedTokenStats.Snapshot
    }

    private func exerciseDirect(
        _ model: Gemma4TextModel, hidden: MLXArray, greedy: [Bool],
        temperature: Float?, noise: MLXArray?, multiRow: Bool, temperatureOption: Bool,
        forceFallback: Bool = false
    ) -> DirectOutcome {
        let rows = hidden.dim(0)
        let baseline = Gemma4CertifiedHeadGate.inOverrides(
            enabled: false, multiRow: multiRow, temperature: temperatureOption
        ) {
            let out = model.applyLMHead(hidden)
            eval(out)
            return out
        }
        let temperatureArg: MLXArray?
        if greedy.allSatisfy({ $0 }) {
            temperatureArg = nil
        } else if let temperature {
            let values = greedy.map { $0 ? Float(1) : temperature }
            temperatureArg = MLXArray(values).reshaped([rows, 1])
        } else {
            temperatureArg = nil
        }
        let request = CBv2CertifiedTokenRequest(
            vocabularySize: model.vocabularySize, greedy: greedy,
            temperature: temperatureArg, noise: noise)
        let stats = model.certifiedTokenStats
        stats.reset()
        let returned = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: multiRow, temperature: temperatureOption,
            forceFallback: forceFallback
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(request) {
                model.applyLMHead(hidden)
            }
        }
        eval(returned)
        if let tokens = request.tokens, let flags = request.nonFinite,
            let counts = request.candidateCounts
        {
            eval(tokens, flags, counts)
        }
        let full = Gemma4CertifiedHeadGate.inOverrides(
            enabled: false, multiRow: multiRow, temperature: temperatureOption
        ) {
            let out = model.applyLMHead(hidden)
            eval(out)
            return out
        }
        let expected = reference(full, greedy: greedy, temperature: temperatureArg, noise: noise)
        return DirectOutcome(
            request: request, baselineLogits: baseline, returnedLogits: returned,
            referenceTokens: expected.tokens, referenceFlags: expected.flags,
            stats: stats.snapshot)
    }

    private func expectSameBits(
        _ a: MLXArray, _ b: MLXArray, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.shape, b.shape, file: file, line: line)
        let xa = a.asType(.float32).reshaped([-1]).asArray(Float.self)
        let xb = b.asType(.float32).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(xa.count, xb.count, file: file, line: line)
        for i in 0 ..< min(xa.count, xb.count) {
            XCTAssertEqual(
                xa[i].bitPattern, xb[i].bitPattern, "element \(i)", file: file, line: line)
        }
    }

    // MARK: - Switches and default-off plumbing

    func testV2SwitchDefaultsKeysAndRowLimit() throws {
        XCTAssertEqual(
            Gemma4CertifiedHeadGate.multiRowKey,
            "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW")
        XCTAssertEqual(
            Gemma4CertifiedHeadGate.temperatureKey,
            "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE")
        XCTAssertFalse(Gemma4CertifiedHeadGate.parse(nil))
        XCTAssertFalse(Gemma4CertifiedHeadGate.parse("0"))
        Gemma4CertifiedHeadGate.inOverrides(
            enabled: false, multiRow: false, temperature: false, forceFallback: false
        ) {
            XCTAssertFalse(Gemma4CertifiedHeadGate.enabled)
            XCTAssertFalse(Gemma4CertifiedHeadGate.forceFallback)
            XCTAssertFalse(Gemma4CertifiedHeadGate.multiRowEnabled)
            XCTAssertFalse(Gemma4CertifiedHeadGate.temperatureEnabled)
            XCTAssertEqual(Gemma4CertifiedHeadGate.maxRows, 1)
        }
        Gemma4CertifiedHeadGate.$multiRowOverride.withValue(true) {
            XCTAssertTrue(Gemma4CertifiedHeadGate.multiRowEnabled)
            XCTAssertEqual(Gemma4CertifiedHeadGate.maxRows, 8)
        }
        Gemma4CertifiedHeadGate.$temperatureOverride.withValue(true) {
            XCTAssertTrue(Gemma4CertifiedHeadGate.temperatureEnabled)
        }
        XCTAssertEqual(
            Gemma4CertifiedHead.resolvedArchitecture(
                environment: ["MLX_METAL_GPU_ARCH": "applegpu_g17d13s"],
                deviceArchitecture: "applegpu_g15s"),
            "applegpu_g17d13s")
        XCTAssertEqual(
            Gemma4CertifiedHead.resolvedArchitecture(
                environment: [:], deviceArchitecture: "applegpu_g15s"),
            "applegpu_g15s")
    }

    func testQMVLimitParserMatchesMLXLastThreeCharactersAndCaps() throws {
        let cases: [(arch: String, columns: Int, vocab: Int, limit: Int)] = [
            ("applegpu_g17s", 2048, 2048, 33),
            ("applegpu_g17s", 4096, 4096, 25),
            ("applegpu_g17s", 2816, 262_144, 13),
            ("applegpu_g15s", 2048, 2048, 13),
            ("applegpu_g15s", 4096, 4096, 15),
            ("applegpu_g15s", 2816, 262_144, 13),
            ("applegpu_g13d", 2048, 2048, 32),
            ("applegpu_g13d", 4096, 4096, 18),
            ("applegpu_g13d", 2816, 262_144, 12),
            ("applegpu_g13s", 2048, 2048, 14),
            ("applegpu_g13s", 4096, 4096, 10),
            ("applegpu_g13s", 2816, 262_144, 7),
            ("applegpu_g13g", 2816, 262_144, 6),
            ("applegpu_g12s", 2048, 2048, 18),
            ("applegpu_g12s", 4096, 4096, 12),
            ("applegpu_g12s", 2816, 262_144, 10),
            // MLX parses only the last three characters: this forced value is
            // gen 13 class s (limit 7), not gen 17 class d (limit 12).
            ("applegpu_g17d13s", 2816, 262_144, 7),
            ("applegpu_g17d13s", 256, 512, 14),
        ]
        for c in cases {
            XCTAssertEqual(
                Gemma4CertifiedHead.qmvVectorLimit(
                    columns: c.columns, vocabulary: c.vocab, architecture: c.arch),
                c.limit, "\(c.arch) \(c.columns)x\(c.vocab)")
        }
        // Unrecognized/empty architectures fail closed for multi-row but keep
        // single row available (limit 2 > M=1).
        for arch in ["", "unknown", "applegpu_g"] {
            XCTAssertEqual(
                Gemma4CertifiedHead.qmvVectorLimit(
                    columns: 2816, vocabulary: 262_144, architecture: arch),
                2, arch)
            XCTAssertLessThan(
                1,
                Gemma4CertifiedHead.qmvVectorLimit(
                    columns: 2816, vocabulary: 262_144, architecture: arch))
            XCTAssertEqual(
                Gemma4CertifiedHead.safeBatchRows(
                    columns: 2816, vocabulary: 262_144, architecture: arch, isGPU: true),
                1, arch)
        }
        XCTAssertEqual(
            Gemma4CertifiedHead.safeBatchRows(
                columns: 2816, vocabulary: 262_144, architecture: "applegpu_g15s", isGPU: true),
            8)
        XCTAssertEqual(
            Gemma4CertifiedHead.safeBatchRows(
                columns: 2816, vocabulary: 262_144, architecture: "applegpu_g13s", isGPU: true),
            6)
        XCTAssertEqual(
            Gemma4CertifiedHead.safeBatchRows(
                columns: 2816, vocabulary: 262_144, architecture: "applegpu_g17d13s", isGPU: true),
            6)
        XCTAssertEqual(
            Gemma4CertifiedHead.safeBatchRows(
                columns: 2816, vocabulary: 4096, architecture: "applegpu_g15s", isGPU: true),
            7)
        XCTAssertEqual(
            Gemma4CertifiedHead.safeBatchRows(
                columns: 2816, vocabulary: 4104, architecture: "applegpu_g15s", isGPU: true),
            8)
        XCTAssertEqual(
            Gemma4CertifiedHead.safeBatchRows(
                columns: 2816, vocabulary: 262_144, architecture: "applegpu_g15s", isGPU: false),
            1)
        // Forced-env route mismatch: the odd architecture is gen 13 class s
        // (limit 7), so eight rows are rejected while six rows are allowed;
        // a normal gen 17 architecture allows eight rows for the same geometry.
        XCTAssertFalse(
            Gemma4CertifiedHead.exactStageRouteAllowed(
                rowCount: 8, columns: 2816, vocabulary: 262_144, paddedCount: 520,
                architecture: "applegpu_g17d13s"))
        XCTAssertTrue(
            Gemma4CertifiedHead.exactStageRouteAllowed(
                rowCount: 6, columns: 2816, vocabulary: 262_144, paddedCount: 520,
                architecture: "applegpu_g17d13s"))
        XCTAssertTrue(
            Gemma4CertifiedHead.exactStageRouteAllowed(
                rowCount: 8, columns: 2816, vocabulary: 262_144, paddedCount: 520,
                architecture: "applegpu_g17s"))
        XCTAssertFalse(
            Gemma4CertifiedHead.exactStageRouteAllowed(
                rowCount: 1, columns: 2816, vocabulary: 262_144, paddedCount: 64,
                architecture: "applegpu_g17s"), "multiple-of-64 padded width is rejected")
        XCTAssertFalse(
            Gemma4CertifiedHead.exactStageRouteAllowed(
                rowCount: 2, columns: 2816, vocabulary: 262_144, paddedCount: 520,
                architecture: "unknown"), "unknown architecture keeps only single row available")
        XCTAssertEqual(Gemma4CertifiedHead.gammaValue(columns: 2816).isFinite, true)
        XCTAssertLessThan(Gemma4CertifiedHead.gammaValue(columns: 2816), 1e-3)
        XCTAssertGreaterThan(Gemma4CertifiedHead.gammaValue(columns: 5376), 1e-3)
    }

    func testV2OptionsDefaultOffKeepV1SingleRowOnly() throws {
        try requireGPU()
        let model = try makeTinyModel()
        let hidden2 = syntheticHidden(rows: 2, seed: 40, scale: 0.7)
        let multi = exerciseDirect(
            model, hidden: hidden2, greedy: [true, true], temperature: nil, noise: nil,
            multiRow: false, temperatureOption: false)
        XCTAssertFalse(multi.request.isFulfilled)
        expectSameBits(multi.returnedLogits, multi.baselineLogits)
        XCTAssertEqual(multi.stats.offers, 1)
        XCTAssertEqual(multi.stats.fallbacks, 1)

        let hidden1 = syntheticHidden(rows: 1, seed: 41, scale: 0.7)
        let noise1 = samplerNoise(rows: 1, vocab: model.vocabularySize, seed: 42)
        let race = exerciseDirect(
            model, hidden: hidden1, greedy: [false], temperature: 0.7, noise: noise1,
            multiRow: false, temperatureOption: false)
        XCTAssertFalse(race.request.isFulfilled)
        expectSameBits(race.returnedLogits, race.baselineLogits)
        XCTAssertEqual(race.stats.offers, 1)
        XCTAssertEqual(race.stats.fallbacks, 1)

        let force = exerciseDirect(
            model, hidden: hidden1, greedy: [true], temperature: nil, noise: nil,
            multiRow: true, temperatureOption: true, forceFallback: true)
        XCTAssertFalse(force.request.isFulfilled)
        expectSameBits(force.returnedLogits, force.baselineLogits)
        XCTAssertEqual(force.stats.fallbacks, 1)
        XCTAssertFalse(model.certifiedHead.isBuilt)
    }

    func testFourBitEmbeddingIsIneligibleNoOpForV2Switches() throws {
        try requireGPU()
        let model = try makeTinyModel(bits: 4)
        let hidden = syntheticHidden(rows: 2, seed: 77, scale: 0.7)
        let baseline = Gemma4CertifiedHeadGate.inOverrides(
            enabled: false, multiRow: true, temperature: true
        ) {
            let out = model.applyLMHead(hidden)
            eval(out)
            return out
        }
        let request = CBv2CertifiedTokenRequest(
            vocabularySize: model.vocabularySize, greedy: [true, true],
            temperature: nil, noise: nil)
        let stats = model.certifiedTokenStats
        stats.reset()
        let returned = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: true, temperature: true
        ) {
            let support = model.cbv2SupportsCertifiedTokens
            XCTAssertFalse(support, "4-bit embedding must be ineligible")
            let out = CBv2CertifiedTokenRequest.$current.withValue(request) {
                model.applyLMHead(hidden)
            }
            eval(out)
            return out
        }
        eval(returned)
        XCTAssertFalse(request.isFulfilled, "gate-on 4-bit offer must fall back")
        let snapshot = stats.snapshot
        XCTAssertEqual(snapshot.offers, 1)
        XCTAssertEqual(snapshot.certified, 0)
        XCTAssertEqual(snapshot.fallbacks, 1)
        XCTAssertFalse(model.certifiedHead.isBuilt)
        XCTAssertEqual(model.certifiedHead.buildCount, 0)
        expectSameBits(returned, baseline)
    }

    // MARK: - Multi-row greedy

    func testMultiRowGreedyRowsTwoFourEightCertifyExactTokens() throws {
        try requireGPU()
        let model = try makeTinyModel()
        let maxRows = Gemma4CertifiedHead.safeBatchRows(
            columns: Fixture.hiddenSize, vocabulary: Fixture.vocabSize)
        #if canImport(Darwin)
        XCTExpectFailure(
            "Gemma 4 certified head: one-row limit prevents greedy certification; default off; 0.11.1",
            enabled: Self.isLimitedToOneRow, strict: true,
            issueMatcher: { issue in
                let text = issue.compactDescription
                return text.hasSuffix(" - tiny fixture must allow rows up to 8")
                    || text.hasSuffix(" - rows 2 must certify")
                    || text.hasSuffix(" - greedy certification count for rows 2")
                    || text.hasSuffix(" - greedy fallback count for rows 2")
                    || text.hasSuffix(" - missing greedy tokens for rows 2")
            })
        #endif
        XCTAssertGreaterThanOrEqual(maxRows, 8, "tiny fixture must allow rows up to 8")
        for rows in [2, 4, 8] {
            let hidden = try embeddingRowHidden(model, rows: rows)
            let outcome = exerciseDirect(
                model, hidden: hidden, greedy: Array(repeating: true, count: rows),
                temperature: nil, noise: nil, multiRow: true, temperatureOption: false)
            XCTAssertEqual(outcome.stats.offers, 1, "rows \(rows)")
            XCTAssertTrue(outcome.request.isFulfilled, "rows \(rows) must certify")
            XCTAssertEqual(
                outcome.stats.certified, 1, "greedy certification count for rows \(rows)")
            XCTAssertEqual(outcome.stats.fallbacks, 0, "greedy fallback count for rows \(rows)")
            let tokens = try XCTUnwrap(
                outcome.request.tokens, "missing greedy tokens for rows \(rows)"
            ).asArray(Int32.self)
            let flags = try XCTUnwrap(outcome.request.nonFinite).asArray(Int32.self)
            XCTAssertEqual(tokens.count, rows)
            XCTAssertEqual(tokens, outcome.referenceTokens, "rows \(rows)")
            XCTAssertEqual(flags, outcome.referenceFlags)
            XCTAssertEqual(flags, Array(repeating: 0, count: rows))
            XCTAssertEqual(try XCTUnwrap(outcome.request.candidateCounts).shape, [2])
            XCTAssertEqual(outcome.returnedLogits.shape, [rows, 1, 1])
            XCTAssertEqual(outcome.returnedLogits.dtype, .float32)
        }
        // Random batches either certify exactly or return the unchanged full
        // projection; a certified token is never wrong.
        for rows in [2, 4, 8] {
            for seed in UInt64(50) ... UInt64(57) {
                let hidden = syntheticHidden(rows: rows, seed: seed, scale: 0.7)
                let outcome = exerciseDirect(
                    model, hidden: hidden, greedy: Array(repeating: true, count: rows),
                    temperature: nil, noise: nil, multiRow: true, temperatureOption: false)
                XCTAssertEqual(outcome.stats.offers, 1)
                XCTAssertEqual(outcome.stats.certified + outcome.stats.fallbacks, 1)
                if outcome.request.isFulfilled {
                    let tokens = try XCTUnwrap(outcome.request.tokens).asArray(Int32.self)
                    XCTAssertEqual(tokens, outcome.referenceTokens)
                } else {
                    expectSameBits(outcome.returnedLogits, outcome.baselineLogits)
                }
            }
        }
    }

    // MARK: - Temperature-only race

    func testTemperatureRowsOneTwoFourCertifyAndMatchSampler() throws {
        try requireGPU()
        let model = try makeTinyModel()
        let maxRows = Gemma4CertifiedHead.safeBatchRows(
            columns: Fixture.hiddenSize, vocabulary: Fixture.vocabSize)
        #if canImport(Darwin)
        XCTExpectFailure(
            "Gemma 4 certified head: one-row limit prevents temperature certification; default off; 0.11.1",
            enabled: Self.isLimitedToOneRow, strict: true,
            issueMatcher: { issue in
                let text = issue.compactDescription
                return text.contains("tiny fixture must allow rows up to 8")
                    || (text.contains("certified zero")
                        && (text.contains("rows 2 T") || text.contains("rows 4 T")))
            })
        #endif
        XCTAssertGreaterThanOrEqual(maxRows, 8, "tiny fixture must allow rows up to 8")
        for rows in [1, 2, 4] {
            let hidden = try embeddingRowHidden(model, rows: rows)
            let multi = rows > 1
            for temperature: Float in [0.7, 1.0, 2.0] {
                var certified = 0
                for noiseSeed in UInt64(60) ... UInt64(67) {
                    let noise = samplerNoise(
                        rows: rows, vocab: model.vocabularySize, seed: noiseSeed)
                    let outcome = exerciseDirect(
                        model, hidden: hidden,
                        greedy: Array(repeating: false, count: rows),
                        temperature: temperature, noise: noise, multiRow: multi,
                        temperatureOption: true)
                    XCTAssertEqual(outcome.stats.offers, 1)
                    XCTAssertEqual(outcome.stats.certified + outcome.stats.fallbacks, 1)
                    if outcome.request.isFulfilled {
                        certified += 1
                        let tokens = try XCTUnwrap(outcome.request.tokens).asArray(Int32.self)
                        let flags = try XCTUnwrap(outcome.request.nonFinite).asArray(Int32.self)
                        XCTAssertEqual(
                            tokens, outcome.referenceTokens,
                            "rows \(rows) T \(temperature) seed \(noiseSeed)")
                        XCTAssertEqual(flags, outcome.referenceFlags)
                    } else {
                        expectSameBits(outcome.returnedLogits, outcome.baselineLogits)
                    }
                }
                XCTAssertGreaterThan(certified, 0, "rows \(rows) T \(temperature) certified zero")
            }
        }
    }

    func testMixedGreedyAndSampledRowsCertifyAndMatchReference() throws {
        try requireGPU()
        let model = try makeTinyModel()
        let greedy = [true, false, true, false]
        let hidden = try embeddingRowHidden(model, rows: greedy.count)
        var certified = 0
        for noiseSeed in UInt64(80) ... UInt64(88) {
            let noise = samplerNoise(
                rows: greedy.count, vocab: model.vocabularySize, seed: noiseSeed)
            let outcome = exerciseDirect(
                model, hidden: hidden, greedy: greedy, temperature: 0.7, noise: noise,
                multiRow: true, temperatureOption: true)
            XCTAssertEqual(outcome.stats.offers, 1)
            if outcome.request.isFulfilled {
                certified += 1
                let tokens = try XCTUnwrap(outcome.request.tokens).asArray(Int32.self)
                XCTAssertEqual(tokens, outcome.referenceTokens)
                XCTAssertEqual(
                    try XCTUnwrap(outcome.request.nonFinite).asArray(Int32.self),
                    outcome.referenceFlags)
            } else {
                expectSameBits(outcome.returnedLogits, outcome.baselineLogits)
            }
        }
        #if canImport(Darwin)
        XCTExpectFailure(
            "Gemma 4 certified head: mixed rows fail to certify; default off; 0.11.1",
            enabled: Self.isLimitedToOneRow, strict: true,
            issueMatcher: { $0.compactDescription.hasPrefix("XCTAssertGreaterThan failed") })
        #endif
        XCTAssertGreaterThan(certified, 0)
        // With the temperature sub-switch off, a mixed batch must fall back.
        let noise = samplerNoise(rows: greedy.count, vocab: model.vocabularySize, seed: 90)
        let off = exerciseDirect(
            model, hidden: hidden, greedy: greedy, temperature: 0.7, noise: noise,
            multiRow: true, temperatureOption: false)
        XCTAssertFalse(off.request.isFulfilled)
        expectSameBits(off.returnedLogits, off.baselineLogits)
        // Without the multi-row sub-switch, mixed rows>1 fall back too.
        let noMulti = exerciseDirect(
            model, hidden: hidden, greedy: greedy, temperature: 0.7, noise: noise,
            multiRow: false, temperatureOption: true)
        XCTAssertFalse(noMulti.request.isFulfilled)
        expectSameBits(noMulti.returnedLogits, noMulti.baselineLogits)
    }

    // MARK: - Guard rails / invalid inputs

    func testInvalidTemperatureNoiseShapeAndCapacityFallBack() throws {
        try requireGPU()
        let model = try makeTinyModel()
        let hidden1 = try embeddingRowHidden(model, rows: 1)
        let noise = samplerNoise(rows: 1, vocab: model.vocabularySize, seed: 100)
        // Non-positive / NaN temperature must fall back for a sampled row.
        for temperature: Float in [0, -1, .nan, .infinity] {
            let request = CBv2CertifiedTokenRequest(
                vocabularySize: model.vocabularySize, greedy: [false],
                temperature: MLXArray([temperature]).reshaped([1, 1]), noise: noise)
            let out = Gemma4CertifiedHeadGate.inOverrides(
                enabled: true, multiRow: true, temperature: true
            ) {
                CBv2CertifiedTokenRequest.$current.withValue(request) {
                    model.applyLMHead(hidden1)
                }
            }
            eval(out)
            XCTAssertFalse(request.isFulfilled, "temperature \(temperature)")
        }
        // Noise with a zero entry must fall back.
        let mask = MLXArray(
            (0 ..< model.vocabularySize).map { $0 == 3 ? Float(0) : Float(1) }
        ).reshaped([1, model.vocabularySize])
        let badNoise = noise.asType(.float32) * mask
        let badRequest = CBv2CertifiedTokenRequest(
            vocabularySize: model.vocabularySize, greedy: [false],
            temperature: MLXArray([Float(0.7)]).reshaped([1, 1]), noise: badNoise)
        let badOut = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: true, temperature: true
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(badRequest) {
                model.applyLMHead(hidden1)
            }
        }
        eval(badOut)
        XCTAssertFalse(badRequest.isFulfilled)
        // Wrong noise shape falls back.
        let wrongNoise = samplerNoise(rows: 1, vocab: 64, seed: 101)
        let shapeRequest = CBv2CertifiedTokenRequest(
            vocabularySize: model.vocabularySize, greedy: [false],
            temperature: MLXArray([Float(0.7)]).reshaped([1, 1]), noise: wrongNoise)
        let shapeOut = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: true, temperature: true
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(shapeRequest) {
                model.applyLMHead(hidden1)
            }
        }
        eval(shapeOut)
        XCTAssertFalse(shapeRequest.isFulfilled)

        // A candidate-capacity overflow falls back rather than truncating.
        let embedding = try XCTUnwrap(model.model.embedTokens as? QuantizedEmbedding)
        let tiny = try Gemma4CertifiedHead(
            embedding: embedding, softcap: 30, candidateCapacity: 8,
            softcapTransform: nil)
        let zeroHidden = MLXArray.zeros(hidden1.shape, dtype: .bfloat16)
        let selection = tiny.select(
            zeroHidden[0..., 0, 0...], greedy: [true], temperature: nil, noise: nil)
        XCTAssertFalse(selection.certified)
        XCTAssertGreaterThanOrEqual(tiny.statistics.fallbacks, 1)
    }

    func testTemperatureNoiseBoundariesAndZeroHiddenTieAreSafe() throws {
        try requireGPU()
        let model = try makeTinyModel()
        let hidden = try embeddingRowHidden(model, rows: 1)
        let noise = samplerNoise(rows: 1, vocab: model.vocabularySize, seed: 111)
        for temperature: Float in [1e-5, 1.00001e-5, 0.5] {
            let outcome = exerciseDirect(
                model, hidden: hidden, greedy: [false], temperature: temperature,
                noise: noise, multiRow: false, temperatureOption: true)
            XCTAssertEqual(outcome.stats.offers, 1)
            if outcome.request.isFulfilled {
                XCTAssertEqual(
                    try XCTUnwrap(outcome.request.tokens).asArray(Int32.self),
                    outcome.referenceTokens)
            } else {
                expectSameBits(outcome.returnedLogits, outcome.baselineLogits)
            }
        }
        for boundary: Float in [Float(0x1p-33), Float(0x1p24)] {
            var host = [Float](repeating: 1, count: model.vocabularySize)
            host[0] = boundary
            let boundaryNoise = MLXArray(host).reshaped([1, model.vocabularySize])
            eval(boundaryNoise)
            let outcome = exerciseDirect(
                model, hidden: hidden, greedy: [false], temperature: 0.5,
                noise: boundaryNoise, multiRow: false, temperatureOption: true)
            XCTAssertEqual(outcome.stats.offers, 1)
            if outcome.request.isFulfilled {
                XCTAssertEqual(
                    try XCTUnwrap(outcome.request.tokens).asArray(Int32.self),
                    outcome.referenceTokens, "boundary noise \(boundary)")
            } else {
                expectSameBits(outcome.returnedLogits, outcome.baselineLogits)
            }
        }
        for bad: Float in [Float(0x1p-34), Float(0x1p25)] {
            var host = [Float](repeating: 1, count: model.vocabularySize)
            host[0] = bad
            let badNoise = MLXArray(host).reshaped([1, model.vocabularySize])
            eval(badNoise)
            let request = CBv2CertifiedTokenRequest(
                vocabularySize: model.vocabularySize, greedy: [false],
                temperature: MLXArray([Float(0.7)]).reshaped([1, 1]), noise: badNoise)
            let out = Gemma4CertifiedHeadGate.inOverrides(
                enabled: true, multiRow: false, temperature: true
            ) {
                CBv2CertifiedTokenRequest.$current.withValue(request) {
                    model.applyLMHead(hidden)
                }
            }
            eval(out)
            XCTAssertFalse(request.isFulfilled, "out-of-range noise \(bad) must fall back")
        }
        let zero = MLXArray.zeros(hidden.shape, dtype: .bfloat16)
        let tieRequest = CBv2CertifiedTokenRequest(
            vocabularySize: model.vocabularySize, greedy: [true], temperature: nil, noise: nil)
        let tieOut = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(tieRequest) {
                model.applyLMHead(zero)
            }
        }
        eval(tieOut)
        XCTAssertFalse(tieRequest.isFulfilled, "zero-hidden tie must fall back")
    }

    // MARK: - Exact-stage bit equality and padded layouts

    func testExactStageRawBitsEqualFullProjectionAcrossRowsAndPadding() throws {
        try requireGPU()
        let model = try makeTinyModel()
        let embedding = try XCTUnwrap(model.model.embedTokens as? QuantizedEmbedding)
        let biases = try XCTUnwrap(embedding.biases)
        let head = try Gemma4CertifiedHead(embedding: embedding, softcap: 30)
        let vocab = Fixture.vocabSize
        let candidateSets: [[Int32]] = [
            [0],
            [3, 17, 31, 64, 127, 200, 255],
            Array(Int32(0) ..< Int32(63)),
            Array(Int32(0) ..< Int32(64)),
            Array(Int32(0) ..< Int32(vocab)),
        ]
        #if canImport(Darwin)
        XCTExpectFailure(
            "Gemma 4 certified head: exact stage unavailable for multi-row projection; default off; 0.11.1",
            enabled: Self.isLimitedToOneRow, strict: true,
            issueMatcher: {
                $0.compactDescription.contains("XCTUnwrap failed")
                    && $0.compactDescription.contains("paddedIds")
            })
        #endif
        for rows in 1 ... 8 {
            let hidden3D = try embeddingRowHidden(model, rows: rows)
            let hidden2D = hidden3D[0..., 0, 0...]
            let fullRaw = quantizedMM(
                hidden3D, embedding.weight, scales: embedding.scales, biases: biases,
                transpose: true, groupSize: 64, bits: 8, mode: .affine
            ).reshaped([rows, vocab])
            let fullBits = fullRaw.view(dtype: .uint16).asArray(UInt16.self)
            XCTAssertEqual(fullBits.count, rows * vocab)
            for ids in candidateSets {
                let exact = try XCTUnwrap(
                    head.exactStageRawLogitsForTesting(hidden2D, ids: ids))
                XCTAssertEqual(exact.paddedIds.count % 8, 0)
                if ids.count % 64 == 0 {
                    XCTAssertEqual(
                        exact.paddedIds.count, ids.count + 8, "64-row pad keeps N %64 == 8")
                    XCTAssertEqual(exact.paddedIds.count % 64, 8)
                } else if ids.count % 8 == 0 {
                    XCTAssertEqual(exact.paddedIds.count, ids.count, "already multiple of 8")
                    XCTAssertNotEqual(exact.paddedIds.count % 64, 0)
                } else {
                    XCTAssertEqual(exact.paddedIds.count % 8, 0)
                    XCTAssertNotEqual(exact.paddedIds.count % 64, 0)
                }
                let exactBits = exact.raw.view(dtype: .uint16).asArray(UInt16.self)
                XCTAssertEqual(exactBits.count, rows * exact.paddedIds.count)
                for r in 0 ..< rows {
                    for (pos, id) in ids.enumerated() {
                        XCTAssertEqual(
                            exactBits[r * exact.paddedIds.count + pos],
                            fullBits[r * vocab + Int(id)],
                            "rows \(rows) id \(id) pos \(pos)")
                    }
                }
            }
        }
    }

    // MARK: - Engine integration (multi-row + sampled through EngineV2)

    fileprivate final class Harness: CBv2SteppableModel, CBv2CertifiedTokenModel {
        let model: Gemma4TextModel
        let enabled: Bool
        let multiRow: Bool
        let temperature: Bool

        init(
            _ model: Gemma4TextModel, enabled: Bool, multiRow: Bool = false,
            temperature: Bool = false
        ) {
            self.model = model
            self.enabled = enabled
            self.multiRow = multiRow
            self.temperature = temperature
        }

        var cbv2SupportsCertifiedTokens: Bool {
            let gate = Gemma4CertifiedHeadGate.inOverrides(
                enabled: enabled, multiRow: multiRow, temperature: temperature
            ) { model.cbv2SupportsCertifiedTokens }
            return gate
        }

        var cbv2CertifiedVocabularySize: Int { model.vocabularySize }

        func cbv2WarmCertifiedTokens() {
            Gemma4CertifiedHeadGate.inOverrides(
                enabled: enabled, multiRow: multiRow, temperature: temperature
            ) {
                model.cbv2WarmCertifiedTokens()
            }
        }

        func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
            let kv = caches.map { $0 as! any KVCache }
            return Gemma4CertifiedHeadGate.inOverrides(
                enabled: enabled, multiRow: multiRow, temperature: temperature
            ) {
                model(tokens, cache: kv)
            }
        }
    }

    private func runEngine(
        model: Gemma4TextModel, enabled: Bool, multiRow: Bool, temperature: Bool,
        requests: [CBv2Request]
    ) async throws -> (tokens: [[Int]], certifiedSteps: Int, certifiedRows: Int) {
        let stats = model.certifiedTokenStats
        stats.reset()
        let kinds = model.cbv2LayerKinds
        let harness = Harness(
            model, enabled: enabled, multiRow: multiRow, temperature: temperature)
        let engine = EngineV2(
            model: harness,
            layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 28)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 11),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 256, prefillChunkSize: 16,
                maxWaiting: 16, enablePrefixCache: false),
            reasoningBudgetsEnabled: true)
        var streams: [AsyncStream<CBv2Event>] = []
        for request in requests {
            var request = request
            request.prefixCacheEnabled = false
            streams.append(try engine.submit(request))
        }
        var outputs: [[Int]] = []
        for stream in streams {
            let collected = await cbv2SchedCollect(stream, timeoutSeconds: 120)
            outputs.append(collected.tokens)
        }
        let steps = engine.certifiedTokenSteps
        let rows = engine.certifiedTokenRows
        await engine.shutdown()
        return (outputs, steps, rows)
    }

    private func engineRequests(
        rows: Int, temperature: Float, seed: UInt64? = nil, maxTokens: Int = 12
    ) -> [CBv2Request] {
        let prompts: [[Int]] = [
            [5, 17, 29, 41, 53], [3, 7, 11, 19, 23, 31, 43, 59],
            [100, 200, 300, 400, 500], [9, 27, 45, 63],
        ]
        return (0 ..< rows).map { index in
            CBv2Request(
                id: CBv2RequestID(UInt64(index + 1)), promptTokens: prompts[index % prompts.count],
                sampling: CBv2SamplingParams(
                    temperature: temperature, seed: seed.map { $0 &+ UInt64(index) }),
                maxTokens: maxTokens)
        }
    }

    func testEngineMultiRowGreedyAndTemperedRowsMatchParentTokens() async throws {
        try requireGPU()
        let model = try makeTinyModel()
        // Multi-row greedy (rows 4) certifies and matches the parent run.
        let greedyParent = try await runEngine(
            model: model, enabled: false, multiRow: true, temperature: false,
            requests: engineRequests(rows: 4, temperature: 0))
        let greedyCertified = try await runEngine(
            model: model, enabled: true, multiRow: true, temperature: false,
            requests: engineRequests(rows: 4, temperature: 0))
        XCTAssertEqual(greedyCertified.tokens, greedyParent.tokens)
        #if canImport(Darwin)
        XCTExpectFailure(
            "Gemma 4 certified head: engine certifies no multi-row greedy steps; default off; 0.11.1",
            enabled: Self.isLimitedToOneRow, strict: true,
            issueMatcher: { issue in
                let text = issue.compactDescription
                return text.hasSuffix(" - engine must certify greedy steps")
                    || text.hasSuffix(" - engine must certify multi-row steps, not only solo rows")
            })
        #endif
        XCTAssertGreaterThan(greedyCertified.certifiedSteps, 0, "engine must certify greedy steps")
        XCTAssertGreaterThan(
            greedyCertified.certifiedRows, greedyCertified.certifiedSteps,
            "engine must certify multi-row steps, not only solo rows")

        // Sampled rows (rows 2, T=0.7 fixed seeds) certify with TEMPERATURE=1
        // and match the parent's per-request token streams.
        let raceParent = try await runEngine(
            model: model, enabled: false, multiRow: true, temperature: true,
            requests: engineRequests(rows: 2, temperature: 0.7, seed: 9))
        let raceCertified = try await runEngine(
            model: model, enabled: true, multiRow: true, temperature: true,
            requests: engineRequests(rows: 2, temperature: 0.7, seed: 9))
        XCTAssertEqual(raceCertified.tokens, raceParent.tokens)
        XCTAssertGreaterThan(raceCertified.certifiedSteps, 0)
        XCTAssertGreaterThanOrEqual(raceCertified.certifiedRows, 2)
    }
}

extension Gemma4CertifiedHeadGate {
    /// Task-local override scope shared by v2 tests.
    static func inOverrides<T>(
        enabled: Bool, multiRow: Bool, temperature: Bool, forceFallback: Bool = false,
        _ body: () throws -> T
    ) rethrows -> T {
        try Gemma4CertifiedHeadGate.$enabledOverride.withValue(enabled) {
            try Gemma4CertifiedHeadGate.$forceFallbackOverride.withValue(forceFallback) {
                try Gemma4CertifiedHeadGate.$multiRowOverride.withValue(multiRow) {
                    try Gemma4CertifiedHeadGate.$temperatureOverride.withValue(temperature) {
                        try body()
                    }
                }
            }
        }
    }
}

/// Real-model v2 measurement class for `benchmarks/gemma4-certified-lm-head-v2.sh`.
/// Opt-in: requires `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` and a local 8-bit
/// Gemma 4 model directory. One fresh test process per ABBA cell.
final class Gemma4CertifiedHeadRealModelV2Tests: XCTestCase {

    private var environment: [String: String] = [:]

    override func setUpWithError() throws {
        try super.setUpWithError()
        environment = ProcessInfo.processInfo.environment
        guard environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1" else {
            throw XCTSkip(
                "Requires the exclusive native GPU lane (DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1)")
        }
        guard let path = environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL"],
            !path.isEmpty, FileManager.default.fileExists(atPath: path)
        else {
            throw XCTSkip(
                "set DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL to a local Gemma 4 model directory")
        }
    }

    func testRealModelABBAReceiptV2() async throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu,
            "certified head kernels require the GPU")
        let mode = environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MODE"] ?? "certified"
        guard mode == "baseline" || mode == "certified" || mode == "fallback" else {
            XCTFail("unknown bench mode: \(mode)")
            return
        }
        let rows = Int(environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_ROWS"] ?? "") ?? 1
        let benchTemperature =
            environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_TEMPERATURE"] == "1"
        let benchMultiRow = environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MULTI_ROW"] == "1"
        if let benchConfig = environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_CONFIG"],
            !benchConfig.isEmpty
        {
            let expected: (rows: Int, temperature: Bool, multiRow: Bool)
            switch benchConfig {
            case "greedy-r1": expected = (1, false, false)
            case "greedy-r2": expected = (2, false, true)
            case "greedy-r3": expected = (3, false, true)
            case "greedy-r4": expected = (4, false, true)
            case "greedy-r8": expected = (8, false, true)
            case "temp-r1": expected = (1, true, false)
            case "temp-r3": expected = (3, true, true)
            case "temp-r4": expected = (4, true, true)
            case "fallback-r1": expected = (1, false, false)
            default:
                XCTFail("unknown BENCH_CONFIG: \(benchConfig)")
                expected = (rows, benchTemperature, benchMultiRow)
            }
            XCTAssertEqual(rows, expected.rows, "BENCH_CONFIG rows")
            XCTAssertEqual(benchTemperature, expected.temperature, "BENCH_CONFIG temperature")
            XCTAssertEqual(benchMultiRow, expected.multiRow, "BENCH_CONFIG multi-row")
        }
        let seed = UInt64(environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_SEED"] ?? "") ?? 1729
        guard seed <= UInt64(Int.max) else {
            XCTFail("bench seed too large for JSON integer")
            return
        }
        let steps = Int(environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_STEPS"] ?? "") ?? 128
        let promptTokens =
            Int(environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_PROMPT_TOKENS"] ?? "") ?? 64
        let sampledSteps = min(steps, 64)
        let gateEnabled = Gemma4CertifiedHeadGate.enabledInProcess
        XCTAssertFalse(Gemma4BatchDecodeFrame.enabled, "framed decode vetoes certification")
        let forceFallback = Gemma4CertifiedHeadGate.forceFallbackInProcess
        let multiRowEnabled = Gemma4CertifiedHeadGate.multiRowInProcess
        let temperatureEnabled = Gemma4CertifiedHeadGate.temperatureInProcess
        if mode == "baseline" {
            XCTAssertFalse(gateEnabled, "baseline cell env gate must be off")
            XCTAssertFalse(forceFallback)
            XCTAssertFalse(multiRowEnabled)
            XCTAssertFalse(temperatureEnabled)
        } else if mode == "fallback" {
            XCTAssertTrue(gateEnabled, "fallback cell env gate must be on")
            XCTAssertTrue(forceFallback, "fallback cell env force-fallback must be on")
            XCTAssertFalse(multiRowEnabled)
            XCTAssertFalse(temperatureEnabled)
        } else {
            XCTAssertTrue(gateEnabled, "certified cell env gate must be on")
            XCTAssertFalse(forceFallback)
            XCTAssertEqual(multiRowEnabled, benchMultiRow)
            XCTAssertEqual(temperatureEnabled, benchTemperature)
        }
        guard let path = environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL"] else {
            throw XCTSkip("set DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL")
        }
        let directory = URL(fileURLWithPath: path)
        let container = try await LLMModelFactory.shared.loadContainer(
            from: directory, using: #huggingFaceTokenizerLoader())
        let json = try await container.perform {
            (context: ModelContext) async throws -> String in
            let textModel = try gemma4V2TextModel(from: context.model)
            let vocab = textModel.vocabularySize
            let kinds = textModel.cbv2LayerKinds
            let prompt = gemma4V2SyntheticPrompt(
                length: promptTokens, seed: seed, vocabSize: vocab)
            let harness = Gemma4V2RealHarness(textModel)
            textModel.certifiedTokenStats.reset()
            MLX.Memory.peakMemory = 0
            let engine = gemma4V2RealEngine(model: harness, layerKinds: kinds)
            let greedyRequests = (0 ..< rows).map { index in
                CBv2Request(
                    id: CBv2RequestID(UInt64(9001 + index)), promptTokens: prompt,
                    sampling: CBv2SamplingParams(temperature: 0),
                    maxTokens: steps, prefixCacheEnabled: false)
            }
            let greedyRun = try await gemma4V2RunBatch(engine: engine, requests: greedyRequests)
            let greedySnapshot = textModel.certifiedTokenStats.snapshot
            let greedySteps = engine.certifiedTokenSteps
            let greedyCertifiedRows = engine.certifiedTokenRows
            let greedyCandidates = harness.takeTelemetry()
            textModel.certifiedTokenStats.reset()
            let sampledRequests = (0 ..< rows).map { index in
                CBv2Request(
                    id: CBv2RequestID(UInt64(9101 + index)), promptTokens: prompt,
                    sampling: CBv2SamplingParams(
                        temperature: 0.7, seed: seed &+ UInt64(index)),
                    maxTokens: sampledSteps, prefixCacheEnabled: false)
            }
            let sampledRun = try await gemma4V2RunBatch(engine: engine, requests: sampledRequests)
            let sampledSnapshot = textModel.certifiedTokenStats.snapshot
            let totalSteps = engine.certifiedTokenSteps
            let totalRows = engine.certifiedTokenRows
            let candidateTelemetry = harness.takeTelemetry()
            let allCandidatesLast = candidateTelemetry.last
            let allCandidatesSum =
                greedyCandidates.sum + candidateTelemetry.sum
            let peakMemory = MLX.Memory.peakMemory
            let builds = textModel.certifiedHead.buildCount
            let snapshot = Gemma4ModelCertifiedTokenStats.Snapshot(
                offers: greedySnapshot.offers + sampledSnapshot.offers,
                certified: greedySnapshot.certified + sampledSnapshot.certified,
                fallbacks: greedySnapshot.fallbacks + sampledSnapshot.fallbacks)
            let support = textModel.cbv2SupportsCertifiedTokens
            let packedEmbedding = textModel.model.embedTokens as? QuantizedEmbedding
            let embeddingQuantized = packedEmbedding != nil
            let embeddingBits = packedEmbedding?.bits ?? 0
            let embeddingGroupSize = packedEmbedding?.groupSize ?? 0
            let geometrySupported = textModel.certifiedHeadGeometrySupported
            let expectedGeometry =
                embeddingQuantized && embeddingBits == 8 && embeddingGroupSize == 64
            XCTAssertEqual(
                geometrySupported, expectedGeometry,
                "geometry predicate must match embedding bits/group")
            if mode == "baseline" {
                XCTAssertFalse(support, "baseline gate must be off")
            } else {
                XCTAssertEqual(
                    support, geometrySupported, "gate-on support must match geometry")
            }
            await engine.shutdown()

            let greedyTokens = greedyRun.rows.map(\.tokens)
            let sampledTokens = sampledRun.rows.map(\.tokens)
            for tokens in greedyTokens {
                XCTAssertFalse(tokens.isEmpty, "greedy row produced tokens")
            }
            for tokens in sampledTokens {
                XCTAssertFalse(tokens.isEmpty, "sampled row produced tokens")
            }
            let greedyMetrics = gemma4V2Metrics(greedyRun)
            let sampledMetrics = gemma4V2Metrics(sampledRun)
            if mode == "certified", rows == 3 {
                XCTAssertTrue(support, "B3 qualification needs eligible tied 8-bit weights")
            }
            if mode == "certified", rows > 1, support {
                // This engine is isolated to `rows` requests. The maximum possible
                // certified row count proves every successful step used that shape.
                func requireFullBatch(
                    _ stats: Gemma4ModelCertifiedTokenStats.Snapshot,
                    _ count: Int, _ acceptedRows: Int
                ) {
                    XCTAssertGreaterThan(stats.offers, 0)
                    XCTAssertEqual(stats.fallbacks, 0)
                    XCTAssertEqual(stats.certified, stats.offers)
                    XCTAssertEqual(count, stats.certified)
                    XCTAssertEqual(acceptedRows, rows * count)
                }
                requireFullBatch(greedySnapshot, greedySteps, greedyCertifiedRows)
                if benchTemperature {
                    requireFullBatch(
                        sampledSnapshot, totalSteps - greedySteps, totalRows - greedyCertifiedRows)
                }
            }
            if mode == "baseline" {
                XCTAssertFalse(support, "baseline must not claim support")
                XCTAssertEqual(totalSteps, 0, "baseline must not certify")
                XCTAssertEqual(snapshot.offers, 0)
                XCTAssertEqual(builds, 0)
            } else if !geometrySupported {
                XCTAssertFalse(support, "unsupported geometry must not claim support")
                XCTAssertEqual(totalSteps, 0, "unsupported geometry must not certify")
                XCTAssertEqual(greedySteps, 0)
                XCTAssertEqual(greedyCertifiedRows, 0)
                XCTAssertEqual(greedySnapshot.offers, 0)
                XCTAssertEqual(greedySnapshot.certified, 0)
                XCTAssertEqual(greedySnapshot.fallbacks, 0)
                XCTAssertEqual(sampledSnapshot.offers, 0)
                XCTAssertEqual(sampledSnapshot.certified, 0)
                XCTAssertEqual(sampledSnapshot.fallbacks, 0)
                XCTAssertEqual(builds, 0)
                XCTAssertFalse(textModel.certifiedHead.isBuilt)
            } else if mode == "certified" {
                XCTAssertTrue(support)
                XCTAssertGreaterThan(greedySteps, 0, "certified cell greedy must certify")
                XCTAssertGreaterThan(greedySnapshot.certified, 0)
                if rows > 1 {
                    XCTAssertGreaterThan(
                        greedyCertifiedRows, greedySteps,
                        "multi-row greedy cell must certify multi-row steps")
                }
                if benchTemperature {
                    XCTAssertGreaterThan(
                        totalSteps - greedySteps, 0,
                        "temperature cell sampled run must certify")
                    let sampledStepsCertified = totalSteps - greedySteps
                    let sampledRowsCertified = totalRows - greedyCertifiedRows
                    XCTAssertGreaterThan(sampledRowsCertified, 0)
                    if rows > 1 {
                        XCTAssertGreaterThan(
                            sampledRowsCertified, sampledStepsCertified,
                            "multi-row sampled cell must certify multi-row steps")
                    }
                } else {
                    XCTAssertEqual(
                        totalSteps - greedySteps, 0,
                        "TEMPERATURE=0 must not certify sampled rows")
                    XCTAssertEqual(sampledSnapshot.certified, 0)
                }
            } else if mode == "fallback" {
                XCTAssertTrue(support)
                XCTAssertEqual(totalSteps, 0, "force-fallback must not certify")
                XCTAssertEqual(snapshot.certified, 0)
                XCTAssertGreaterThan(snapshot.offers, 0)
                XCTAssertEqual(snapshot.offers, snapshot.fallbacks)
                XCTAssertEqual(builds, 0)
            }
            let receipt: [String: Any] = [
                "schema_version": 2,
                "mode": mode,
                "seed": Int(seed),
                "rows": rows,
                "bench_temperature": benchTemperature,
                "multi_row": benchMultiRow,
                "gate_enabled": gateEnabled,
                "force_fallback": forceFallback,
                "certified_support": support,
                "embedding_quantized": embeddingQuantized,
                "embedding_bits": embeddingBits,
                "embedding_group_size": embeddingGroupSize,
                "head_geometry_supported": geometrySupported,
                "multi_row_enabled": multiRowEnabled,
                "temperature_enabled": temperatureEnabled,
                "prompt_tokens": prompt.count,
                "steps": steps,
                "sampled_steps": sampledSteps,
                "greedy_rows_tokens": greedyTokens,
                "sampled_rows_tokens": sampledTokens,
                "greedy_rows_token_hashes": greedyTokens.map(gemma4V2TokenHash),
                "sampled_rows_token_hashes": sampledTokens.map(gemma4V2TokenHash),
                "greedy_token_count": greedyTokens.reduce(0) { $0 + $1.count },
                "sampled_token_count": sampledTokens.reduce(0) { $0 + $1.count },
                "greedy_decode_tps": greedyMetrics.aggregateTPS,
                "greedy_per_row_decode_tps": greedyMetrics.perRowTPS,
                "greedy_decode_steps_per_second": greedyMetrics.stepsPerSecond,
                "sampled_decode_tps": sampledMetrics.aggregateTPS,
                "sampled_per_row_decode_tps": sampledMetrics.perRowTPS,
                "sampled_decode_steps_per_second": sampledMetrics.stepsPerSecond,
                "greedy_certified_steps": greedySteps,
                "greedy_certified_rows": greedyCertifiedRows,
                "sampled_certified_steps": totalSteps - greedySteps,
                "sampled_certified_rows": totalRows - greedyCertifiedRows,
                "greedy_offers": greedySnapshot.offers,
                "greedy_certified": greedySnapshot.certified,
                "greedy_fallbacks": greedySnapshot.fallbacks,
                "sampled_offers": sampledSnapshot.offers,
                "sampled_certified": sampledSnapshot.certified,
                "sampled_fallbacks": sampledSnapshot.fallbacks,
                "certified_steps": totalSteps,
                "certified_rows": totalRows,
                "offers": snapshot.offers,
                "certified": snapshot.certified,
                "fallbacks": snapshot.fallbacks,
                "head_builds": builds,
                "head_built": textModel.certifiedHead.isBuilt,
                "mlx_peak_memory_bytes": Int(peakMemory),
                "candidate_rows_last": allCandidatesLast,
                "candidate_rows_sum": allCandidatesSum,
            ]
            let data = try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys])
            return String(decoding: data, as: UTF8.self)
        }
        print("GEMMA4_CERTIFIED_HEAD_RECEIPT \(json)")
    }
}

/// Test-only wrapper forwarding the certified seam with per-run telemetry.
private final class Gemma4V2RealHarness: CBv2SteppableModel, CBv2CertifiedTokenModel,
    CBv2DecodeCommandBufferLimitsProviding, CBv2PackedPrefillSteppableModel
{
    let model: Gemma4TextModel
    private let lock = NSLock()
    private var pendingCounts: [MLXArray] = []

    init(_ model: Gemma4TextModel) { self.model = model }

    private func withGate<T>(_ body: () throws -> T) rethrows -> T {
        try Gemma4CertifiedHeadGate.inOverrides(
            enabled: Gemma4CertifiedHeadGate.enabledInProcess,
            multiRow: Gemma4CertifiedHeadGate.multiRowInProcess,
            temperature: Gemma4CertifiedHeadGate.temperatureInProcess,
            forceFallback: Gemma4CertifiedHeadGate.forceFallbackInProcess, body)
    }

    var cbv2SupportsCertifiedTokens: Bool {
        withGate { model.cbv2SupportsCertifiedTokens }
    }
    var cbv2CertifiedVocabularySize: Int { model.cbv2CertifiedVocabularySize }
    func cbv2WarmCertifiedTokens() { withGate { model.cbv2WarmCertifiedTokens() } }
    var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        model.decodeCommandBufferLimits
    }
    var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        model.speculativeCommandBufferLimits
    }
    var supportsPackedPrefill: Bool { model.cbv2SupportsPackedPrefill }
    var supportsPackedMultimodalPrefill: Bool { false }

    func prefill(
        tokens: MLXArray, inputEmbeddings: MLXArray?, caches: [CBv2AttendingLayerCache],
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        withGate {
            model.cbv2Prefill(
                tokens, inputEmbedding: inputEmbeddings,
                cache: caches.map { $0 as! any KVCache }, requirement: requirement)
        }
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        let out = withGate {
            model.cbv2BatchDecodeFrame(tokens: tokens) {
                model(tokens, cache: caches.map { $0 as! any KVCache })
            }
        }
        if let request = CBv2CertifiedTokenRequest.current, request.isFulfilled,
            let counts = request.candidateCounts
        {
            // Retain without syncing; takeTelemetry() reads after timing.
            lock.withLock { pendingCounts.append(counts) }
        }
        return out
    }

    func takeTelemetry() -> (last: Int, sum: Int) {
        let arrays = lock.withLock { () -> [MLXArray] in
            let snapshot = pendingCounts
            pendingCounts.removeAll()
            return snapshot
        }
        guard !arrays.isEmpty else { return (0, 0) }
        let values = concatenated(arrays, axis: 0).asArray(UInt32.self)
        var last = 0
        var sum = 0
        var index = 0
        while index + 1 < values.count {
            let exacted = Int(values[index])
            last = exacted
            sum += exacted
            index += 2
        }
        return (last, sum)
    }
}

private struct Gemma4V2RowTiming: Sendable {
    var tokens: [Int]
    var first: Double
    var last: Double
    var finishReason: CBv2FinishReason?
}

private struct Gemma4V2RunTiming: Sendable {
    var rows: [Gemma4V2RowTiming]
    var wallSeconds: Double
}

private struct Gemma4V2Metrics: Sendable {
    var aggregateTPS: Double
    var perRowTPS: Double
    var stepsPerSecond: Double
}

private func gemma4V2Metrics(_ run: Gemma4V2RunTiming) -> Gemma4V2Metrics {
    let rows = run.rows
    guard !rows.isEmpty else {
        return Gemma4V2Metrics(aggregateTPS: 0, perRowTPS: 0, stepsPerSecond: 0)
    }
    let firsts = rows.map(\.first).filter { $0 > 0 }
    let lasts = rows.map(\.last).filter { $0 > 0 }
    guard let minFirst = firsts.min(), let maxLast = lasts.max(), maxLast > minFirst else {
        return Gemma4V2Metrics(aggregateTPS: 0, perRowTPS: 0, stepsPerSecond: 0)
    }
    let decodeSeconds = maxLast - minFirst
    let perRowRates: [Double] = rows.compactMap { row in
        guard row.tokens.count > 1, row.last > row.first else { return nil }
        return Double(row.tokens.count - 1) / (row.last - row.first)
    }
    let sorted = perRowRates.sorted()
    let median = sorted.isEmpty ? 0 : sorted[sorted.count / 2]
    let totalSteps = rows.reduce(0) { $0 + max(0, $1.tokens.count - 1) }
    let maxSteps = rows.map { max(0, $0.tokens.count - 1) }.max() ?? 0
    return Gemma4V2Metrics(
        aggregateTPS: Double(totalSteps) / decodeSeconds,
        perRowTPS: median,
        stepsPerSecond: Double(maxSteps) / decodeSeconds)
}

private func gemma4V2TextModel(from model: any LanguageModel) throws -> Gemma4TextModel {
    if let wrapper = model as? Gemma4Model { return wrapper.textModel }
    if let direct = model as? Gemma4TextModel { return direct }
    throw NSError(
        domain: "Gemma4CertifiedHeadRealModelV2Tests", code: 1,
        userInfo: [
            NSLocalizedDescriptionKey:
                "loaded model is not Gemma4Model/Gemma4TextModel: \(type(of: model))"
        ])
}

private func gemma4V2RealEngine(
    model: CBv2SteppableModel, layerKinds: [CBv2LayerKind], kvBytes: Int = 4 << 30
) -> EngineV2 {
    EngineV2(
        model: model,
        layerKinds: layerKinds,
        backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: kvBytes)),
        cacheProvider: CBv2LayerCacheBank(layerKinds: layerKinds),
        sampler: CBv2DefaultSampler(fallbackSeed: 11),
        schedulerConfig: CBv2SchedulerConfig(
            maxConcurrentRequests: 8, maxBatchedTokensPerStep: 1024, prefillChunkSize: 256,
            maxWaiting: 16, enablePrefixCache: false),
        reasoningBudgetsEnabled: false)
}

private func gemma4V2Collect(
    _ stream: AsyncStream<CBv2Event>, submitted: Double
) async -> Gemma4V2RowTiming {
    var tokens: [Int] = []
    var finish: CBv2FinishReason?
    var first: Double = 0
    var last: Double = 0
    var sawFirst = false
    for await event in stream {
        let now = CFAbsoluteTimeGetCurrent() - submitted
        switch event {
        case .delta(_, let newTokens, _):
            guard !newTokens.isEmpty else { continue }
            if !sawFirst {
                sawFirst = true
                first = now
            }
            last = now
            tokens.append(contentsOf: newTokens)
        case .finished(let reason, _):
            finish = reason
        }
    }
    return Gemma4V2RowTiming(tokens: tokens, first: first, last: last, finishReason: finish)
}

private func gemma4V2RunBatch(
    engine: EngineV2, requests: [CBv2Request]
) async throws -> Gemma4V2RunTiming {
    let start = CFAbsoluteTimeGetCurrent()
    var streams: [AsyncStream<CBv2Event>] = []
    streams.reserveCapacity(requests.count)
    for request in requests {
        streams.append(try engine.submit(request))
    }
    let timings = await withTaskGroup(of: (Int, Gemma4V2RowTiming).self) { group in
        for (index, stream) in streams.enumerated() {
            group.addTask { (index, await gemma4V2Collect(stream, submitted: start)) }
        }
        var collected = [Gemma4V2RowTiming?](repeating: nil, count: streams.count)
        for await (index, timing) in group {
            collected[index] = timing
        }
        return collected.compactMap { $0 }
    }
    return Gemma4V2RunTiming(
        rows: timings, wallSeconds: CFAbsoluteTimeGetCurrent() - start)
}

private func gemma4V2SyntheticPrompt(length: Int, seed: UInt64, vocabSize: Int) -> [Int] {
    var state = seed
    func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    let upper = min(vocabSize - 1, 50_000)
    return (0 ..< length).map { _ in
        let r = next()
        return 100 + Int(r % UInt64(max(1, upper - 100)))
    }
}

private func gemma4V2TokenHash(_ tokens: [Int]) -> String {
    var data = Data()
    for token in tokens {
        var value = UInt32(token).littleEndian
        withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
    }
    return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}
