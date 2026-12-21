import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest

@_spi(GemmaEncoder) @testable import MLXLLM
@testable import MLXLMCommon

/// `Gemma4CertifiedHeadGate` / `Gemma4CertifiedHead` integration into
/// `Gemma4TextModel.applyLMHead`: default-off gate (parent forward unchanged,
/// no head built), forced fallback (full logits returned), gating predicates,
/// and a tiny synthetic head case proving certification matches the full
/// product and adversarial hidden rows stay exact.
final class Gemma4CertifiedHeadFallbackTests: XCTestCase {

    // MARK: - Tiny model helpers

    private func configuration(
        layers: Int = 1, hidden: Int = 128, vocab: Int = 64, intermediate: Int = 256,
        heads: Int = 2, kvHeads: Int = 1, headDim: Int = 64, cap: Float = 30
    ) throws -> Gemma4TextConfiguration {
        let types = (0 ..< layers).map {
            $0 % 2 == 1 ? "\"full_attention\"" : "\"sliding_attention\""
        }
        return try JSONDecoder().decode(
            Gemma4TextConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "gemma4_text", "vocab_size": \(vocab),
                    "hidden_size": \(hidden), "intermediate_size": \(intermediate),
                    "num_hidden_layers": \(layers), "num_attention_heads": \(heads),
                    "num_key_value_heads": \(kvHeads), "head_dim": \(headDim),
                    "global_head_dim": \(headDim),
                    "layer_types": [\(types.joined(separator: ", "))],
                    "num_kv_shared_layers": 0, "sliding_window": 16, "rms_norm_eps": 1e-6,
                    "final_logit_softcapping": \(cap), "tie_word_embeddings": true,
                    "enable_moe_block": false,
                    "hidden_size_per_layer_input": 0, "vocab_size_per_layer_input": 0
                }
                """.utf8))
    }

    private func randomize(_ module: Module, seed: UInt64, dtype: DType) throws {
        var weights = [String: MLXArray]()
        for (index, (name, parameter)) in module.parameters().flattened().sorted(by: {
            $0.0 < $1.0
        }).enumerated() {
            let key = MLXRandom.key(seed + UInt64(index))
            if parameter.ndim < 2 {
                let base: Float = name.hasSuffix("layer_scalar") ? 0.5 : 1
                weights[name] = (MLXRandom.normal(parameter.shape, key: key) / 8 + base)
                    .asType(dtype)
            } else {
                weights[name] = (MLXRandom.normal(parameter.shape, key: key) / 16).asType(dtype)
            }
        }
        try module.update(parameters: .unflattened(weights), verify: .all)
        module.train(false)
        eval(module)
    }

    private func tinyModel(
        layers: Int = 1, hidden: Int = 128, vocab: Int = 64, intermediate: Int = 256,
        heads: Int = 2, kvHeads: Int = 1, headDim: Int = 64, seed: UInt64 = 401,
        dtype: DType = .bfloat16
    ) throws -> Gemma4TextModel {
        let model = Gemma4TextModel(
            try configuration(
                layers: layers, hidden: hidden, vocab: vocab, intermediate: intermediate,
                heads: heads, kvHeads: kvHeads, headDim: headDim))
        try randomize(model, seed: seed, dtype: dtype)
        return model
    }

    /// Tiny Gemma 4 26B-shaped geometry: tied 8-bit affine group-64 bf16
    /// `QuantizedEmbedding`, hidden width a multiple of 256.
    private func quantizedTinyModel(
        seed: UInt64 = 907, vocab: Int = 512, hidden: Int = 256, intermediate: Int = 512
    ) throws -> Gemma4TextModel {
        let model = try tinyModel(
            hidden: hidden, vocab: vocab, intermediate: intermediate, heads: 4, kvHeads: 2,
            headDim: 64, seed: seed, dtype: .bfloat16)
        quantize(model: model, groupSize: 64, bits: 8) { _, module in module is Embedding }
        model.train(false)
        eval(model)
        XCTAssertTrue(model.model.embedTokens is QuantizedEmbedding)
        return model
    }

    private func bitPatterns(_ x: MLXArray) -> [UInt32] {
        eval(x)
        return x.asType(.float32).reshaped([-1]).asArray(Float.self).map(\.bitPattern)
    }

    private func expectSameBits(
        _ a: MLXArray, _ b: MLXArray, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.shape, b.shape, file: file, line: line)
        let xa = a.asType(.float32).reshaped([-1]).asArray(Float.self)
        let xb = b.asType(.float32).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(xa.count, xb.count, file: file, line: line)
        for i in 0 ..< min(xa.count, xb.count) {
            if xa[i].isNaN && xb[i].isNaN { continue }
            XCTAssertEqual(
                xa[i].bitPattern, xb[i].bitPattern, "element \(i)", file: file, line: line)
        }
    }

    private func flags(_ logits: MLXArray) -> [Int32] {
        let f = logits[0..., 0, 0...].asType(.float32)
        return isNaN(sum(f - f, axes: [1])).asType(.int32).asArray(Int32.self)
    }

    private func tokens(_ logits: MLXArray) -> [Int32] {
        let f = logits[0..., 0, 0...].asType(.float32)
        return argMax(f, axis: -1).asType(.int32).asArray(Int32.self)
    }

    // MARK: - (i) default off / parent path

    func testDefaultOffParsingAndGateOffForwardBitIdenticalWithoutHeadBuild() throws {
        XCTAssertFalse(Gemma4CertifiedHeadGate.parse(nil))
        XCTAssertFalse(Gemma4CertifiedHeadGate.parse(""))
        XCTAssertFalse(Gemma4CertifiedHeadGate.parse("0"))
        XCTAssertFalse(Gemma4CertifiedHeadGate.parse("false"))
        XCTAssertFalse(Gemma4CertifiedHeadGate.parse("off"))
        XCTAssertFalse(Gemma4CertifiedHeadGate.parse("no"))
        XCTAssertTrue(Gemma4CertifiedHeadGate.parse("1"))
        XCTAssertTrue(Gemma4CertifiedHeadGate.parse("TRUE"))
        XCTAssertTrue(Gemma4CertifiedHeadGate.parse(" yes "))
        XCTAssertTrue(Gemma4CertifiedHeadGate.parse("on"))

        func freshModel() throws -> Gemma4TextModel {
            try tinyModel(hidden: 128, vocab: 64, intermediate: 256, dtype: .float32)
        }

        func run(_ model: Gemma4TextModel, offering: Bool) -> (
            bits: [UInt32], shape: [Int], request: CBv2CertifiedTokenRequest?
        ) {
            let prompt = MLXArray([Int32(3), 7]).reshaped([1, 2])
            let token = MLXArray([Int32(11)]).reshaped([1, 1])
            let cache = model.newCache(parameters: nil)
            return Gemma4CertifiedHeadGate.inOverrides(
                enabled: false, multiRow: false, temperature: false, forceFallback: false
            ) {
                eval(model(prompt, cache: cache))
                let request =
                    offering
                    ? CBv2CertifiedTokenRequest(
                        vocabularySize: 64, greedy: [true], temperature: nil, noise: nil)
                    : nil
                let logits = CBv2CertifiedTokenRequest.$current.withValue(request) {
                    model(token, cache: cache)
                }
                return (bitPatterns(logits), logits.shape, request)
            }
        }

        let baseline = try Device.withDefaultDevice(.cpu) {
            let model = try freshModel()
            let result = run(model, offering: false)
            XCTAssertEqual(model.certifiedHead.buildCount, 0)
            XCTAssertEqual(model.certifiedTokenStats.snapshot, .init())
            return result
        }
        XCTAssertEqual(baseline.shape, [1, 1, 64])

        let offered = try Device.withDefaultDevice(.cpu) {
            let model = try freshModel()
            Gemma4CertifiedHeadGate.inOverrides(
                enabled: false, multiRow: false, temperature: false, forceFallback: false
            ) {
                XCTAssertFalse(model.cbv2SupportsCertifiedTokens)
                model.cbv2WarmCertifiedTokens()
            }
            XCTAssertEqual(model.cbv2CertifiedVocabularySize, 64)
            let result = run(model, offering: true)
            XCTAssertEqual(result.shape, [1, 1, 64])
            XCTAssertEqual(result.request?.isFulfilled, false)
            XCTAssertEqual(model.certifiedTokenStats.snapshot, .init())
            XCTAssertEqual(model.certifiedHead.buildCount, 0)
            XCTAssertFalse(model.certifiedHead.isBuilt)
            return result
        }

        XCTAssertEqual(baseline.bits, offered.bits)
    }

    // MARK: - (ii) forced fallback

    func testForceFallbackDeclinesOfferAndReturnsFullLogits() throws {
        let prompt = MLXArray([Int32(5), 2]).reshaped([1, 2])
        let token = MLXArray([Int32(9)]).reshaped([1, 1])

        func run(enabled: Bool, forceFallback: Bool) throws -> (
            model: Gemma4TextModel, logits: MLXArray, request: CBv2CertifiedTokenRequest
        ) {
            let model = try quantizedTinyModel(seed: 733)
            let request = CBv2CertifiedTokenRequest(
                vocabularySize: 512, greedy: [true], temperature: nil, noise: nil)
            let logits = Gemma4CertifiedHeadGate.inOverrides(
                enabled: enabled, multiRow: false, temperature: false
            ) {
                Gemma4CertifiedHeadGate.$forceFallbackOverride.withValue(forceFallback) {
                    let cache = model.newCache(parameters: nil)
                    eval(model(prompt, cache: cache))
                    if enabled {
                        XCTAssertTrue(model.cbv2SupportsCertifiedTokens)
                        model.cbv2WarmCertifiedTokens()
                    }
                    let out = CBv2CertifiedTokenRequest.$current.withValue(request) {
                        model(token, cache: cache)
                    }
                    eval(out)
                    return out
                }
            }
            return (model, logits, request)
        }

        let reference = try run(enabled: false, forceFallback: false)
        let forced = try run(enabled: true, forceFallback: true)

        XCTAssertEqual(forced.logits.shape, [1, 1, 512])
        expectSameBits(reference.logits, forced.logits)
        XCTAssertFalse(forced.request.isFulfilled)
        XCTAssertEqual(
            forced.model.certifiedTokenStats.snapshot,
            .init(
                offers: 1, certified: 0, fallbacks: 1))
        XCTAssertEqual(forced.model.certifiedHead.buildCount, 0)
        XCTAssertFalse(forced.model.certifiedHead.isBuilt)
    }

    // MARK: - (iii) gating predicates

    func testGatingPredicatesRejectUnsupportedVocabularyRowsShapeAndDtype() throws {
        func supports(
            shape: [Int], dtype: DType = .bfloat16, rows: Int, requestVocabulary: Int,
            vocabulary: Int = 512, hidden: Int = 256
        ) -> Bool {
            Gemma4CertifiedHeadGate.supportsGeometry(
                shape: shape, dtype: dtype, requestRows: rows,
                requestVocabularySize: requestVocabulary, vocabularySize: vocabulary,
                hiddenSize: hidden)
        }

        XCTAssertTrue(supports(shape: [1, 1, 256], rows: 1, requestVocabulary: 512))
        XCTAssertEqual(Gemma4CertifiedHeadGate.maxRows, 1)

        // Vocabulary mismatch or empty vocabulary.
        XCTAssertFalse(supports(shape: [1, 1, 256], rows: 1, requestVocabulary: 511))
        XCTAssertFalse(
            supports(shape: [1, 1, 256], rows: 1, requestVocabulary: 0, vocabulary: 0))
        // Rows: none, multi-row (v1 head certifies one decode row), too many,
        // or a different count than the hidden batch.
        XCTAssertFalse(supports(shape: [0, 1, 256], rows: 0, requestVocabulary: 512))
        XCTAssertFalse(supports(shape: [2, 1, 256], rows: 2, requestVocabulary: 512))
        XCTAssertFalse(
            supports(
                shape: [Gemma4CertifiedHeadGate.maxRows + 1, 1, 256],
                rows: Gemma4CertifiedHeadGate.maxRows + 1, requestVocabulary: 512))
        XCTAssertFalse(supports(shape: [2, 1, 256], rows: 1, requestVocabulary: 512))
        // Position axis, rank, width.
        XCTAssertFalse(supports(shape: [2, 2, 256], rows: 2, requestVocabulary: 512))
        XCTAssertFalse(supports(shape: [2, 256], rows: 2, requestVocabulary: 512))
        XCTAssertFalse(supports(shape: [1, 2, 1, 256], rows: 2, requestVocabulary: 512))
        XCTAssertFalse(supports(shape: [2, 1, 128], rows: 2, requestVocabulary: 512))
        // Dtype: only bf16 activations are certified.
        XCTAssertFalse(
            supports(shape: [1, 1, 256], dtype: .float32, rows: 1, requestVocabulary: 512))
        XCTAssertFalse(
            supports(shape: [1, 1, 256], dtype: .float16, rows: 1, requestVocabulary: 512))

        // Model-level gating with a real tied bf16 head: mismatched offers fall
        // back to the full product with the full logits returned.
        let model = try quantizedTinyModel(seed: 811)
        let hidden = MLXRandom.normal([1, 1, 256], key: MLXRandom.key(812)).asType(.bfloat16)
        eval(hidden)

        let full = Gemma4CertifiedHeadGate.inOverrides(
            enabled: false, multiRow: false, temperature: false, forceFallback: false
        ) {
            let out = model.applyLMHead(hidden)
            eval(out)
            return out
        }
        XCTAssertEqual(full.shape, [1, 1, 512])
        XCTAssertEqual(model.cbv2CertifiedVocabularySize, 512)
        XCTAssertTrue(
            Gemma4CertifiedHeadGate.inOverrides(
                enabled: true, multiRow: false, temperature: false
            ) {
                model.cbv2SupportsCertifiedTokens && model.certifiedHeadGeometrySupported
            })
        XCTAssertFalse(
            Gemma4CertifiedHeadGate.inOverrides(
                enabled: false, multiRow: false, temperature: false, forceFallback: false
            ) {
                model.cbv2SupportsCertifiedTokens
            })

        func offered(_ request: CBv2CertifiedTokenRequest) -> (MLXArray, CBv2CertifiedTokenRequest)
        {
            let out = Gemma4CertifiedHeadGate.inOverrides(
                enabled: true, multiRow: false, temperature: false
            ) {
                CBv2CertifiedTokenRequest.$current.withValue(request) {
                    model.applyLMHead(hidden)
                }
            }
            eval(out)
            return (out, request)
        }

        // Wrong vocabulary: the sampler's configured vocabulary is not the model's.
        model.certifiedTokenStats.reset()
        let wrongVocabulary = CBv2CertifiedTokenRequest(
            vocabularySize: 511, greedy: [true], temperature: nil, noise: nil)
        let (out1, request1) = offered(wrongVocabulary)
        XCTAssertFalse(request1.isFulfilled)
        expectSameBits(out1, full)
        XCTAssertEqual(
            model.certifiedTokenStats.snapshot,
            .init(
                offers: 1, certified: 0, fallbacks: 1))

        // Wrong row count.
        model.certifiedTokenStats.reset()
        let wrongRows = CBv2CertifiedTokenRequest(
            vocabularySize: 512, greedy: [true, true], temperature: nil, noise: nil)
        let (out2, request2) = offered(wrongRows)
        XCTAssertFalse(request2.isFulfilled)
        expectSameBits(out2, full)
        XCTAssertEqual(
            model.certifiedTokenStats.snapshot,
            .init(
                offers: 1, certified: 0, fallbacks: 1))

        // A 2D prefill-crop hidden is never certified.
        model.certifiedTokenStats.reset()
        let flat = hidden.reshaped([1, 256])
        let flatFull = Gemma4CertifiedHeadGate.inOverrides(
            enabled: false, multiRow: false, temperature: false, forceFallback: false
        ) {
            let out = model.applyLMHead(flat)
            eval(out)
            return out
        }
        let flatRequest = CBv2CertifiedTokenRequest(
            vocabularySize: 512, greedy: [true], temperature: nil, noise: nil)
        let flatOut = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(flatRequest) {
                model.applyLMHead(flat)
            }
        }
        eval(flatOut)
        XCTAssertFalse(flatRequest.isFulfilled)
        expectSameBits(flatOut, flatFull)
        XCTAssertEqual(
            model.certifiedTokenStats.snapshot,
            .init(
                offers: 1, certified: 0, fallbacks: 1))
        XCTAssertEqual(model.certifiedHead.buildCount, 0)
    }

    // MARK: - (iv) tiny synthetic certification and adversarial hidden rows

    /// The tied 8-bit embedding row itself as a bf16 hidden `[1, K]`: its
    /// full-product logit is `||w||^2`, far above every other row's, so the
    /// head's strict winner margin certifies deterministically.
    private func rowHidden(_ model: Gemma4TextModel, row: Int = 0) throws -> MLXArray {
        let packed = try XCTUnwrap(model.model.embedTokens as? QuantizedEmbedding)
        let biases = try XCTUnwrap(packed.biases)
        let w = dequantized(
            packed.weight[row ..< row + 1], scales: packed.scales[row ..< row + 1],
            biases: biases[row ..< row + 1], groupSize: 64, bits: 8, mode: .affine,
            dtype: .float32)
        let hidden = w.asType(.bfloat16).reshaped([1, 1, 256])
        eval(hidden)
        return hidden
    }

    func testTinySyntheticHeadCertifiesSingleGreedyRow() throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu,
            "certified head kernels require the GPU")

        let model = try quantizedTinyModel(seed: 907)
        Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            model.cbv2WarmCertifiedTokens()
            model.cbv2WarmCertifiedTokens()
        }
        XCTAssertEqual(model.certifiedHead.buildCount, 1)
        XCTAssertTrue(model.certifiedHead.isBuilt)

        let hidden = try rowHidden(model)
        let full = Gemma4CertifiedHeadGate.inOverrides(
            enabled: false, multiRow: false, temperature: false, forceFallback: false
        ) {
            let out = model.applyLMHead(hidden)
            eval(out)
            return out
        }
        let referenceTokens = tokens(full)
        let referenceFlags = flags(full)
        XCTAssertEqual(referenceTokens, [0])

        let request = CBv2CertifiedTokenRequest(
            vocabularySize: 512, greedy: [true], temperature: nil, noise: nil)
        let placeholder = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(request) {
                model.applyLMHead(hidden)
            }
        }
        eval(placeholder)
        XCTAssertTrue(request.isFulfilled)
        XCTAssertEqual(placeholder.shape, [1, 1, 1])
        XCTAssertEqual(placeholder.dtype, .float32)
        let pickedTokens = try XCTUnwrap(request.tokens)
        let pickedFlags = try XCTUnwrap(request.nonFinite)
        XCTAssertEqual(pickedTokens.asArray(Int32.self), referenceTokens)
        XCTAssertEqual(pickedFlags.asArray(Int32.self), referenceFlags)
        XCTAssertEqual(try XCTUnwrap(request.candidateCounts).shape, [2])
        XCTAssertEqual(
            model.certifiedTokenStats.snapshot,
            .init(
                offers: 1, certified: 1, fallbacks: 0))
    }

    /// The v1 head certifies one greedy row only: temperature-only races and
    /// multi-row batches return an uncertified selection, and the model runs
    /// the unchanged full projection with a counted fallback.
    func testRaceAndMultiRowOffersFallBackToFullLogits() throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu,
            "certified head kernels require the GPU")

        let model = try quantizedTinyModel(seed: 1001)
        Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            model.cbv2WarmCertifiedTokens()
        }
        XCTAssertEqual(model.certifiedHead.buildCount, 1)

        func full(_ hidden: MLXArray) -> MLXArray {
            let out = Gemma4CertifiedHeadGate.inOverrides(
                enabled: false, multiRow: false, temperature: false, forceFallback: false
            ) {
                model.applyLMHead(hidden)
            }
            eval(out)
            return out
        }

        // Temperature-only single row.
        let hidden1 = try rowHidden(model)
        let temperature = MLXArray([Float(0.7)]).reshaped([1, 1])
        let u = MLXRandom.uniform(
            low: Float(0), high: Float(1), [1, 512], key: MLXRandom.key(1002))
        let noise = maximum(-log(1 - u), MLXArray(Float(1e-20)))
        eval(temperature, noise)
        model.certifiedTokenStats.reset()
        let raceRequest = CBv2CertifiedTokenRequest(
            vocabularySize: 512, greedy: [false], temperature: temperature, noise: noise)
        let raceOut = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(raceRequest) {
                model.applyLMHead(hidden1)
            }
        }
        eval(raceOut)
        XCTAssertFalse(raceRequest.isFulfilled)
        expectSameBits(raceOut, full(hidden1))
        XCTAssertEqual(
            model.certifiedTokenStats.snapshot,
            .init(
                offers: 1, certified: 0, fallbacks: 1))

        // Two greedy rows.
        let base = MLXRandom.normal([2, 256], key: MLXRandom.key(1003)).asType(.bfloat16)
        let hidden2 = base.reshaped([2, 1, 256])
        eval(hidden2)
        model.certifiedTokenStats.reset()
        let batchRequest = CBv2CertifiedTokenRequest(
            vocabularySize: 512, greedy: [true, true], temperature: nil, noise: nil)
        let batchOut = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(batchRequest) {
                model.applyLMHead(hidden2)
            }
        }
        eval(batchOut)
        XCTAssertFalse(batchRequest.isFulfilled)
        XCTAssertEqual(batchOut.shape, [2, 1, 512])
        expectSameBits(batchOut, full(hidden2))
        XCTAssertEqual(
            model.certifiedTokenStats.snapshot,
            .init(
                offers: 1, certified: 0, fallbacks: 1))

        // A 2D prefill crop is never certified.
        model.certifiedTokenStats.reset()
        let flat = hidden1.reshaped([1, 256])
        let flatRequest = CBv2CertifiedTokenRequest(
            vocabularySize: 512, greedy: [true], temperature: nil, noise: nil)
        let flatOut = Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            CBv2CertifiedTokenRequest.$current.withValue(flatRequest) {
                model.applyLMHead(flat)
            }
        }
        eval(flatOut)
        XCTAssertFalse(flatRequest.isFulfilled)
        XCTAssertEqual(flatOut.shape, [1, 512])
        expectSameBits(flatOut, full(flat))
        XCTAssertEqual(
            model.certifiedTokenStats.snapshot,
            .init(
                offers: 1, certified: 0, fallbacks: 1))
    }

    /// NaN and huge hidden rows are uncertified by the head's bounds; the
    /// model's fallback signal returns the unchanged full product.
    func testAdversarialHiddenFallsBackToFullProduct() throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu,
            "certified head kernels require the GPU")

        let model = try quantizedTinyModel(seed: 1007)
        Gemma4CertifiedHeadGate.inOverrides(
            enabled: true, multiRow: false, temperature: false
        ) {
            model.cbv2WarmCertifiedTokens()
        }
        XCTAssertEqual(model.certifiedHead.buildCount, 1)

        let base = MLXRandom.normal([1, 256], key: MLXRandom.key(1008)).asType(.float32)
        func edit(_ edits: [(Int, Float)]) -> MLXArray {
            var r = base
            for (column, value) in edits {
                let mask = MLXArray(Array(0 ..< 256).map { $0 == column }).reshaped([1, 256])
                r = which(mask, MLXArray(value), r)
            }
            return r.asType(.bfloat16).reshaped([1, 1, 256])
        }

        for (name, hidden) in [
            ("NaN", edit([(3, .nan)])), ("huge", edit([(7, 1e35)])),
        ] {
            eval(hidden)
            let full = Gemma4CertifiedHeadGate.inOverrides(
                enabled: false, multiRow: false, temperature: false, forceFallback: false
            ) {
                let out = model.applyLMHead(hidden)
                eval(out)
                return out
            }
            model.certifiedTokenStats.reset()
            let request = CBv2CertifiedTokenRequest(
                vocabularySize: 512, greedy: [true], temperature: nil, noise: nil)
            let out = Gemma4CertifiedHeadGate.inOverrides(
                enabled: true, multiRow: false, temperature: false
            ) {
                CBv2CertifiedTokenRequest.$current.withValue(request) {
                    model.applyLMHead(hidden)
                }
            }
            eval(out)
            XCTAssertFalse(request.isFulfilled, name)
            XCTAssertEqual(out.shape, [1, 1, 512], name)
            expectSameBits(out, full)
            XCTAssertEqual(
                model.certifiedTokenStats.snapshot,
                .init(
                    offers: 1, certified: 0, fallbacks: 1), name)
        }
    }
}
