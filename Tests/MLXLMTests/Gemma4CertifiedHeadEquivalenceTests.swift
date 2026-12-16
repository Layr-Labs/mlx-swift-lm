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

/// Equivalence matrix for the Gemma 4 certified LM head path
/// (`Gemma4CertifiedHead.swift` + `Gemma4TextModel.applyLMHead` gate) against the
/// full quantized tied-embedding projection.
///
/// The always-run tests build a small Gemma 4-shaped model whose tied
/// `embed_tokens` is quantized 8-bit affine group 64 (the production head
/// format) and compare full projection and certified path tokens bit-for-bit:
/// greedy, temperature-only fixed-seed races, rows 1...4, prompts, mixed
/// batches, top-k offers, NaN / huge hidden rows, and both switches
/// (`DARKBLOOM_GEMMA4_CERTIFIED_HEAD`, `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK`).
/// All model-level runs are driven through the real `EngineV2`,
/// `CBv2DefaultSampler` and `CBv2CertifiedTokenRequest` seam.
final class Gemma4CertifiedHeadEquivalenceTests: XCTestCase {

    // MARK: - Tiny Gemma 4 fixture

    private enum Fixture {
        static let vocabSize = 512
        static let hiddenSize = 256
        static let modelSeed: UInt64 = 0xC0FFEE
    }

    /// The certified head kernels require Metal; CPU-only runners skip cleanly.
    private func requireGPU(file: StaticString = #filePath, line: UInt = #line) throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu,
            "certified head kernels require the GPU", file: file, line: line)
    }

    /// 2-layer Gemma 4-shaped config with a reduced vocabulary and hidden
    /// width (`hiddenSize` a multiple of 64/256 for the 8-bit group-64 head).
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

    /// Seeded tiny model in bfloat16 with an affine group-64 tied embedding
    /// (default 8-bit, the certifiable 26B-8-bit head format; `bits: 4` is the
    /// production qat-4bit format the v1 head does not support). The trunk
    /// weights stay bf16; only the tied embedding/lm-head is quantized.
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

    // MARK: - Engine harness

    fileprivate struct RecordedOffer: Equatable {
        var rows: Int
        var decodePhase: Bool
    }

    fileprivate final class OfferRecorder: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [RecordedOffer] = []

        func record(rows: Int, decodePhase: Bool) {
            lock.withLock { entries.append(RecordedOffer(rows: rows, decodePhase: decodePhase)) }
        }

        var snapshot: [RecordedOffer] { lock.withLock { entries } }
    }

    /// Wraps the real `Gemma4TextModel` so the process-once latch gate can be
    /// exercised per task/step without mutating the test process environment.
    /// The engine loop runs on its own dispatch queue, so the TaskLocal gate
    /// overrides are installed inside `forward` / `cbv2WarmCertifiedTokens`
    /// (on the loop thread) around the unchanged model call.
    fileprivate final class CertifiedHarnessModel: CBv2SteppableModel, CBv2CertifiedTokenModel {
        let model: Gemma4TextModel
        let gateEnabled: Bool
        let forceFallback: Bool
        let forceClaimSupport: Bool
        let recorder: OfferRecorder?

        init(
            _ model: Gemma4TextModel, gateEnabled: Bool, forceFallback: Bool = false,
            forceClaimSupport: Bool = false, recorder: OfferRecorder? = nil
        ) {
            self.model = model
            self.gateEnabled = gateEnabled
            self.forceFallback = forceFallback
            self.forceClaimSupport = forceClaimSupport
            self.recorder = recorder
        }

        var cbv2SupportsCertifiedTokens: Bool {
            forceClaimSupport || (gateEnabled && model.certifiedHeadGeometrySupported)
        }

        var cbv2CertifiedVocabularySize: Int { model.vocabularySize }

        func cbv2WarmCertifiedTokens() {
            Gemma4CertifiedHeadGate.$enabledOverride.withValue(gateEnabled) {
                Gemma4CertifiedHeadGate.$forceFallbackOverride.withValue(forceFallback) {
                    model.cbv2WarmCertifiedTokens()
                }
            }
        }

        func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
            let kv = caches.map { $0 as! any KVCache }
            return Gemma4CertifiedHeadGate.$enabledOverride.withValue(gateEnabled) {
                Gemma4CertifiedHeadGate.$forceFallbackOverride.withValue(forceFallback) {
                    if let request = CBv2CertifiedTokenRequest.current {
                        recorder?.record(rows: request.rows, decodePhase: request.decodePhase)
                    }
                    return model(tokens, cache: kv)
                }
            }
        }
    }

    private struct EngineRun {
        var tokens: [[Int]]
        var finishReasons: [CBv2FinishReason?]
        var certifiedSteps: Int
        var certifiedRows: Int
        var stats: Gemma4ModelCertifiedTokenStats.Snapshot
        var headBuilds: Int
        var headBuilt: Bool
        var offerLog: [RecordedOffer]
    }

    private func makeEngine(
        _ harness: CertifiedHarnessModel, layerKinds: [CBv2LayerKind]
    ) -> EngineV2 {
        EngineV2(
            model: harness,
            layerKinds: layerKinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 28)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: layerKinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 11),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256, prefillChunkSize: 16,
                maxWaiting: 16, enablePrefixCache: false),
            reasoningBudgetsEnabled: true)
    }

    private func run(
        _ model: Gemma4TextModel, gateEnabled: Bool, forceFallback: Bool = false,
        forceClaimSupport: Bool = false, requests: [CBv2Request]
    ) async throws -> EngineRun {
        let stats = model.certifiedTokenStats
        stats.reset()
        let kinds = model.cbv2LayerKinds
        let recorder = OfferRecorder()
        let harness = CertifiedHarnessModel(
            model, gateEnabled: gateEnabled, forceFallback: forceFallback,
            forceClaimSupport: forceClaimSupport, recorder: recorder)
        let engine = makeEngine(harness, layerKinds: kinds)
        var streams: [AsyncStream<CBv2Event>] = []
        for request in requests {
            var request = request
            request.prefixCacheEnabled = false
            streams.append(try engine.submit(request))
        }
        var tokens: [[Int]] = []
        var reasons: [CBv2FinishReason?] = []
        for stream in streams {
            let collected = await cbv2SchedCollect(stream, timeoutSeconds: 120)
            tokens.append(collected.tokens)
            reasons.append(collected.finishReason)
        }
        let out = EngineRun(
            tokens: tokens, finishReasons: reasons,
            certifiedSteps: engine.certifiedTokenSteps, certifiedRows: engine.certifiedTokenRows,
            stats: stats.snapshot, headBuilds: model.certifiedHead.buildCount,
            headBuilt: model.certifiedHead.isBuilt, offerLog: recorder.snapshot)
        await engine.shutdown()
        return out
    }

    private func requests(
        rows: Int, temperature: Float, topK: Int = 0, seed: UInt64? = nil
    ) -> [CBv2Request] {
        let prompts: [[Int]] = [
            [5, 17, 29, 41, 53],
            [3, 7, 11, 19, 23, 31, 43, 59],
            [100, 200, 300, 400, 500],
            [9, 27, 45, 63],
        ]
        return (0 ..< rows).map { i in
            CBv2Request(
                id: CBv2RequestID(UInt64(i + 1)),
                promptTokens: prompts[i % prompts.count],
                sampling: CBv2SamplingParams(
                    temperature: temperature, topK: topK,
                    seed: seed.map { $0 &+ UInt64(i) }),
                maxTokens: 12)
        }
    }

    /// Requests for a rows-wide mixed batch: greedy, temperature 0.7 and 1.0
    /// rows with fixed per-request seeds.
    private func mixedRequests(rows: Int) -> [CBv2Request] {
        let prompts: [[Int]] = [
            [5, 17, 29, 41, 53],
            [3, 7, 11, 19, 23, 31, 43, 59],
            [100, 200, 300, 400, 500],
            [9, 27, 45, 63],
        ]
        let sampling: [CBv2SamplingParams] = [
            CBv2SamplingParams(temperature: 0),
            CBv2SamplingParams(temperature: 0.7, seed: 9),
            CBv2SamplingParams(temperature: 1.0, seed: 42),
            CBv2SamplingParams(temperature: 0, seed: 3),
        ]
        return (0 ..< rows).map { i in
            CBv2Request(
                id: CBv2RequestID(UInt64(i + 1)),
                promptTokens: prompts[i % prompts.count],
                sampling: sampling[i % sampling.count],
                maxTokens: 12)
        }
    }

    // MARK: - Helpers for direct request tests

    private struct DirectOutcome {
        let baselineLogits: MLXArray
        let returnedLogits: MLXArray
        let request: CBv2CertifiedTokenRequest
        let referenceTokens: [Int32]
        let referenceFlags: [Int32]
        let offers: Int
        let certified: Int
        let fallbacks: Int
    }

    private func referenceSelection(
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

    /// Feeds `hidden` `[R, 1, K]` bf16 through `model.applyLMHead` with a
    /// manually installed `CBv2CertifiedTokenRequest`, comparing against the
    /// same model's full projection (gate off).
    private func exerciseDirect(
        _ model: Gemma4TextModel, hidden: MLXArray, greedy: [Bool], temperature: Float,
        noiseSeed: UInt64
    ) -> DirectOutcome {
        let rows = hidden.dim(0)
        let baselineLogits = Gemma4CertifiedHeadGate.$enabledOverride.withValue(false) {
            model.applyLMHead(hidden)
        }
        eval(baselineLogits)

        let allGreedy = greedy.allSatisfy { $0 }
        let temperatureArg: MLXArray? =
            (allGreedy || temperature == 1)
            ? nil
            : MLXArray(greedy.map { $0 ? Float(1) : temperature }).reshaped([rows, 1])
        let noise: MLXArray? =
            allGreedy
            ? nil
            : {
                let uniform = MLXRandom.uniform(
                    low: Float(0), high: Float(1), [rows, model.vocabularySize],
                    key: MLXRandom.key(noiseSeed))
                return SamplerV2.exponentialNoise(fromUniform: uniform)
            }()
        let request = CBv2CertifiedTokenRequest(
            vocabularySize: model.vocabularySize, greedy: greedy, temperature: temperatureArg,
            noise: noise)
        let stats = model.certifiedTokenStats
        stats.reset()
        let returnedLogits = Gemma4CertifiedHeadGate.$enabledOverride.withValue(true) {
            CBv2CertifiedTokenRequest.$current.withValue(request) { model.applyLMHead(hidden) }
        }
        eval(returnedLogits)
        if let tokens = request.tokens, let flags = request.nonFinite,
            let candidates = request.candidateCounts
        {
            eval(tokens, flags, candidates)
        }
        let fullLogits = Gemma4CertifiedHeadGate.$enabledOverride.withValue(false) {
            model.applyLMHead(hidden)
        }
        eval(fullLogits)
        let reference = referenceSelection(
            fullLogits, greedy: greedy, temperature: temperatureArg, noise: noise)
        let snapshot = stats.snapshot
        return DirectOutcome(
            baselineLogits: baselineLogits, returnedLogits: returnedLogits, request: request,
            referenceTokens: reference.tokens, referenceFlags: reference.flags,
            offers: snapshot.offers, certified: snapshot.certified, fallbacks: snapshot.fallbacks)
    }

    private func syntheticHidden(rows: Int, hiddenSize: Int, seed: UInt64, scale: Float)
        -> MLXArray
    {
        let values = MLXRandom.normal([rows, hiddenSize], key: MLXRandom.key(seed)) * scale
        let hidden = values.asType(.bfloat16).reshaped([rows, 1, hiddenSize])
        eval(hidden)
        return hidden
    }

    // MARK: - Gate, geometry and rollback

    /// Default OFF: with the gate off the model never builds the head, never
    /// takes an offer, and returns the unchanged full projection logits.
    func testGateOffNeverBuildsHeadOrFulfillsRequestAndReturnsUnchangedFullProjection() throws {

        try requireGPU()
        let model = try makeTinyModel()
        let stats = model.certifiedTokenStats
        stats.reset()
        let hidden = syntheticHidden(rows: 2, hiddenSize: Fixture.hiddenSize, seed: 4, scale: 0.5)
        let fullLogits = Gemma4CertifiedHeadGate.$enabledOverride.withValue(false) {
            model.applyLMHead(hidden)
        }
        eval(fullLogits)
        let greedy = [true, true]
        let request = CBv2CertifiedTokenRequest(
            vocabularySize: model.vocabularySize, greedy: greedy, temperature: nil, noise: nil)
        let returned = Gemma4CertifiedHeadGate.$enabledOverride.withValue(false) {
            CBv2CertifiedTokenRequest.$current.withValue(request) { model.applyLMHead(hidden) }
        }
        eval(returned)
        XCTAssertFalse(request.isFulfilled, "gate off must not fulfill an offer")
        XCTAssertEqual(
            returned.asType(.float32).asArray(Float.self).map(\.bitPattern),
            fullLogits.asType(.float32).asArray(Float.self).map(\.bitPattern),
            "gate off returns byte-identical full-projection logits")
        XCTAssertEqual(model.certifiedHead.buildCount, 0)
        XCTAssertFalse(model.certifiedHead.isBuilt)
        let snapshot = stats.snapshot
        XCTAssertEqual(snapshot.offers, 0)
        XCTAssertEqual(snapshot.certified, 0)
        XCTAssertEqual(snapshot.fallbacks, 0)
    }

    /// Conformance and switch plumbing on the actual model + CBv2 adapter:
    /// gate off -> unsupported; gate on -> supported for tied 8-bit group-64;
    /// warm builds once; force-fallback warm builds nothing; untied heads are
    /// never certified.
    func testGemma4ModelConformanceTracksGateGeometryWarmAndForceFallback() throws {

        try requireGPU()
        XCTAssertEqual(Gemma4CertifiedHeadGate.environmentKey, "DARKBLOOM_GEMMA4_CERTIFIED_HEAD")
        XCTAssertEqual(
            Gemma4CertifiedHeadGate.forceFallbackKey,
            "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK")

        let model = try makeTinyModel()
        let embedding = try XCTUnwrap(model.model.embedTokens as? QuantizedEmbedding)
        XCTAssertEqual(embedding.bits, 8)
        XCTAssertEqual(embedding.groupSize, 64)
        XCTAssertEqual(embedding.mode.rawValue, "affine")
        let adapter = CBv2SteppableLanguageModelAdapter(model)

        Gemma4CertifiedHeadGate.$enabledOverride.withValue(false) {
            XCTAssertFalse(model.cbv2SupportsCertifiedTokens)
            XCTAssertFalse(adapter.cbv2SupportsCertifiedTokens)
            model.cbv2WarmCertifiedTokens()
            XCTAssertEqual(model.certifiedHead.buildCount, 0)
            XCTAssertFalse(model.certifiedHead.isBuilt)
        }

        Gemma4CertifiedHeadGate.$enabledOverride.withValue(true) {
            XCTAssertTrue(model.cbv2SupportsCertifiedTokens)
            XCTAssertTrue(adapter.cbv2SupportsCertifiedTokens)
            XCTAssertEqual(adapter.cbv2CertifiedVocabularySize, model.vocabularySize)
            Gemma4CertifiedHeadGate.$forceFallbackOverride.withValue(true) {
                model.cbv2WarmCertifiedTokens()
                XCTAssertEqual(model.certifiedHead.buildCount, 0, "force fallback builds nothing")
                XCTAssertFalse(model.certifiedHead.isBuilt)
            }
            model.cbv2WarmCertifiedTokens()
            XCTAssertEqual(model.certifiedHead.buildCount, 1)
            XCTAssertTrue(model.certifiedHead.isBuilt)
            model.cbv2WarmCertifiedTokens()
            XCTAssertEqual(model.certifiedHead.buildCount, 1, "warm builds the head once")
        }

        let untied = try makeTinyModel(tieWordEmbeddings: false)
        Gemma4CertifiedHeadGate.$enabledOverride.withValue(true) {
            XCTAssertFalse(
                untied.cbv2SupportsCertifiedTokens,
                "untied lm_head keeps the full projection")
        }
    }

    /// The production qat-4bit checkpoint's tied embedding is affine 4-bit
    /// group-64, which the v1 certified head does not support. Gate on must
    /// report unsupported, build no head, take no offers through the seam and
    /// return the parent tokens; even a seam that falsely claims support gets a
    /// counted fallback with the unchanged full projection.
    func testTiny4BitGroup64TiedHeadIsUnsupportedAndGateOnStaysOnParentPath() async throws {
        try requireGPU()
        let model = try makeTinyModel(bits: 4)
        let embedding = try XCTUnwrap(model.model.embedTokens as? QuantizedEmbedding)
        XCTAssertEqual(embedding.bits, 4)
        XCTAssertEqual(embedding.groupSize, 64)
        XCTAssertEqual(embedding.mode.rawValue, "affine")
        XCTAssertFalse(model.certifiedHeadGeometrySupported)
        let adapter = CBv2SteppableLanguageModelAdapter(model)
        Gemma4CertifiedHeadGate.$enabledOverride.withValue(true) {
            XCTAssertFalse(model.cbv2SupportsCertifiedTokens)
            XCTAssertFalse(adapter.cbv2SupportsCertifiedTokens)
            model.cbv2WarmCertifiedTokens()
            XCTAssertEqual(model.certifiedHead.buildCount, 0)
            XCTAssertFalse(model.certifiedHead.isBuilt)
        }
        let requests = mixedRequests(rows: 3)
        let parent = try await run(model, gateEnabled: false, requests: requests)
        let gated = try await run(model, gateEnabled: true, requests: requests)
        for i in requests.indices {
            XCTAssertEqual(gated.tokens[i], parent.tokens[i], "4-bit gate-on request \(i)")
            XCTAssertEqual(gated.finishReasons[i], parent.finishReasons[i])
        }
        XCTAssertEqual(gated.certifiedSteps, 0)
        XCTAssertEqual(gated.certifiedRows, 0)
        XCTAssertEqual(gated.stats.offers, 0, "4-bit head is not offered through the seam")
        XCTAssertEqual(gated.stats.certified, 0)
        XCTAssertEqual(gated.headBuilds, 0)
        XCTAssertFalse(gated.headBuilt)
        XCTAssertTrue(gated.offerLog.isEmpty)

        let forced = try await run(
            model, gateEnabled: true, forceClaimSupport: true, requests: requests)
        for i in requests.indices {
            XCTAssertEqual(forced.tokens[i], parent.tokens[i], "4-bit forced claim request \(i)")
            XCTAssertEqual(forced.finishReasons[i], parent.finishReasons[i])
        }
        XCTAssertEqual(forced.certifiedSteps, 0)
        XCTAssertGreaterThan(forced.stats.offers, 0)
        XCTAssertEqual(forced.stats.certified, 0)
        XCTAssertEqual(forced.stats.fallbacks, forced.stats.offers)
        XCTAssertEqual(forced.stats.offers, forced.offerLog.count)
        XCTAssertTrue(forced.offerLog.allSatisfy { $0.decodePhase })
        XCTAssertEqual(forced.headBuilds, 0)
        XCTAssertFalse(forced.headBuilt)
    }

    // MARK: - Direct head equivalence (rows 1...4, greedy + sampled)

    /// Greedy rows 1...4 over several hidden seeds: certified tokens and
    /// non-finite flags equal the full projection's argmax/flags bit-for-bit.
    func testDirectHeadGreedyRowsOneThroughFourEqualFullProjection() throws {

        try requireGPU()
        let model = try makeTinyModel()
        var singleRowCertified = 0
        for rows in 1 ... 4 {
            for seed in UInt64(100) ... UInt64(103) {
                let hidden = syntheticHidden(
                    rows: rows, hiddenSize: Fixture.hiddenSize, seed: seed, scale: 0.7)
                let outcome = exerciseDirect(
                    model, hidden: hidden, greedy: Array(repeating: true, count: rows),
                    temperature: 0, noiseSeed: seed)
                XCTAssertEqual(outcome.offers, 1)
                XCTAssertEqual(
                    outcome.certified + outcome.fallbacks, 1, "rows \(rows) seed \(seed)")
                if rows == 1 {
                    XCTAssertTrue(
                        outcome.request.isFulfilled, "v1 certifies single-row greedy")
                    XCTAssertEqual(outcome.certified, 1)
                    XCTAssertEqual(outcome.fallbacks, 0)
                    singleRowCertified += outcome.certified
                    let tokens = try XCTUnwrap(outcome.request.tokens).asArray(Int32.self)
                    let flags = try XCTUnwrap(outcome.request.nonFinite).asArray(Int32.self)
                    XCTAssertEqual(tokens, outcome.referenceTokens, "seed \(seed)")
                    XCTAssertEqual(flags, outcome.referenceFlags, "seed \(seed)")
                    XCTAssertNotNil(outcome.request.candidateCounts)
                    XCTAssertEqual(outcome.returnedLogits.shape, [1, 1, 1])
                } else {
                    // v1 certifies only single-row greedy; larger rows must
                    // decline the offer and return the unchanged full product.
                    XCTAssertFalse(
                        outcome.request.isFulfilled, "rows \(rows) beyond v1 single-row greedy")
                    XCTAssertEqual(outcome.fallbacks, 1)
                    XCTAssertEqual(outcome.certified, 0)
                    XCTAssertEqual(
                        outcome.returnedLogits.asType(.float32).asArray(Float.self).map(
                            \.bitPattern),
                        outcome.baselineLogits.asType(.float32).asArray(Float.self).map(
                            \.bitPattern),
                        "rows \(rows) fallback returns unchanged full-projection logits")
                }
            }
        }
        XCTAssertGreaterThan(singleRowCertified, 0, "single-row greedy must certify")
    }

    /// Temperature-only rows 1...4 at T=0.7 and T=1.0 with fixed seeds: the
    /// certified race tokens equal `argmax(softmax(logits / T) / noise)` on
    /// the full projection bit-for-bit.
    func testDirectHeadTemperatureOnlyRowsOneThroughFourEqualFullProjectionFixedSeeds() throws {

        try requireGPU()
        let model = try makeTinyModel()
        for rows in 1 ... 4 {
            for temperature: Float in [0.7, 1.0] {
                for seed in UInt64(200) ... UInt64(202) {
                    let hidden = syntheticHidden(
                        rows: rows, hiddenSize: Fixture.hiddenSize, seed: seed, scale: 0.7)
                    let outcome = exerciseDirect(
                        model, hidden: hidden,
                        greedy: Array(repeating: false, count: rows),
                        temperature: temperature, noiseSeed: seed &+ 17)
                    XCTAssertEqual(outcome.offers, 1)
                    XCTAssertEqual(
                        outcome.certified + outcome.fallbacks, 1,
                        "rows \(rows) T=\(temperature) seed \(seed)")
                    // v1 certifies only single-row greedy: every temperature-only
                    // offer declines, counts a fallback and returns the unchanged
                    // full logits (exact same fixed-seed stream as plain sampling).
                    XCTAssertFalse(
                        outcome.request.isFulfilled,
                        "rows \(rows) T=\(temperature) seed \(seed) race must fall back")
                    XCTAssertEqual(outcome.fallbacks, 1)
                    XCTAssertEqual(outcome.certified, 0)
                    XCTAssertEqual(
                        outcome.returnedLogits.asType(.float32).asArray(Float.self)
                            .map(\.bitPattern),
                        outcome.baselineLogits.asType(.float32).asArray(Float.self)
                            .map(\.bitPattern))
                }
            }
        }
    }

    /// Mixed greedy + temperature-only rows in one offer (the sampler's
    /// per-row `which(greedy, argmax, raced)` draw) stay token-exact.
    func testDirectHeadMixedGreedyAndSampledRowsEqualFullProjection() throws {

        try requireGPU()
        let model = try makeTinyModel()
        let greedy = [true, false, true, false]
        let hidden = syntheticHidden(
            rows: greedy.count, hiddenSize: Fixture.hiddenSize, seed: 300, scale: 0.7)
        let outcome = exerciseDirect(
            model, hidden: hidden, greedy: greedy, temperature: 0.7, noiseSeed: 301)
        XCTAssertEqual(outcome.offers, 1)
        XCTAssertFalse(outcome.request.isFulfilled, "mixed rows are not certified in v1")
        XCTAssertEqual(outcome.fallbacks, 1)
        XCTAssertEqual(outcome.certified, 0)
        XCTAssertEqual(
            outcome.returnedLogits.asType(.float32).asArray(Float.self).map(\.bitPattern),
            outcome.baselineLogits.asType(.float32).asArray(Float.self).map(\.bitPattern))
    }

    /// NaN and huge hidden rows either certify with the exact full-projection
    /// token/flag or fall back to the unchanged full projection; either way no
    /// wrong token is returned and a fallback increments the counter.
    func testDirectHeadNaNAndHugeHiddenFallBackSafelyOrMatchFullProjection() throws {
        try requireGPU()
        let model = try makeTinyModel()
        let hiddenSize = Fixture.hiddenSize
        // Single-row greedy cases so the geometry reaches the head's own
        // non-finite/huge guard rather than only the row-count guard.
        func hiddenRow(edits: [(Int, Float)]) -> MLXArray {
            var values = [Float](repeating: 0, count: hiddenSize)
            for col in 0 ..< hiddenSize {
                values[col] = Float(sin(Double(col * 13)) * 0.6)
            }
            for (col, value) in edits { values[col] = value }
            let hidden = MLXArray(values, [1, 1, hiddenSize]).asType(.bfloat16)
            eval(hidden)
            return hidden
        }
        let cases: [(String, [(Int, Float)])] = [
            ("nan", [(7, .nan)]),
            ("huge", [(19, 1e30), (20, -1e30)]),
            ("large", [(3, 1e20)]),
        ]
        for (name, edits) in cases {
            let outcome = exerciseDirect(
                model, hidden: hiddenRow(edits: edits), greedy: [true], temperature: 0,
                noiseSeed: 777)
            XCTAssertEqual(outcome.offers, 1, name)
            XCTAssertEqual(outcome.certified + outcome.fallbacks, 1, name)
            if outcome.request.isFulfilled {
                // Large finite rows may still certify with exact tokens/flags.
                let tokens = try XCTUnwrap(outcome.request.tokens).asArray(Int32.self)
                let flags = try XCTUnwrap(outcome.request.nonFinite).asArray(Int32.self)
                XCTAssertEqual(tokens, outcome.referenceTokens, name)
                XCTAssertEqual(flags, outcome.referenceFlags, name)
                XCTAssertEqual(outcome.certified, 1, name)
            } else {
                XCTAssertEqual(outcome.fallbacks, 1, name)
                XCTAssertEqual(outcome.certified, 0, name)
                XCTAssertEqual(
                    outcome.returnedLogits.asType(.float32).asArray(Float.self).map(\.bitPattern),
                    outcome.baselineLogits.asType(.float32).asArray(Float.self).map(\.bitPattern),
                    "\(name) fallback returns unchanged full-projection logits")
            }
            if name == "nan" || name == "huge" {
                XCTAssertFalse(outcome.request.isFulfilled, "\(name) must fall back")
            }
        }
    }

    // MARK: - Engine matrix (rows 1...4, prompts, greedy + sampled, top-k)

    private func greedyRequests(prompts: [[Int]]) -> [CBv2Request] {
        prompts.enumerated().map { i, prompt in
            CBv2Request(
                id: CBv2RequestID(UInt64(i + 1)), promptTokens: prompt,
                sampling: CBv2SamplingParams(temperature: 0), maxTokens: 12)
        }
    }

    /// Engine-level matrix: the certified path through `EngineV2`'s offered
    /// `CBv2CertifiedTokenRequest` produces token- and finish-reason-identical
    /// streams to the gate-off parent path over several prompts, greedy rows
    /// 1...4 and temperature 0.7/1.0 fixed seeds. v1 certifies only single-row
    /// greedy steps; every other row shape or race is a counted fallback to the
    /// unchanged full projection and still matches the parent bit-for-bit.
    func testEngineCertifiedPathMatchesParentForRowsOneThroughFourGreedyAndSampled()
        async
        throws
    {
        try requireGPU()
        let model = try makeTinyModel()
        let baseline = try await run(
            model, gateEnabled: false, requests: mixedRequests(rows: 1))
        XCTAssertEqual(baseline.certifiedSteps, 0)
        XCTAssertEqual(baseline.stats.offers, 0)
        XCTAssertEqual(baseline.headBuilds, 0)
        XCTAssertTrue(baseline.offerLog.isEmpty)

        let prompts: [[Int]] = [
            [5, 17, 29, 41, 53],
            [3, 7, 11, 19, 23, 31, 43, 59],
            [100, 200, 300, 400, 500],
            [9, 27, 45, 63],
        ]
        var certifiedSteps = 0
        var certifiedRows = 0
        for prompt in prompts {
            let requests = greedyRequests(prompts: [prompt])
            let parent = try await run(model, gateEnabled: false, requests: requests)
            let certified = try await run(model, gateEnabled: true, requests: requests)
            XCTAssertEqual(certified.tokens, parent.tokens, "greedy prompt \(prompt)")
            XCTAssertEqual(certified.finishReasons, parent.finishReasons)
            XCTAssertEqual(parent.certifiedSteps, 0)
            XCTAssertEqual(parent.stats.offers, 0)
            XCTAssertGreaterThan(certified.stats.offers, 0, "offers must exist")
            XCTAssertEqual(
                certified.stats.offers, certified.stats.certified + certified.stats.fallbacks)
            XCTAssertEqual(certified.stats.certified, certified.certifiedSteps)
            XCTAssertEqual(certified.certifiedRows, certified.certifiedSteps, "single row")
            XCTAssertEqual(certified.offerLog.count, certified.stats.offers)
            XCTAssertTrue(
                certified.offerLog.allSatisfy { $0.rows == 1 && $0.decodePhase },
                "single-row greedy offers are decode phase")
            XCTAssertEqual(certified.headBuilds, 1)
            XCTAssertTrue(certified.headBuilt)
            certifiedSteps += certified.certifiedSteps
            certifiedRows += certified.certifiedRows
        }
        XCTAssertGreaterThan(certifiedSteps, 0, "single-row greedy must certify")
        XCTAssertEqual(certifiedRows, certifiedSteps)

        // Rows 2...4 (greedy and mixed): v1 rejects multi-row offers as
        // uncertified, so every multi-row step runs the full projection for the
        // whole batch. A row can still be certified on a solo step (all
        // requests are submitted concurrently and one prompt length can be
        // prefilled alone, and finish order can leave a single greedy row), so
        // the invariant is that every certified step certifies exactly one row
        // and every multi-row offer is a counted fallback; tokens always equal
        // the parent.
        for rows in 2 ... 4 {
            let cases: [(String, [CBv2Request])] = [
                ("greedy", greedyRequests(prompts: Array(prompts.prefix(rows)))),
                ("mixed", mixedRequests(rows: rows)),
            ]
            for (label, requests) in cases {
                let parent = try await run(model, gateEnabled: false, requests: requests)
                let certified = try await run(model, gateEnabled: true, requests: requests)
                for i in requests.indices {
                    XCTAssertEqual(
                        certified.tokens[i], parent.tokens[i],
                        "rows \(rows) \(label) request \(i)")
                    XCTAssertEqual(certified.finishReasons[i], parent.finishReasons[i])
                }
                XCTAssertEqual(parent.certifiedSteps, 0, "rows \(rows) \(label) parent")
                XCTAssertGreaterThan(certified.stats.offers, 0, "rows \(rows) \(label) offers")
                XCTAssertEqual(
                    certified.stats.offers, certified.stats.certified + certified.stats.fallbacks,
                    "rows \(rows) \(label) offers accounting")
                XCTAssertEqual(
                    certified.offerLog.count, certified.stats.offers,
                    "rows \(rows) \(label) recorded offers")
                XCTAssertTrue(
                    certified.offerLog.allSatisfy { $0.decodePhase },
                    "rows \(rows) \(label) offers are decode phase")
                let multiRowOffers = certified.offerLog.filter { $0.rows > 1 }.count
                let singleRowOffers = certified.offerLog.filter { $0.rows == 1 }.count
                XCTAssertGreaterThan(
                    multiRowOffers, 0, "rows \(rows) \(label) must exercise multi-row steps")
                XCTAssertGreaterThanOrEqual(
                    certified.stats.fallbacks, multiRowOffers,
                    "rows \(rows) \(label) multi-row offers fall back")
                XCTAssertEqual(
                    certified.stats.certified, certified.certifiedSteps,
                    "rows \(rows) \(label) certified counters")
                XCTAssertEqual(
                    certified.certifiedRows, certified.certifiedSteps,
                    "rows \(rows) \(label) certifies single-row steps only")
                XCTAssertLessThanOrEqual(
                    certified.certifiedSteps, singleRowOffers,
                    "rows \(rows) \(label) certified steps need a solo offer")
            }
        }

        // Temperature-only single-row prompts: v1 declines the race and keeps
        // the full projection, with fixed-seed tokens identical to the parent.
        for (temperature, seed) in [(Float(0.7), UInt64(9)), (Float(1.0), UInt64(42))] {
            let requests = requests(rows: 1, temperature: temperature, seed: seed)
            let parent = try await run(model, gateEnabled: false, requests: requests)
            let certified = try await run(model, gateEnabled: true, requests: requests)
            XCTAssertEqual(certified.tokens, parent.tokens, "T=\(temperature)")
            XCTAssertEqual(parent.certifiedSteps, 0, "T=\(temperature) parent")
            XCTAssertEqual(certified.certifiedSteps, 0, "T=\(temperature) not certified in v1")
            XCTAssertGreaterThan(certified.stats.offers, 0, "T=\(temperature) offers")
            XCTAssertEqual(certified.stats.certified, 0, "T=\(temperature)")
            XCTAssertEqual(
                certified.stats.fallbacks, certified.stats.offers, "T=\(temperature)")
            XCTAssertEqual(certified.offerLog.count, certified.stats.offers)
            XCTAssertTrue(
                certified.offerLog.allSatisfy { $0.decodePhase && $0.rows == 1 },
                "T=\(temperature) single-row decode offers")
        }
    }

    /// Any sampler transform other than temperature (top-k, top-p, min-p,
    /// penalties, logit bias, logprobs) clears `appliesOnlyTemperature`, so
    /// the sampler never plans an offer: `offers == 0`, zero certified steps,
    /// and outputs equal plain sampling. (Greedy rows ignore top-k/top-p/min-p
    /// as argmax-invariant in the existing seam, matching CBv2CertifiedTokenTests.)
    func testEngineTopKTopPPenaltiesBiasAndLogprobsBlockOffersAndEqualPlainSampling()
        async
        throws
    {
        try requireGPU()
        let model = try makeTinyModel()
        let sampled: [(String, CBv2SamplingParams)] = [
            ("topK1", CBv2SamplingParams(temperature: 0.7, topK: 1, seed: 3)),
            ("topK5", CBv2SamplingParams(temperature: 0.7, topK: 5, seed: 3)),
            ("topK64", CBv2SamplingParams(temperature: 0.7, topK: 64, seed: 3)),
            ("topP", CBv2SamplingParams(temperature: 0.7, topP: 0.9, seed: 3)),
            ("minP", CBv2SamplingParams(temperature: 0.7, minP: 0.1, seed: 3)),
            ("repetition", CBv2SamplingParams(temperature: 0.7, repetitionPenalty: 1.3, seed: 3)),
            ("frequency", CBv2SamplingParams(temperature: 0.7, frequencyPenalty: 0.5, seed: 3)),
            ("presence", CBv2SamplingParams(temperature: 0.7, presencePenalty: 0.5, seed: 3)),
            ("bias", CBv2SamplingParams(temperature: 0.7, seed: 3, logitBias: [3: 2])),
            ("logprobs", CBv2SamplingParams(temperature: 0.7, seed: 3, topLogprobs: 2)),
        ]
        let greedy: [(String, CBv2SamplingParams)] = [
            ("greedy-bias", CBv2SamplingParams(temperature: 0, logitBias: [3: 2])),
            ("greedy-repetition", CBv2SamplingParams(temperature: 0, repetitionPenalty: 1.3)),
            ("greedy-frequency", CBv2SamplingParams(temperature: 0, frequencyPenalty: 0.5)),
            ("greedy-presence", CBv2SamplingParams(temperature: 0, presencePenalty: 0.5)),
            ("greedy-logprobs", CBv2SamplingParams(temperature: 0, topLogprobs: 2)),
        ]
        for (name, params) in sampled + greedy {
            let requests = [
                CBv2Request(
                    id: CBv2RequestID(1),
                    promptTokens: [5, 17, 29, 41, 53], sampling: params, maxTokens: 12)
            ]
            let parent = try await run(model, gateEnabled: false, requests: requests)
            let gated = try await run(model, gateEnabled: true, requests: requests)
            XCTAssertEqual(parent.certifiedSteps, 0, name)
            XCTAssertEqual(gated.certifiedSteps, 0, "\(name) must not certify")
            XCTAssertEqual(gated.stats.offers, 0, "\(name) offers")
            XCTAssertEqual(gated.stats.certified, 0, "\(name) certified")
            XCTAssertEqual(gated.stats.fallbacks, 0, "\(name) fallbacks")
            XCTAssertEqual(gated.tokens, parent.tokens, "\(name) tokens")
            XCTAssertEqual(gated.finishReasons, parent.finishReasons, "\(name) finish")
        }
    }

    /// Force fallback while the offer is active: every step counts an offer
    /// and a fallback, builds no head, takes no certified step, and returns
    /// token-identical outputs to the parent path.
    func testEngineForceFallbackCountsEveryOfferAndMatchesParentTokens() async throws {

        try requireGPU()
        let model = try makeTinyModel()
        let requests = mixedRequests(rows: 3)
        let parent = try await run(model, gateEnabled: false, requests: requests)
        let fallback = try await run(
            model, gateEnabled: true, forceFallback: true, requests: requests)
        for i in requests.indices {
            XCTAssertEqual(fallback.tokens[i], parent.tokens[i], "fallback request \(i)")
            XCTAssertEqual(fallback.finishReasons[i], parent.finishReasons[i])
        }
        XCTAssertEqual(fallback.certifiedSteps, 0, "force fallback never certifies")
        XCTAssertGreaterThan(fallback.stats.offers, 0)
        XCTAssertEqual(fallback.stats.certified, 0)
        XCTAssertEqual(fallback.stats.fallbacks, fallback.stats.offers)
        XCTAssertEqual(fallback.headBuilds, 0, "force fallback builds no head")
        XCTAssertFalse(fallback.headBuilt)
    }

    /// A model whose tied head geometry cannot be certified (untied lm_head)
    /// but that still claims the seam falls back to the full projection for
    /// every offer with identical tokens and a counted fallback.
    func testEngineUnsupportedHeadGeometryFallsBackWithIdenticalTokens() async throws {

        try requireGPU()
        let model = try makeTinyModel(tieWordEmbeddings: false)
        let requests = mixedRequests(rows: 2)
        let parent = try await run(model, gateEnabled: false, requests: requests)
        let unsupported = try await run(
            model, gateEnabled: true, forceClaimSupport: true, requests: requests)
        for i in requests.indices {
            XCTAssertEqual(unsupported.tokens[i], parent.tokens[i], "geometry fallback req \(i)")
            XCTAssertEqual(unsupported.finishReasons[i], parent.finishReasons[i])
        }
        XCTAssertEqual(unsupported.certifiedSteps, 0)
        XCTAssertGreaterThan(unsupported.stats.offers, 0)
        XCTAssertEqual(unsupported.stats.certified, 0)
        XCTAssertEqual(unsupported.stats.fallbacks, unsupported.stats.offers)
        XCTAssertEqual(unsupported.headBuilds, 0)
    }
}

extension Gemma4CertifiedHeadEquivalenceTests {
    /// Decode-shaped prefill steps (one-token prompt or a one-token final prompt
    /// chunk) must never take a certified offer: the engine only offers when
    /// every row feeds a generated decode token, the request carries
    /// `decodePhase`, and the Gemma 4 hook declines a prefill-phase request
    /// directly.
    func testPrefillPhaseOneTokenPromptAndFinalChunkNeverOfferCertification() async throws {
        try requireGPU()
        let model = try makeTinyModel()

        // Direct model check: a prefill-phase request is declined and returns
        // unchanged full logits with a counted fallback.
        let hidden = syntheticHidden(
            rows: 1, hiddenSize: Fixture.hiddenSize, seed: 411, scale: 0.7)
        let baseline = Gemma4CertifiedHeadGate.$enabledOverride.withValue(false) {
            let out = model.applyLMHead(hidden)
            eval(out)
            return out
        }
        let prefillRequest = CBv2CertifiedTokenRequest(
            vocabularySize: Fixture.vocabSize, greedy: [true], temperature: nil, noise: nil,
            decodePhase: false)
        model.certifiedTokenStats.reset()
        let returned = Gemma4CertifiedHeadGate.$enabledOverride.withValue(true) {
            CBv2CertifiedTokenRequest.$current.withValue(prefillRequest) {
                let out = model.applyLMHead(hidden)
                eval(out)
                return out
            }
        }
        XCTAssertFalse(prefillRequest.isFulfilled, "prefill-phase request never fulfills")
        XCTAssertEqual(
            returned.asType(.float32).asArray(Float.self).map(\.bitPattern),
            baseline.asType(.float32).asArray(Float.self).map(\.bitPattern),
            "prefill-phase request returns unchanged full logits")
        XCTAssertEqual(model.certifiedTokenStats.snapshot.fallbacks, 1)
        XCTAssertEqual(model.certifiedTokenStats.snapshot.certified, 0)

        // Engine check: a 1-token prompt with maxTokens 1. Its decode-shaped
        // prefill step must not offer; after that EngineV2 may still launch one
        // optimistic chained-decode successor (pure decode, discarded once the
        // request reaches maxTokens), so at most that one decode offer may
        // exist. Every recorded offer must be decode phase with one row.
        let oneToken = CBv2Request(
            id: CBv2RequestID(1), promptTokens: [5],
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 1)
        let parentOne = try await run(model, gateEnabled: false, requests: [oneToken])
        let certOne = try await run(model, gateEnabled: true, requests: [oneToken])
        XCTAssertEqual(certOne.tokens, parentOne.tokens)
        XCTAssertEqual(certOne.stats.offers, certOne.stats.certified + certOne.stats.fallbacks)
        XCTAssertEqual(certOne.offerLog.count, certOne.stats.offers)
        XCTAssertTrue(
            certOne.offerLog.allSatisfy { $0.decodePhase && $0.rows == 1 },
            "1-token prompt prefill step never offers")
        XCTAssertLessThanOrEqual(
            certOne.stats.offers, 1, "only the optimistic chained decode successor may offer")
        XCTAssertEqual(certOne.certifiedRows, certOne.certifiedSteps)
        XCTAssertLessThanOrEqual(certOne.certifiedSteps, 1)

        // Engine check: a prompt one token longer than the 16-token prefill
        // chunk ends in a one-token final chunk; its prefill-shaped final chunk
        // must not offer, and with maxTokens 1 only an optimistic chained decode
        // successor may offer.
        let chunkedPrompt = Array(1 ... 17)
        let finalChunk = CBv2Request(
            id: CBv2RequestID(1), promptTokens: chunkedPrompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 1)
        let parentChunk = try await run(model, gateEnabled: false, requests: [finalChunk])
        let certChunk = try await run(model, gateEnabled: true, requests: [finalChunk])
        XCTAssertEqual(certChunk.tokens, parentChunk.tokens)
        XCTAssertEqual(
            certChunk.stats.offers, certChunk.stats.certified + certChunk.stats.fallbacks)
        XCTAssertEqual(certChunk.offerLog.count, certChunk.stats.offers)
        XCTAssertTrue(
            certChunk.offerLog.allSatisfy { $0.decodePhase && $0.rows == 1 },
            "1-token final prompt chunk never offers in prefill phase")
        XCTAssertLessThanOrEqual(
            certChunk.stats.offers, 1, "only the optimistic chained decode successor may offer")
        XCTAssertEqual(certChunk.certifiedRows, certChunk.certifiedSteps)
        XCTAssertLessThanOrEqual(certChunk.certifiedSteps, 1)
    }
}

/// Opt-in real-model equivalence and benchmark receipts. Loads a local Gemma 4
/// checkpoint from `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL` through the LLM
/// factory and requires the exclusive GPU lane (`DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`),
/// matching the heavy-GPU test convention. Skips cleanly when either is absent.
final class Gemma4CertifiedHeadRealModelTests: XCTestCase {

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

    /// Real-model equivalence: with a certifiable (affine 8-bit group-64 tied)
    /// head the certified path through the same `EngineV2` and production
    /// model equals the full projection token-for-token over several prompts,
    /// greedy and fixed-seed temperature-only rows. With an unsupported head
    /// geometry (the production qat-4bit 4-bit group-64 embedding) gate on must
    /// be an honest no-op: unsupported conformance, no offers, no head build,
    /// zero certified steps and parent-identical tokens.
    func testRealModelCertifiedPathMatchesParentAcrossPromptsGreedyAndSampled() async throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu,
            "certified head kernels require the GPU")
        guard let path = environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL"] else {
            throw XCTSkip("set DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL")
        }
        let directory = URL(fileURLWithPath: path)
        let container = try await LLMModelFactory.shared.loadContainer(
            from: directory, using: #huggingFaceTokenizerLoader())
        let result = try await container.perform {
            (context: ModelContext) async throws -> (steps: Int, geometrySupported: Bool) in
            let textModel = try gemma4TextModel(from: context.model)
            let geometrySupported = textModel.certifiedHeadGeometrySupported
            let vocab = textModel.vocabularySize
            let kinds = textModel.cbv2LayerKinds
            let prompts = [
                gemma4SyntheticPrompt(length: 32, seed: 1729, vocabSize: vocab),
                gemma4SyntheticPrompt(length: 64, seed: 2718, vocabSize: vocab),
                gemma4SyntheticPrompt(length: 96, seed: 3141, vocabSize: vocab),
            ]
            let sampling: [CBv2SamplingParams] = [
                CBv2SamplingParams(temperature: 0),
                CBv2SamplingParams(temperature: 0.7, seed: 1729),
                CBv2SamplingParams(temperature: 1.0, seed: 42),
            ]
            let parentHarness = Gemma4CertifiedHeadEquivalenceTests.CertifiedHarnessModel(
                textModel, gateEnabled: false)
            let certifiedHarness = Gemma4CertifiedHeadEquivalenceTests.CertifiedHarnessModel(
                textModel, gateEnabled: true)
            let parentEngine = gemma4RealEngine(
                model: parentHarness, layerKinds: kinds)
            let certifiedEngine = gemma4RealEngine(
                model: certifiedHarness, layerKinds: kinds)
            textModel.certifiedTokenStats.reset()
            // Both engines use the same request IDs: CBv2DefaultSampler keys a
            // fixed-seed sample on (seed, requestID, step).
            for (promptIndex, prompt) in prompts.enumerated() {
                for (samplingIndex, params) in sampling.enumerated() {
                    let parent = try await gemma4RunSingle(
                        engine: parentEngine, id: UInt64(1000 + promptIndex * 10 + samplingIndex),
                        tokens: prompt, sampling: params, maxTokens: 16)
                    let certified = try await gemma4RunSingle(
                        engine: certifiedEngine,
                        id: UInt64(1000 + promptIndex * 10 + samplingIndex), tokens: prompt,
                        sampling: params, maxTokens: 16)
                    XCTAssertEqual(
                        certified.tokens, parent.tokens,
                        "prompt \(promptIndex) sampling \(samplingIndex)")
                    XCTAssertEqual(
                        certified.finishReason, parent.finishReason,
                        "prompt \(promptIndex) sampling \(samplingIndex)")
                }
            }
            XCTAssertEqual(parentEngine.certifiedTokenSteps, 0)
            let steps = certifiedEngine.certifiedTokenSteps
            let snapshot = textModel.certifiedTokenStats.snapshot
            if geometrySupported {
                XCTAssertTrue(certifiedHarness.cbv2SupportsCertifiedTokens)
                XCTAssertGreaterThan(steps, 0, "certified path must run on the real model")
                XCTAssertGreaterThan(snapshot.certified, 0)
                XCTAssertGreaterThan(snapshot.fallbacks, 0, "sampled rows fall back in v1")
                XCTAssertEqual(snapshot.offers, snapshot.certified + snapshot.fallbacks)
                XCTAssertEqual(textModel.certifiedHead.buildCount, 1)
                XCTAssertTrue(textModel.certifiedHead.isBuilt)
            } else {
                XCTAssertFalse(textModel.cbv2SupportsCertifiedTokens)
                XCTAssertFalse(certifiedHarness.cbv2SupportsCertifiedTokens)
                XCTAssertEqual(steps, 0, "unsupported head geometry must never certify")
                XCTAssertEqual(snapshot.offers, 0, "unsupported head geometry takes no offers")
                XCTAssertEqual(snapshot.certified, 0)
                XCTAssertEqual(snapshot.fallbacks, 0)
                XCTAssertEqual(textModel.certifiedHead.buildCount, 0)
                XCTAssertFalse(textModel.certifiedHead.isBuilt)
            }
            await parentEngine.shutdown()
            await certifiedEngine.shutdown()
            return (steps, geometrySupported)
        }
        if result.geometrySupported {
            XCTAssertGreaterThan(result.steps, 0)
        } else {
            XCTAssertEqual(result.steps, 0)
        }
    }

    /// One measured decode receipt for the ABBA benchmark script. The script
    /// launches a fresh process per cell with the cell's environment; this
    /// test asserts the environment matches `..._BENCH_MODE` and prints one
    /// `GEMMA4_CERTIFIED_HEAD_RECEIPT {json}` line.
    func testRealModelABBAReceipt() async throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu,
            "certified head kernels require the GPU")
        let mode = environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MODE"] ?? "current"
        let expectGate = mode == "certified" || mode == "fallback"
        let expectForce = mode == "fallback"
        if mode == "baseline" || mode == "certified" || mode == "fallback" {
            XCTAssertEqual(
                Gemma4CertifiedHeadGate.enabledInProcess, expectGate,
                "bench mode \(mode) env gate mismatch")
            XCTAssertEqual(
                Gemma4CertifiedHeadGate.forceFallbackInProcess, expectForce,
                "bench mode \(mode) force-fallback env mismatch")
        }
        let steps = Int(environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_STEPS"] ?? "") ?? 128
        let promptTokens =
            Int(environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_PROMPT_TOKENS"] ?? "") ?? 64
        guard let path = environment["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL"] else {
            throw XCTSkip("set DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL")
        }
        let directory = URL(fileURLWithPath: path)
        let container = try await LLMModelFactory.shared.loadContainer(
            from: directory, using: #huggingFaceTokenizerLoader())
        let json = try await container.perform {
            (context: ModelContext) async throws -> String in
            let textModel = try gemma4TextModel(from: context.model)
            let vocab = textModel.vocabularySize
            let kinds = textModel.cbv2LayerKinds
            let prompt = gemma4SyntheticPrompt(
                length: promptTokens, seed: 1729, vocabSize: vocab)
            let sampledSteps = min(steps, 64)
            let embedding = textModel.model.embedTokens
            let quantized = embedding as? QuantizedEmbedding
            let geometrySupported = textModel.certifiedHeadGeometrySupported
            let adapter = CBv2SteppableLanguageModelAdapter(textModel)
            textModel.certifiedTokenStats.reset()
            MLX.Memory.peakMemory = 0
            let engine = gemma4RealEngine(model: adapter, layerKinds: kinds)
            let greedy = try await gemma4RunSingle(
                engine: engine, id: 9001, tokens: prompt,
                sampling: CBv2SamplingParams(temperature: 0), maxTokens: steps)
            let sampled = try await gemma4RunSingle(
                engine: engine, id: 9002, tokens: prompt,
                sampling: CBv2SamplingParams(temperature: 0.7, seed: 1729),
                maxTokens: sampledSteps)
            let certifiedSteps = engine.certifiedTokenSteps
            let certifiedRows = engine.certifiedTokenRows
            let peakMemory = MLX.Memory.peakMemory
            let activeMemory = MLX.Memory.activeMemory
            let gpuPeak = MLX.GPU.peakMemory
            let snapshot = textModel.certifiedTokenStats.snapshot
            let builds = textModel.certifiedHead.buildCount
            let built = textModel.certifiedHead.isBuilt
            await engine.shutdown()
            // Non-timed probe: record real candidate-row telemetry from a few
            // greedy decode steps (the request seam carries candidateCounts).
            let telemetryModel = Gemma4CertifiedTelemetryModel(textModel)
            let probeEngine = gemma4RealEngine(model: telemetryModel, layerKinds: kinds)
            _ = try await gemma4RunSingle(
                engine: probeEngine, id: 9100, tokens: prompt,
                sampling: CBv2SamplingParams(temperature: 0), maxTokens: min(steps, 8))
            await probeEngine.shutdown()
            let candidates = telemetryModel.snapshot
            let headStats = textModel.certifiedHeadIfSupported()?.statistics
            if mode == "certified" {
                if geometrySupported {
                    XCTAssertTrue(textModel.cbv2SupportsCertifiedTokens)
                    XCTAssertGreaterThan(certifiedSteps, 0, "certified cell must certify")
                    XCTAssertGreaterThan(snapshot.certified, 0)
                    XCTAssertEqual(snapshot.offers, snapshot.certified + snapshot.fallbacks)
                    XCTAssertEqual(builds, 1)
                    XCTAssertTrue(built)
                } else {
                    XCTAssertFalse(
                        textModel.cbv2SupportsCertifiedTokens,
                        "unsupported head geometry is not certifiable")
                    XCTAssertEqual(
                        certifiedSteps, 0,
                        "unsupported geometry (qat-4bit) stays on the full projection")
                    XCTAssertEqual(snapshot.offers, 0)
                    XCTAssertEqual(snapshot.certified, 0)
                    XCTAssertEqual(builds, 0)
                    XCTAssertFalse(built)
                }
            } else if mode == "baseline" || mode == "fallback" {
                XCTAssertEqual(certifiedSteps, 0, "\(mode) cell must not certify")
            }
            let receipt: [String: Any] = [
                "mode": mode,
                "model_type": textModel.configuration.modelType,
                "hidden_size": textModel.configuration.hiddenSize,
                "vocab_size": vocab,
                "tie_word_embeddings": textModel.configuration.tieWordEmbeddings,
                "embedding_quantized": quantized != nil,
                "embedding_bits": quantized?.bits ?? 0,
                "embedding_group_size": quantized?.groupSize ?? 0,
                "gate_enabled": Gemma4CertifiedHeadGate.enabledInProcess,
                "force_fallback": Gemma4CertifiedHeadGate.forceFallbackInProcess,
                "certified_support": textModel.cbv2SupportsCertifiedTokens,
                "head_geometry_supported": geometrySupported,
                "prompt_tokens": prompt.count,
                "steps": steps,
                "sampled_steps": sampledSteps,
                "greedy_tokens": greedy.tokens,
                "greedy_token_count": greedy.tokens.count,
                "greedy_token_hash": gemma4TokenHash(greedy.tokens),
                "greedy_finish": String(describing: greedy.finishReason),
                "sampled_tokens": sampled.tokens,
                "sampled_token_count": sampled.tokens.count,
                "sampled_token_hash": gemma4TokenHash(sampled.tokens),
                "sampled_finish": String(describing: sampled.finishReason),
                "decode_tps": greedy.decodeTPS,
                "sampled_decode_tps": sampled.decodeTPS,
                "mlx_peak_memory_bytes": Int(peakMemory),
                "mlx_active_memory_bytes": Int(activeMemory),
                "gpu_peak_memory_bytes": Int(gpuPeak),
                "certified_steps": certifiedSteps,
                "certified_rows": certifiedRows,
                "head_builds": builds,
                "head_built": built,
                "offers": snapshot.offers,
                "certified": snapshot.certified,
                "fallbacks": snapshot.fallbacks,
                "candidate_rows_last": candidates.last,
                "candidate_rows_sum": candidates.sum,
                "head_selects": headStats?.selects ?? 0,
                "head_certified": headStats?.certified ?? 0,
                "head_fallbacks": headStats?.fallbacks ?? 0,
                "head_last_candidates": headStats?.lastCandidates ?? 0,
            ]
            let data = try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys])
            XCTAssertFalse(greedy.tokens.isEmpty, "greedy decode produced tokens")
            XCTAssertFalse(sampled.tokens.isEmpty, "sampled decode produced tokens")
            return String(decoding: data, as: UTF8.self)
        }
        print("GEMMA4_CERTIFIED_HEAD_RECEIPT \(json)")
    }
}

/// Test-only wrapper that records the candidate-row telemetry from a bound
/// `CBv2CertifiedTokenRequest` without changing the model forward. Used only
/// by a separate non-timed probe in the benchmark receipt.
private final class Gemma4CertifiedTelemetryModel: CBv2SteppableModel, CBv2CertifiedTokenModel {
    let model: Gemma4TextModel
    private let lock = NSLock()
    private var last = 0
    private var sum = 0

    init(_ model: Gemma4TextModel) { self.model = model }

    var cbv2SupportsCertifiedTokens: Bool { model.cbv2SupportsCertifiedTokens }
    var cbv2CertifiedVocabularySize: Int { model.cbv2CertifiedVocabularySize }
    func cbv2WarmCertifiedTokens() { model.cbv2WarmCertifiedTokens() }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        let out = model(tokens, cache: caches.map { $0 as! any KVCache })
        if let request = CBv2CertifiedTokenRequest.current, request.isFulfilled,
            let counts = request.candidateCounts
        {
            let values = counts.asArray(UInt32.self)
            let exacted = Int(values.first ?? 0)
            lock.withLock {
                last = exacted
                sum += exacted
            }
        }
        return out
    }

    var snapshot: (last: Int, sum: Int) { lock.withLock { (last, sum) } }
}

// MARK: - Real-model helpers (stateless so container.perform captures no test case)

private func gemma4TextModel(from model: any LanguageModel) throws -> Gemma4TextModel {
    if let wrapper = model as? Gemma4Model {
        return wrapper.textModel
    }
    if let direct = model as? Gemma4TextModel {
        return direct
    }
    throw NSError(
        domain: "Gemma4CertifiedHeadRealModelTests", code: 1,
        userInfo: [
            NSLocalizedDescriptionKey:
                "loaded model is not Gemma4Model/Gemma4TextModel: \(type(of: model))"
        ])
}

private func gemma4RealEngine(
    model: CBv2SteppableModel, layerKinds: [CBv2LayerKind], kvBytes: Int = 256 << 20
) -> EngineV2 {
    EngineV2(
        model: model,
        layerKinds: layerKinds,
        backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: kvBytes)),
        cacheProvider: CBv2LayerCacheBank(layerKinds: layerKinds),
        sampler: CBv2DefaultSampler(fallbackSeed: 11),
        schedulerConfig: CBv2SchedulerConfig(
            maxConcurrentRequests: 4, maxBatchedTokensPerStep: 1024, prefillChunkSize: 256,
            maxWaiting: 16, enablePrefixCache: false),
        reasoningBudgetsEnabled: false)
}

private struct Gemma4TimedCollection: Sendable {
    var tokens: [Int]
    var finishReason: CBv2FinishReason?
    var decodeTPS: Double
    var firstTokenSeconds: Double
    var lastTokenSeconds: Double
}

private func gemma4Collect(_ stream: AsyncStream<CBv2Event>) async -> Gemma4TimedCollection {
    let submitted = CFAbsoluteTimeGetCurrent()
    var tokens: [Int] = []
    var finish: CBv2FinishReason?
    var first: Double = 0
    var last: Double = 0
    var sawFirst = false
    for await event in stream {
        let now = CFAbsoluteTimeGetCurrent()
        switch event {
        case .delta(_, let newTokens, _):
            guard !newTokens.isEmpty else { continue }
            if !sawFirst {
                sawFirst = true
                first = now - submitted
            }
            last = now - submitted
            tokens.append(contentsOf: newTokens)
        case .finished(let reason, _):
            finish = reason
        }
    }
    let tps: Double =
        tokens.count > 1 && last > first ? Double(tokens.count - 1) / (last - first) : 0
    return Gemma4TimedCollection(
        tokens: tokens, finishReason: finish, decodeTPS: tps, firstTokenSeconds: first,
        lastTokenSeconds: last)
}

private func gemma4RunSingle(
    engine: EngineV2, id: UInt64, tokens: [Int], sampling: CBv2SamplingParams, maxTokens: Int
) async throws -> Gemma4TimedCollection {
    let stream = try engine.submit(
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: tokens, sampling: sampling,
            maxTokens: maxTokens, prefixCacheEnabled: false))
    return await gemma4Collect(stream)
}

private func gemma4SyntheticPrompt(length: Int, seed: UInt64, vocabSize: Int) -> [Int] {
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

private func gemma4TokenHash(_ tokens: [Int]) -> String {
    var data = Data()
    for token in tokens {
        var value = UInt32(token).littleEndian
        withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
    }
    return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}
