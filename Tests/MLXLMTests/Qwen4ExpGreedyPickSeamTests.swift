import Foundation
import MLX
import XCTest

@testable import MLXLLM
@_spi(Diagnostics) @testable import MLXLMCommon

/// A TinyTestModel whose decode forward takes certified-token offers exactly as
/// `Qwen4ExpTextModel` does (`Qwen4ExpGreedyPick.fulfill` on the head's logits,
/// placeholder logits when it fulfills), counting offers and fulfillments.
private final class GreedyPickTinyModel: CBv2SteppableModel, CBv2CertifiedTokenModel {
    let inner: TinyTestModel
    private(set) var offers = 0
    private(set) var fulfilled = 0
    var cbv2SupportsCertifiedTokens: Bool { true }
    var cbv2CertifiedVocabularySize: Int { inner.vocabularySize }

    init(_ inner: TinyTestModel) {
        self.inner = inner
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        let logits = inner.forward(tokens: tokens, caches: caches)
        if CBv2CertifiedTokenRequest.current != nil { offers += 1 }
        if let placeholder = Qwen4ExpGreedyPick.fulfill(
            CBv2CertifiedTokenRequest.current, logits: logits)
        {
            fulfilled += 1
            return placeholder
        }
        return logits
    }
}

/// Allows every token: changes nothing, but is a hard mask the seam must refuse.
private final class GreedyPickOpenConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let maxTokens: Int
    let fallbackTokenID = 0
    let initialState = 0
    private let vocabSize: Int

    init(maxTokens: Int, vocabSize: Int) {
        self.maxTokens = maxTokens
        self.vocabSize = vocabSize
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        remainingTokens > 0 ? Array(0 ..< vocabSize) : []
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        tokenID >= 0 && tokenID < vocabSize ? 0 : nil
    }
}

/// `Qwen4ExpGreedyPick` returns PLACEHOLDER logits when it fulfills an offer, so
/// no step whose logits anything else reads may be fulfilled. The seam's own
/// conditions exclude them (`EngineLoopV2.certifiedTokenRequest`,
/// `CBv2DefaultSampler.planCertifiedTokens`, `LogitsPipelineV2
/// .appliesOnlyTemperature`), and the Qwen4 side fulfills only all-greedy
/// offers. Every case runs the plain model and the fulfilling one on the same
/// requests: each row's tokens, logprobs and finish must be identical, and
/// only the steps the seam may certify are fulfilled.
final class Qwen4ExpGreedyPickSeamTests: XCTestCase {

    struct Collected {
        var tokens: [Int] = []
        /// Each logprob entry as bit patterns: token, logprob, then (token,
        /// logprob) per alternative.
        var logprobs: [[UInt32]] = []
        var finish: String = ""
    }

    private func collect(_ stream: AsyncStream<CBv2Event>) async -> Collected {
        var collected = Collected()
        for await event in stream {
            switch event {
            case .delta(_, let tokens, let logprobs):
                collected.tokens += tokens
                for entry in logprobs ?? [] {
                    collected.logprobs.append(
                        [UInt32(entry.token), entry.logprob.bitPattern]
                            + entry.topLogprobs.flatMap {
                                [UInt32($0.token), $0.logprob.bitPattern]
                            })
                }
            case .finished(let reason, _):
                collected.finish = "\(reason)"
                return collected
            }
        }
        return collected
    }

    private func run(
        _ model: any CBv2SteppableModel, kinds: [CBv2LayerKind], _ requests: [CBv2Request],
        diagnostic: CBv2LogitDiagnosticConfig? = nil
    ) async throws -> (outputs: [Collected], certifiedSteps: Int) {
        let engine = EngineV2(
            model: model, layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 28)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 11),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256, prefillChunkSize: 16,
                maxWaiting: 16, enablePrefixCache: false),
            reasoningBudgetsEnabled: true)
        if let diagnostic { try engine.configureLogitDiagnostic(diagnostic) }
        var streams: [AsyncStream<CBv2Event>] = []
        for request in requests { streams.append(try engine.submit(request)) }
        var outputs: [Collected] = []
        for stream in streams { outputs.append(await collect(stream)) }
        let steps = engine.certifiedTokenSteps
        await engine.shutdown()
        return (outputs, steps)
    }

    /// Request i: a distinct prompt; `maxTokens` longest for the first row, so
    /// the first row is live in every decode step of the batch.
    private func requests(_ sampling: [CBv2SamplingParams]) -> [CBv2Request] {
        sampling.enumerated().map { i, params in
            CBv2Request(
                id: CBv2RequestID(UInt64(i + 1)),
                promptTokens: makePromptTokens(length: 5 + 7 * i, seed: UInt64(51 + i)),
                sampling: params, maxTokens: 40 - 6 * i)
        }
    }

    /// `exactLogprobs` false (batches of several requests): the logprob entries'
    /// count and chosen tokens only. The tiny model's matmuls are not
    /// batch-invariant (its logits move by a few ULPs with the step's row
    /// count) and admission timing sets each step's rows, so two runs of even
    /// the plain model can differ in logprob bits there; `offers == 0` is what
    /// pins those steps to the engine's own sampling.
    private func compare(
        _ name: String, _ requests: [CBv2Request], diagnostic: CBv2LogitDiagnosticConfig? = nil,
        exactLogprobs: Bool = true
    ) async throws -> (model: GreedyPickTinyModel, certifiedSteps: Int) {
        let tiny = TinyTestModel.make()
        let plain = try await run(tiny, kinds: tiny.layerKinds, requests, diagnostic: diagnostic)
        let picking = GreedyPickTinyModel(tiny)
        let picked = try await run(
            picking, kinds: tiny.layerKinds, requests, diagnostic: diagnostic)
        XCTAssertEqual(plain.certifiedSteps, 0, name)
        XCTAssertEqual(picked.certifiedSteps, picking.fulfilled, name)
        XCTAssertEqual(plain.outputs.count, picked.outputs.count, name)
        for (row, (a, b)) in zip(plain.outputs, picked.outputs).enumerated() {
            XCTAssertEqual(a.tokens, b.tokens, "\(name) row \(row) tokens")
            if exactLogprobs {
                XCTAssertEqual(a.logprobs, b.logprobs, "\(name) row \(row) logprobs")
            } else {
                XCTAssertEqual(
                    a.logprobs.map { $0.first }, b.logprobs.map { $0.first },
                    "\(name) row \(row) logprob entries")
            }
            XCTAssertEqual(a.finish, b.finish, "\(name) row \(row) finish")
        }
        return (picking, picked.certifiedSteps)
    }

    /// All-greedy rows: offered, fulfilled, the same streams.
    func testAllGreedyStepsAreFulfilledWithTheSamplersTokens() async throws {
        let result = try await compare(
            "greedy x3", requests(Array(repeating: CBv2SamplingParams(temperature: 0), count: 3)))
        XCTAssertGreaterThan(result.model.fulfilled, 0)
        XCTAssertEqual(result.model.fulfilled, result.model.offers)
    }

    /// LOGPROBS (LP-1; the provider maps `logprobs: true` to `topLogprobs >= 1`):
    /// a greedy logprobs row, alone or in a mixed batch with a plain greedy row
    /// and a temperature row, makes `LogitsPipelineV2.wantsLogprobs` true, so
    /// `appliesOnlyTemperature` is false and `planCertifiedTokens` makes no
    /// offer for any step the row is in: every row samples the full logits,
    /// and the logprobs are today's.
    func testLogprobsRowsAreNeverFulfilledAloneOrMixed() async throws {
        let alone = try await compare(
            "logprobs alone",
            requests([CBv2SamplingParams(temperature: 0, topLogprobs: 1)]))
        XCTAssertEqual(alone.model.offers, 0)
        XCTAssertEqual(alone.model.fulfilled, 0)
        let mixed = try await compare(
            "logprobs + greedy + sampled",
            requests([
                CBv2SamplingParams(temperature: 0, topLogprobs: 3),
                CBv2SamplingParams(temperature: 0),
                CBv2SamplingParams(temperature: 0.7, seed: 5),
            ]), exactLogprobs: false)
        XCTAssertEqual(mixed.model.offers, 0, "no step of the mixed batch is offered")
        XCTAssertEqual(mixed.model.fulfilled, 0)
        let pair = try await compare(
            "logprobs + greedy",
            requests([
                CBv2SamplingParams(temperature: 0, topLogprobs: 2),
                CBv2SamplingParams(temperature: 0),
            ]), exactLogprobs: false)
        XCTAssertEqual(pair.model.offers, 0)
    }

    /// A temperature row next to a greedy row: the seam offers the step (a
    /// temperature-only draw), and the Qwen4 side declines anything not all
    /// greedy, so every row is drawn from the full logits as today.
    func testMixedGreedyAndSampledStepsAreOfferedButNotFulfilled() async throws {
        let result = try await compare(
            "sampled + greedy",
            requests([
                CBv2SamplingParams(temperature: 0.7, seed: 3), CBv2SamplingParams(temperature: 0),
            ]))
        XCTAssertGreaterThan(result.model.offers, 0)
        XCTAssertEqual(result.model.fulfilled, 0)
    }

    /// GRAMMAR / STRUCTURED OUTPUT (token constraints) and reasoning budgets:
    /// `planCertifiedTokens` refuses while `masksLogits` holds, for the whole
    /// step, next to plain greedy rows too.
    func testHardMaskedRowsBlockTheStep() async throws {
        for kind in ["constraint", "budget"] {
            var pair = requests([
                CBv2SamplingParams(temperature: 0), CBv2SamplingParams(temperature: 0),
            ])
            if kind == "constraint" {
                pair[0].tokenConstraint = GreedyPickOpenConstraint(maxTokens: 40, vocabSize: 128)
            } else {
                pair[0].reasoningBudget = try CBv2ReasoningBudget(
                    maximumTokens: 4, openTokenID: 1, closeTokenID: 2, startsInsideThought: false)
            }
            let result = try await compare("\(kind) + greedy", pair)
            XCTAssertEqual(result.model.offers, 0, kind)
            XCTAssertEqual(result.model.fulfilled, 0, kind)
        }
    }

    /// Logit bias and penalties (the other logit transforms): no offer.
    func testLogitTransformsAreNeverOffered() async throws {
        for (name, params) in [
            ("bias", CBv2SamplingParams(temperature: 0, logitBias: [3: 0])),
            ("repetition", CBv2SamplingParams(temperature: 0, repetitionPenalty: 1.2)),
            ("presence", CBv2SamplingParams(temperature: 0, presencePenalty: 0.4)),
        ] {
            let result = try await compare(
                "\(name) + greedy", requests([params, CBv2SamplingParams(temperature: 0)]))
            XCTAssertEqual(result.model.offers, 0, name)
        }
    }

    /// DIAGNOSTICS: with the engine's logit diagnostic configured,
    /// `certifiedTokenRequest` makes no offer (`logitDiagnostic == nil` guard).
    func testLogitDiagnosticsBlockEveryOffer() async throws {
        let diagnostic = try CBv2LogitDiagnosticConfig(
            requestID: 1, outputIndex: 3, candidateIDs: [5, 9])
        let result = try await compare(
            "diagnostic", requests([CBv2SamplingParams(temperature: 0)]), diagnostic: diagnostic)
        XCTAssertEqual(result.model.offers, 0)
        XCTAssertEqual(result.model.fulfilled, 0)
    }
}
