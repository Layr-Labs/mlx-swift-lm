import MLX
import XCTest

@testable import MLXLMCommon

/// Sampling values OpenRouter forwards and the provider does not range-check
/// (only `temperature` is refused outside [0, 2]) reach the CBv2 sampler as
/// given. Each must finish its request with token ids in the vocabulary,
/// never crash or hang. Greedy rows must not see the filtering knobs (top-p,
/// top-k and min-p do not change an argmax), and a huge logit bias must force
/// its token. TESTAUDIT parameter matrix (item 2).
final class CBv2ExtremeSamplingTests: XCTestCase {
    private func engine(_ model: TinyTestModel) -> EngineV2 {
        EngineV2(
            model: model, layerKinds: model.layerKinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 28)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: model.layerKinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 11),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256, prefillChunkSize: 16,
                maxWaiting: 16, enablePrefixCache: false))
    }

    /// One request per entry, served together.
    private func run(_ params: [CBv2SamplingParams], maxTokens: Int = 12) async throws
        -> (outputs: [CBv2SchedCollected], vocabulary: Int)
    {
        let model = TinyTestModel.make()
        let engine = engine(model)
        var streams: [AsyncStream<CBv2Event>] = []
        for (index, sampling) in params.enumerated() {
            streams.append(
                try engine.submit(
                    CBv2Request(
                        id: CBv2RequestID(UInt64(index + 1)),
                        promptTokens: makePromptTokens(length: 6 + index, seed: UInt64(7 + index)),
                        sampling: sampling, maxTokens: maxTokens)))
        }
        var outputs: [CBv2SchedCollected] = []
        for stream in streams { outputs.append(await cbv2SchedCollect(stream)) }
        await engine.shutdown()
        return (outputs, model.vocabularySize)
    }

    static let extremes: [(String, CBv2SamplingParams)] = [
        ("top_p -1", .init(temperature: 0.8, topP: -1, seed: 1)),
        ("top_p 5", .init(temperature: 0.8, topP: 5, seed: 1)),
        ("top_k -5", .init(temperature: 0.8, topK: -5, seed: 1)),
        ("min_p 5", .init(temperature: 0.8, minP: 5, seed: 1)),
        ("repetition_penalty 0", .init(temperature: 0.8, repetitionPenalty: 0, seed: 1)),
        ("repetition_penalty -1", .init(temperature: 0.8, repetitionPenalty: -1, seed: 1)),
        ("presence_penalty 100", .init(temperature: 0.8, presencePenalty: 100, seed: 1)),
        ("frequency_penalty -100", .init(temperature: 0.8, frequencyPenalty: -100, seed: 1)),
        ("temperature 2", .init(temperature: 2, seed: 1)),
        ("greedy repetition_penalty 0", .init(temperature: 0, repetitionPenalty: 0)),
    ]

    func testExtremeValuesFinishWithTokensInTheVocabulary() async throws {
        let (outputs, vocabulary) = try await run(Self.extremes.map(\.1))
        for ((name, _), output) in zip(Self.extremes, outputs) {
            XCTAssertNotNil(output.finishReason, name)
            XCTAssertEqual(output.tokens.count, 12, "\(name): the request ran its budget")
            XCTAssertTrue(
                output.tokens.allSatisfy { (0 ..< vocabulary).contains($0) },
                "\(name): \(output.tokens)")
        }
    }

    func testGreedyRowsIgnoreTheFilteringKnobs() async throws {
        let knobs: [CBv2SamplingParams] = [
            .init(temperature: 0), .init(temperature: 0, topP: -1), .init(temperature: 0, topP: 5),
            .init(temperature: 0, topK: -5), .init(temperature: 0, topK: 1),
            .init(temperature: 0, minP: 5),
        ]
        // The same prompt for every row: run them one at a time so each row's prompt is the first's.
        var plain: [Int]?
        for (index, sampling) in knobs.enumerated() {
            let tokens = try await run([sampling]).outputs[0].tokens
            if let plain {
                XCTAssertEqual(tokens, plain, "knob set \(index)")
            } else {
                plain = tokens
            }
        }
    }

    func testAHugeBiasForcesItsToken() async throws {
        let (outputs, _) = try await run([.init(temperature: 0.8, seed: 3, logitBias: [5: 1e9])])
        XCTAssertEqual(outputs[0].tokens, Array(repeating: 5, count: 12))
    }
}
