import Foundation
import MLX
import MLXLLM
import XCTest

@testable import MLXLMCommon
@testable import MLXVLM

/// DiffusionGemma's native resident/persistent prefix path must honor the
/// explicit `memoryOnly` ZDR marker as well as `prefixCacheEnabled == false`.
final class T4MLXDiffusionGemmaZDRTests: XCTestCase {
    private func context() throws -> DiffusionGemmaContext {
        let config = try DiffusionGemmaPagedStateTests().configuration()
        let root: [String: Any] = [
            "model_type": "diffusion_gemma",
            "text_config": try JSONSerialization.jsonObject(with: JSONEncoder().encode(config)),
            "canvas_length": 4, "tie_word_embeddings": true, "eos_token_id": [1],
        ]
        let model = try DiffusionGemma(
            JSONDecoder().decode(
                DiffusionGemmaConfiguration.self, from: JSONSerialization.data(withJSONObject: root)
            ))
        eval(model)
        return .init(
            configuration: .init(directory: Bundle.module.bundleURL), model: model,
            generationConfiguration: try .init(maxNewTokens: 12, eosTokenIds: [1]),
            tokenizer: TestTokenizer(vocabularySize: 128), chatTemplate: "fixture", processor: nil)
    }

    private func run(_ engine: CBv2NativeBlockEngine, _ request: CBv2Request) async throws -> (
        [Int], CBv2Usage
    ) {
        var tokens: [Int] = []
        var usage: CBv2Usage?
        for await event in try engine.submit(request) {
            switch event {
            case .delta(_, let ids, _): tokens += ids
            case .finished(let reason, let counts):
                XCTAssertTrue(reason == .stop || reason == .length)
                usage = counts
            }
        }
        return (tokens, try XCTUnwrap(usage))
    }

    private func request(
        _ id: UInt64, prompt: [Int], salt: String = "tenant", enabled: Bool = true,
        memoryOnly: Bool = false
    ) -> CBv2Request {
        CBv2Request(
            id: .init(id), promptTokens: prompt, sampling: .init(seed: 341), maxTokens: 12,
            cacheSalt: salt, prefixCacheEnabled: enabled, memoryOnly: memoryOnly)
    }

    func testMemoryOnlyDiffusionGemmaRequestSkipsResidentCacheAndPreservesTokens() async throws {
        let context = try context()
        let cacheConfig = try DiffusionGemmaResidentPrefixConfiguration(
            maximumBytes: 8 << 20, artifactIdentity: "generated", templateIdentity: "fixture",
            numericalProfile: "native-sdpa")
        let engine = try context.makeNativeEngine(
            kvBytesCapacity: 128 << 20, prefillChunkSize: 32, prefixCache: cacheConfig)
        let cold = try context.makeNativeEngine(kvBytesCapacity: 128 << 20, prefillChunkSize: 32)
        let prompt = (0 ..< 67).map { $0 % 100 + 2 }
        let reference = try await run(cold, request(1, prompt: prompt))
        let warm = try await run(engine, request(2, prompt: prompt))
        XCTAssertEqual(warm.0, reference.0)
        XCTAssertEqual(warm.1.prefixCachePrefillTokensSaved, 0)

        let hit = try await run(engine, request(3, prompt: prompt))
        XCTAssertGreaterThan(hit.1.prefixCachePrefillTokensSaved, 0)
        XCTAssertEqual(hit.0, reference.0)

        let memoryOnly = try await run(
            engine, request(4, prompt: prompt, enabled: true, memoryOnly: true))
        XCTAssertEqual(memoryOnly.0, reference.0)
        XCTAssertEqual(memoryOnly.1.prefixCacheOutcome, .skippedPolicy)
        XCTAssertEqual(memoryOnly.1.prefixCachePrefillTokensSaved, 0)
        XCTAssertEqual(memoryOnly.1.prefixCacheTier, nil)

        let after = try await run(engine, request(5, prompt: prompt))
        XCTAssertGreaterThan(after.1.prefixCachePrefillTokensSaved, 0)
        XCTAssertEqual(after.0, reference.0)
        await engine.shutdown()
        await cold.shutdown()
    }

    func testDiffusionGemmaIdentityAndRestoreBudgetRejectMemoryOnly() throws {
        let cache = DiffusionGemmaResidentPrefixCache(
            configuration: try DiffusionGemmaResidentPrefixConfiguration(
                maximumBytes: 1 << 20, artifactIdentity: "generated",
                templateIdentity: "fixture", numericalProfile: "native-sdpa"),
            chunkSize: 32)
        let memoryOnly = request(1, prompt: [2, 3], enabled: true, memoryOnly: true)
        let normal = request(2, prompt: [2, 3], enabled: true)
        XCTAssertNil(try cache.identity(for: memoryOnly))
        XCTAssertNotNil(try cache.identity(for: normal))

        let textConfig = try DiffusionGemmaPagedStateTests().configuration()
        let policy = DiffusionGemmaEnginePolicy(
            configuration: textConfig,
            generation: try .init(maxNewTokens: 4, eosTokenIds: []), eos: [], itemBytes: 4,
            canvasLength: 4, prefillChunkSize: 32, supportsMedia: false,
            prefixRestoreBudget: 1 << 20, pagedMemory: nil)
        let disabled = request(3, prompt: [2, 3], enabled: false)
        XCTAssertEqual(
            try policy.reservation(memoryOnly), try policy.reservation(disabled),
            "memoryOnly must not admit the deferred prefix-restore budget")
        XCTAssertGreaterThan(
            try policy.reservation(normal), try policy.reservation(disabled),
            "an ordinary text request still admits the restore budget")
    }
}
