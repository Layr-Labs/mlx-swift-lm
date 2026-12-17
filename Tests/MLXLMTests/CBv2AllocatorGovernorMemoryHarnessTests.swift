import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// Scripted no-weight model whose forward allocates and materializes a large
/// throwaway buffer that enters MLX's freed-buffer cache after each step. The
/// logits are the same `(input + 1) % vocab` one-hot as `CBv2SchedScriptedModel`.
private final class CBv2AllocatorChurnModel: CBv2SteppableModel, @unchecked Sendable {
    let vocab: Int
    let churnElements: Int

    init(vocab: Int = 128, churnElements: Int = 1 << 20) {
        self.vocab = vocab
        self.churnElements = churnElements
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        let identity = eye(vocab)
        let next = (tokens + 1) % vocab
        let logits = take(identity, next, axis: 0)  // [B, L, vocab]
        guard churnElements > 0 else { return logits }
        let scratch = MLXArray.zeros([churnElements], dtype: .float32)
        let zero = scratch[0] * 0
        return logits + zero
    }
}

@Suite("CBv2 allocator governor memory harness", .serialized)
struct CBv2AllocatorGovernorMemoryHarnessTests {
    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_ALLOCATOR_HARNESS"] == "1"
                && ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"]
                    == "1",
            "Set DARKBLOOM_CBV2_ALLOCATOR_HARNESS=1 and DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 on an assigned GPU lane"
        ))
    func churnArmWritesReceipt() async throws {
        let environment = ProcessInfo.processInfo.environment
        let arm = environment["DARKBLOOM_CBV2_ALLOCATOR_HARNESS_ARM"] ?? "off"
        let outputPath = try #require(
            environment["DARKBLOOM_CBV2_ALLOCATOR_HARNESS_OUT"],
            "Set DARKBLOOM_CBV2_ALLOCATOR_HARNESS_OUT to the receipt path")

        Memory.clearCache()
        Memory.peakMemory = 0
        let start = Memory.snapshot()

        let layerKinds = CBv2SchedFixtures.tinyLayerKinds()
        let model = CBv2AllocatorChurnModel()
        let backend = CBv2SchedMockBackend(capacity: 1 << 30)
        let provider = CBv2SchedMockCacheProvider(layerKinds: layerKinds)
        let engine = EngineV2(
            model: model, layerKinds: layerKinds, backend: backend, cacheProvider: provider,
            sampler: CBv2GreedySampler(),
            detokenizerFactory: CBv2SchedScriptedDetokFactory(),
            admissionConfig: .init(watermarkFraction: 0))

        var allTokens: [Int] = []
        var samples: [[String: Any]] = []
        let requestCount = 8
        for index in 0 ..< requestCount {
            let prompt = Array(1 ... (4 + index % 4)).map { ($0 + index * 3) % 120 }
            let request = CBv2Request(
                id: CBv2RequestID(77000 + UInt64(index)),
                promptTokens: prompt,
                sampling: CBv2SamplingParams(temperature: 0),
                maxTokens: 8,
                prefixCacheEnabled: false)
            let collected = await cbv2SchedCollect(try engine.submit(request), timeoutSeconds: 30)
            #expect(collected.finishReason == .length, "request \(index) finished")
            #expect(collected.tokens.count == 8, "request \(index) produced 8 tokens")
            allTokens.append(contentsOf: collected.tokens)
            let snapshot = Memory.snapshot()
            samples.append([
                "index": index,
                "activeBytes": snapshot.activeMemory,
                "cacheBytes": snapshot.cacheMemory,
                "peakBytes": snapshot.peakMemory,
                "numResources": Memory.numResources,
                "resourceLimit": Memory.resourceLimit,
            ])
        }
        await engine.shutdown()
        let final = Memory.snapshot()
        let governor = CBv2AllocatorGovernor.shared
        let stats = governor?.stats()

        var governorJSON: Any = NSNull()
        if let stats {
            governorJSON =
                [
                    "reclaimCount": stats.reclaimCount,
                    "cacheReclaimCount": stats.cacheReclaimCount,
                    "resourceReclaimCount": stats.resourceReclaimCount,
                    "retainedSweepCount": stats.retainedSweepCount,
                    "releaseRetainedRequestCount": stats.releaseRetainedRequestCount,
                    "cooldownSuppressedCount": stats.cooldownSuppressedCount,
                    "pendingRetainedSweep": stats.pendingRetainedSweep,
                    "lastReclaimNanos": stats.lastReclaimNanos.map { NSNumber(value: $0) }
                        ?? NSNull(),
                ] as [String: Any]
        }
        let receipt: [String: Any] = [
            "arm": arm,
            "requestCount": requestCount,
            "tokens": allTokens,
            "start": [
                "activeBytes": start.activeMemory,
                "cacheBytes": start.cacheMemory,
                "numResources": Memory.numResources,
                "resourceLimit": Memory.resourceLimit,
            ],
            "samples": samples,
            "final": [
                "activeBytes": final.activeMemory,
                "cacheBytes": final.cacheMemory,
                "peakBytes": max(final.peakMemory, Memory.peakMemory),
                "numResources": Memory.numResources,
                "resourceLimit": Memory.resourceLimit,
            ],
            "governor": governorJSON,
            "environment": [
                "switch": environment[CBv2AllocatorGovernorConfig.environmentKey] ?? "",
                "cacheHighWaterMB":
                    environment[CBv2AllocatorGovernorConfig.cacheHighWaterEnvironmentKey] ?? "",
                "resourceHighWaterPercent":
                    environment[
                        CBv2AllocatorGovernorConfig.resourceHighWaterEnvironmentKey
                    ] ?? "",
                "cooldownMs": environment[CBv2AllocatorGovernorConfig.cooldownEnvironmentKey] ?? "",
            ],
        ]
        let data = try JSONSerialization.data(
            withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: URL(fileURLWithPath: outputPath), options: .atomic)

        if arm == "on" {
            #expect(governor != nil, "on arm requires DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR=1")
            #expect((stats?.reclaimCount ?? 0) > 0, "governor must reclaim under churn")
        } else {
            #expect(governor == nil, "off arm must leave the governor disabled")
            #expect(CBv2AllocatorGovernorConfig.processConfiguration == nil)
        }
    }
}
