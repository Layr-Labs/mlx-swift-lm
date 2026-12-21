import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

extension KernelTests {
    @Suite(.serialized)
    struct DeepseekV4SinkCacheTests {
        private final class Fixture: DeepseekV4AttentionSinkFlagCaching {
            var attn_sink: MLXArray
            var attnSinkNonZeroCache: Bool?
            let attnSinkCacheLock = NSLock()

            init(_ values: [Float]) {
                attn_sink = MLXArray(values, [values.count])
            }
        }

        @Test func disabledPathReadsEveryArrayAndEnabledPathCachesUntilInvalidated() {
            let fixture = Fixture([0, 0])
            #expect(fixture.attnSinkNonZero(cacheEnabled: false) == false)
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == false)

            fixture.attn_sink = MLXArray([Float(1), Float(0)], [2])
            // The cache keeps the old answer until a parameter update names attn_sink.
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == false)
            #expect(fixture.attnSinkNonZero(cacheEnabled: false) == true)

            fixture.invalidateAttnSinkNonZeroCache(keys: ["wq_a.weight"], cacheEnabled: true)
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == false)

            fixture.invalidateAttnSinkNonZeroCache(keys: ["attn_sink"], cacheEnabled: true)
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == true)
        }

        @Test func zeroSinkKeepsTheNilSinkBranchAfterCaching() {
            let fixture = Fixture([0, 0, 0, 0])
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == false)
            fixture.attn_sink = MLXArray([Float(-2), Float(3), Float(0), Float(0)], [4])
            fixture.invalidateAttnSinkNonZeroCache(keys: ["attn_sink"], cacheEnabled: true)
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == true)
            fixture.attn_sink = MLXArray([Float(0), Float(0), Float(0), Float(0)], [4])
            fixture.invalidateAttnSinkNonZeroCache(keys: ["attn_sink"], cacheEnabled: true)
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == false)
        }

        @Test func modelUpdateInvalidatesObservedAttentionSinkCaches() throws {
            let previous = DeepseekV4Tuning.overrideForTesting
            defer { DeepseekV4Tuning.overrideForTesting = previous }
            DeepseekV4Tuning.overrideForTesting = true

            let model = try DeepseekV4TinyModel.make()
            let row = DeepseekV4TinyModel.row(1, count: 4)
            _ = DeepseekV4TinyModel.logits(model, [row])

            let layers = model.model.layers
            let caches = layers.compactMap { $0.attn as? any DeepseekV4AttentionSinkFlagCaching }
            try #require(caches.count == 3)
            try #require(caches.allSatisfy { $0.attnSinkNonZeroCache != nil })

            model.update(
                parameters: ModuleParameters.unflattened([
                    "model.layers.0.attn.attn_sink": MLXArray([Float(1), Float(0)], [2])
                ]))
            #expect(caches[0].attnSinkNonZeroCache == nil)
            #expect(caches[1].attnSinkNonZeroCache != nil)
            #expect(caches[2].attnSinkNonZeroCache != nil)

            layers[1].update(
                parameters: ModuleParameters.unflattened([
                    "attn.attn_sink": MLXArray([Float(0), Float(1)], [2])
                ]))
            #expect(caches[1].attnSinkNonZeroCache == nil)

            let cached = DeepseekV4TinyModel.logits(model, [row])
            DeepseekV4Tuning.overrideForTesting = false
            let direct = DeepseekV4TinyModel.logits(model, [row])
            #expect(DeepseekV4TinyModel.maxAbsDifference(cached, direct) <= 1e-6)
        }
    }
}
