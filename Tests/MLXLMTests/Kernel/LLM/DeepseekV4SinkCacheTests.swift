import MLX
import Testing

@testable import MLXLLM

extension KernelTests {
    @Suite
    struct DeepseekV4SinkCacheTests {
        private final class Fixture: DeepseekV4AttentionSinkFlagCaching {
            var attn_sink: MLXArray
            var attnSinkNonZeroCache: Bool?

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
            fixture.attn_sink = MLXArray([Float(-2), Float(2), Float(0), Float(0)], [4])
            fixture.invalidateAttnSinkNonZeroCache(keys: ["attn_sink"], cacheEnabled: true)
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == true)
            fixture.attn_sink = MLXArray([Float(0), Float(0), Float(0), Float(0)], [4])
            fixture.invalidateAttnSinkNonZeroCache(keys: ["attn_sink"], cacheEnabled: true)
            #expect(fixture.attnSinkNonZero(cacheEnabled: true) == false)
        }
    }
}
