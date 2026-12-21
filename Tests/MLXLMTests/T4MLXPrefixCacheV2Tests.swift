import MLX
import Testing

@testable import MLXLMCommon

@Suite("T4MLX prefix cache v2", .serialized)
struct T4MLXPrefixCacheV2Tests {
    var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

    init() {
        CBv2PrefixFeatureFlags.resetTestingOverrides()
    }
}
