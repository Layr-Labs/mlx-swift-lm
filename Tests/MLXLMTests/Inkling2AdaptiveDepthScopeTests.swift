import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `DARKBLOOM_INKLING2_ADAPTIVE_DEPTH` is read once for the whole process, and
/// a process may serve Qwen4 beside Inkling 2. Both drafters hold state per
/// request and may run at a fixed depth, so the switch has to ask whose it is.
@Suite(.serialized)
struct Inkling2AdaptiveDepthScopeTests {
    private func adapts(
        _ drafter: any CBv2MTPDrafter, maxDraftTokens: Int = 7, enabled: Bool = true
    ) -> Bool {
        CBv2MTPFastAdaptiveConfig.effectiveEnabled(
            maxDraftTokens: maxDraftTokens, drafter: drafter, enabled: enabled)
    }

    @Test func theSwitchPicksInklingsDepth() throws {
        let target = try Inkling2DSparkTargetEngineTests.target(dtype: .bfloat16)
        let drafter = try Inkling2DSparkTargetEngineTests.drafter(target: target, dtype: .bfloat16)
        #expect(adapts(drafter))
        #expect(!adapts(drafter, enabled: false))
        #expect(!adapts(drafter, maxDraftTokens: 1))
    }

    @Test func theSwitchLeavesQwen4sFixedDepthAlone() throws {
        let drafter = try Qwen4ExpMTPPrefoldTests().assistant()
        #expect(drafter is any CBv2MTPRequestStatefulDrafter)
        #expect(!adapts(drafter))
        #expect(!adapts(drafter, enabled: false))
    }

    @Test func itIsOffUnlessAsked() throws {
        #expect(!CBv2MTPFastAdaptiveConfig.defaultAdaptiveDepth)
    }
}
