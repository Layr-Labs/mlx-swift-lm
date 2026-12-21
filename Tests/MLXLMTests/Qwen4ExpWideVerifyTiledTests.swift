import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// W7M default-OFF opt-ins for D7/width-8 verify:
/// - `DARKBLOOM_QWEN4_QSA_COMPACT_VERIFY_TILE78` routes width 7/8 past-budget
///   windows through the existing <=6-row compact selected-KV tiled path.
/// - `DARKBLOOM_QWEN4_MTP_ALLOW_DEPTH7` lifts the g9h depth<=6 cap to 7.
/// Both keys must leave the frozen behavior untouched when unset.
@Suite
struct Qwen4ExpWideVerifyTiledTests {
    private let tileKey = "DARKBLOOM_QWEN4_QSA_COMPACT_VERIFY_TILE78"
    private let allowKey = "DARKBLOOM_QWEN4_MTP_ALLOW_DEPTH7"
    private let maxDraftKey = "DARKBLOOM_QWEN_MTP_MAX_DRAFT"
    private let fixedDepthKey = "DARKBLOOM_QWEN4_MTP_FIXED_DEPTH"

    @Test func longSuffixRequiresExplicitUltraAndSparseWindow() {
        func allowed(_ width: Int, _ offset: Int = 200_000, value: String? = "1",
                     gpu: String = "Apple M5 Ultra", arch: String = "applegpu_g17d",
                     model: String = "qwen4_moe", tile: String? = nil) -> Bool {
            var env = [String: String]()
            env[Qwen4ExpCompactQSA.longSuffixKey] = value
            env[tileKey] = tile
            return Qwen4ExpCompactQSA.longSuffixRequested(
                offset: offset, width: width, modelType: model, gpu: gpu,
                architecture: arch, environment: env)
        }
        #expect(allowed(7, 16_384))
        #expect(!allowed(8, 16_384))
        #expect(allowed(9))
        #expect(allowed(64))
        #expect(!allowed(6))
        #expect(!allowed(65))
        #expect(!allowed(9, .max))
        #expect(!allowed(9, value: nil))
        #expect(!allowed(9, value: "0"))
        #expect(!allowed(9, value: "01"))
        #expect(!allowed(9, tile: "0"))
        #expect(!allowed(9, tile: "1"))
        #expect(!allowed(9, gpu: "Apple M5 Max", arch: "applegpu_g17s"))
        #expect(!allowed(9, arch: "unknown"))
        #expect(!allowed(9, model: "qwen4_exp"))
    }

    @Test func tileFlagParsingAndFrozenEligibility() {
        #expect(!Qwen4ExpCompactQSA.wideVerifyTiledEnabled(environment: [:]))
        #expect(!Qwen4ExpCompactQSA.wideVerifyTiledEnabled(environment: [tileKey: "0"]))
        #expect(!Qwen4ExpCompactQSA.wideVerifyTiledEnabled(environment: [tileKey: "off"]))
        #expect(Qwen4ExpCompactQSA.wideVerifyTiledEnabled(environment: [tileKey: "1"]))
        #expect(Qwen4ExpCompactQSA.wideVerifyTiledEnabled(environment: [tileKey: " TRUE "]))

        let off: [String: String] = [tileKey: "0"]
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 16_383, width: 7, environment: off))
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 16_384, width: 6, environment: off))
        #expect(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 16_384, width: 7, environment: off))
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 16_384, width: 8, environment: off))
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 4_096, width: 7, environment: off))
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 4_096, width: 8, environment: off))
        #expect(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 200_000, width: 64, environment: off))
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 200_000, width: 65, environment: off))
    }

    @Test func tileFlagAdmitsWidth7And8PastBudgetOnly() {
        let on: [String: String] = [tileKey: "1"]
        #expect(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 4_096, width: 7, environment: on))
        #expect(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 4_096, width: 8, environment: on))
        #expect(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 32_768, width: 7, environment: on))
        #expect(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 32_768, width: 8, environment: on))
        // decodeCrossesBudget(ratio 4, budget 2048) flips at offset 2051.
        #expect(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 2_051, width: 8, environment: on))
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 2_050, width: 8, environment: on))
        // Only the 7/8 opt-in: the 1...6 and >=9 windows keep their frozen rules.
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 4_096, width: 6, environment: on))
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 4_096, width: 9, environment: on))
        #expect(!Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 65_536, width: 32, environment: on))
    }

    @Test func depth7FlagLiftsCapOnlyWhenEnabled() {
        typealias A = Qwen4ExpInlineMTPAssistant
        #expect(!A.allowWidth8OptIn(environment: [:]))
        #expect(!A.allowWidth8OptIn(environment: [allowKey: "0"]))
        #expect(A.allowWidth8OptIn(environment: [allowKey: "1"]))
        #expect(A.allowWidth8OptIn(environment: [allowKey: " On "]))
        #expect(A.parityDraftCap(environment: [:]) == A.parityMaximumDraftTokens)
        #expect(A.parityDraftCap(environment: [allowKey: "0"]) == A.parityMaximumDraftTokens)
        #expect(A.parityDraftCap(environment: [allowKey: "1"]) == A.maximumChainedDraftTokens)
        #expect(A.maximumChainedDraftTokens == 7)
        #expect(A.parityMaximumDraftTokens == 6)

        #expect(A.validatedMaxDraftOverride(environment: [maxDraftKey: "7"]) == nil)
        #expect(
            A.validatedMaxDraftOverride(environment: [maxDraftKey: "7", allowKey: "1"]) == 7)
        #expect(
            A.validatedMaxDraftOverride(environment: [maxDraftKey: "8", allowKey: "1"]) == nil)
        #expect(A.resolvedFixedDraftDepth(modelType: "qwen4_moe", environment: [fixedDepthKey: "7"]) == nil)
        #expect(
            A.resolvedFixedDraftDepth(
                modelType: "qwen4_moe", environment: [fixedDepthKey: "7", allowKey: "1"]) == 7)
        #expect(
            A.resolvedFixedDraftDepth(
                modelType: "qwen4_moe_text", environment: [fixedDepthKey: "7", allowKey: "1"]) == 7)
        #expect(
            A.resolvedFixedDraftDepth(
                modelType: "qwen4_moe", environment: [fixedDepthKey: "8", allowKey: "1"]) == nil)
        #expect(
            A.resolvedFixedDraftDepth(
                modelType: "qwen4_exp", environment: [fixedDepthKey: "7", allowKey: "1"]) == nil)
        #expect(
            A.resolvedMaximumDraftTokens(
                forceDoubleForward: false, maxDraftOverride: 7, modelType: "qwen4_moe",
                environment: [allowKey: "0"]) == 6)
        #expect(
            A.resolvedMaximumDraftTokens(
                forceDoubleForward: false, maxDraftOverride: 7, modelType: "qwen4_moe",
                environment: [allowKey: "1"]) == 7)
        #expect(
            A.resolvedMaximumDraftTokens(
                forceDoubleForward: false, maxDraftOverride: nil, modelType: "qwen4_moe",
                environment: [allowKey: "1"]) == 3)
    }
}
