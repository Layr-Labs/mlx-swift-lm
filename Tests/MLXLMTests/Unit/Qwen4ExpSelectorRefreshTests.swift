import MLXLMCommon
import Testing

@testable import MLXLLM

extension UnitTests {
    /// W17-14 / W16-05 `refresh2` (`DARKBLOOM_QWEN4_QSA_SELECT_REFRESH`):
    /// default off, only the exact integer 2 enables it, and the opt-in is
    /// scoped to exact `qwen4_moe` / `qwen4_moe_text` on the Apple M5 family
    /// with the decode selector and a compact window width 1...6.
    @Suite("Qwen4 QSA selector refresh")
    struct Qwen4ExpSelectorRefreshTests {
        static let key = Qwen4ExpSelectorRefresh.environmentKey
        static let m5 = ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"]
        static let otherGPUs = ["Apple M4", "Apple M4 Pro", "Apple M3 Max", "Apple M5 Maxx", ""]

        @Test func environmentKeyAndStrides() {
            #expect(Self.key == "DARKBLOOM_QWEN4_QSA_SELECT_REFRESH")
            #expect(Qwen4ExpSelectorRefresh.parentStride == 1)
            #expect(Qwen4ExpSelectorRefresh.reuseStride == 2)
        }

        @Test func defaultOffAndOnlyTwoEnables() {
            #expect(Qwen4ExpSelectorRefresh.parsedStride(environment: [:]) == 1)
            #expect(!Qwen4ExpSelectorRefresh.enabled(environment: [:]))
            for off in [
                "", " ", "0", "1", "3", "-2", "02", "+2", " 02 ", "  +2  ",
                "02x", "2x", "bogus", "true", "on", "2.0",
            ] {
                let env = [Self.key: off]
                #expect(!Qwen4ExpSelectorRefresh.enabled(environment: env), "\(off)")
                #expect(Qwen4ExpSelectorRefresh.parsedStride(environment: env) == 1, "\(off)")
            }
            for on in ["2", " 2 ", "\t2\n"] {
                let env = [Self.key: on]
                #expect(Qwen4ExpSelectorRefresh.enabled(environment: env), "\(on)")
                #expect(Qwen4ExpSelectorRefresh.parsedStride(environment: env) == 2, "\(on)")
            }
        }

        @Test func appliesOnlyToExactQwen4MoETextTargetsOnM5WithTwo() {
            for model in ["qwen4_moe", "qwen4_moe_text"] {
                for gpu in Self.m5 {
                    #expect(
                        Qwen4ExpSelectorRefresh.applies(
                            modelType: model, gpu: gpu, environment: [Self.key: "2"]),
                        "\(model) \(gpu)")
                }
                for gpu in Self.otherGPUs {
                    #expect(
                        !Qwen4ExpSelectorRefresh.applies(
                            modelType: model, gpu: gpu, environment: [Self.key: "2"]),
                        "\(model) \(gpu)")
                }
                for env in [
                    [String: String](), [Self.key: "1"], [Self.key: "2x"], [Self.key: ""],
                ] {
                    #expect(
                        !Qwen4ExpSelectorRefresh.applies(
                            modelType: model, gpu: "Apple M5 Max", environment: env),
                        "\(env)")
                }
            }
            for model in ["qwen4_moe_draft", "qwen4_moe_extra", "qwen4_vl", "qwen3_moe", ""] {
                #expect(
                    !Qwen4ExpSelectorRefresh.applies(
                        modelType: model, gpu: "Apple M5 Max", environment: [Self.key: "2"]),
                    "\(model)")
            }
        }

        @Test func qualifiesOnlyWithDecodeSelectorAndCompactWidth() {
            func qualifies(
                modelType: String = "qwen4_moe", decodeSelector: Bool = true, width: Int = 1,
                gpu: String = "Apple M5 Max", environment: [String: String]? = nil
            ) -> Bool {
                Qwen4ExpSelectorRefresh.qualifies(
                    modelType: modelType, decodeSelector: decodeSelector, width: width, gpu: gpu,
                    environment: environment ?? [Self.key: "2"])
            }
            let maxWidth = Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens
            #expect(maxWidth == 6)
            for width in 1 ... maxWidth {
                #expect(qualifies(width: width), "width=\(width)")
            }
            for width in [-1, 0, maxWidth + 1, 64] {
                #expect(!qualifies(width: width), "width=\(width)")
            }
            #expect(!qualifies(decodeSelector: false))
            #expect(!qualifies(decodeSelector: false, width: 3))
            #expect(!qualifies(environment: [:]))
            #expect(!qualifies(environment: [Self.key: "1"]))
            #expect(!qualifies(gpu: "Apple M4 Max"))
            #expect(!qualifies(modelType: "qwen4_moe_draft"))
        }

        @Test func inProcessFlagMatchesProcessEnvironment() {
            let expected = Qwen4ExpSelectorRefresh.enabled(
                environment: Qwen4ExpEnvironment.snapshot)
            #expect(Qwen4ExpSelectorRefresh.enabledInProcess == expected)
        }
    }
}
