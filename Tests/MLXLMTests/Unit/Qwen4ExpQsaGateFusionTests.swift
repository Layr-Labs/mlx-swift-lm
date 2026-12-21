import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {
    /// `DARKBLOOM_QWEN4_QSA_GATE_FUSED`: default OFF, exact-off parser, ON
    /// activation requires the load-time bit-exact self-check (`verified`), GQA 8
    /// and bf16; the stock values-kernel source stays unchanged when OFF and the
    /// gated source carries the fused store epilogue when ON.
    @Suite("Qwen4 QSA gate fusion")
    struct Qwen4ExpQsaGateFusionTests {
        static let key = Qwen4ExpDecodePV.gateEnvKey

        @Test func switchDefaultsOffAndParsesOnlyOnWords() {
            #expect(Self.key == "DARKBLOOM_QWEN4_QSA_GATE_FUSED")
            #expect(!Qwen4ExpDecodePV.gateFusionEnabled(environment: [:]))
            for off in ["", "0", "false", "no", "off", " OFF ", "2", "bogus", "force!" ] {
                #expect(
                    !Qwen4ExpDecodePV.gateFusionEnabled(environment: [Self.key: off]),
                    "off=\(off)")
            }
            for on in ["1", "true", "yes", "on", "force", " TRUE ", " On "] {
                #expect(
                    Qwen4ExpDecodePV.gateFusionEnabled(environment: [Self.key: on]),
                    "on=\(on)")
            }
            #expect(
                Qwen4ExpDecodePV.gateFusionEnabledInProcess
                    == Qwen4ExpDecodePV.gateFusionEnabled(
                        environment: Qwen4ExpEnvironment.snapshot))
        }

        @Test func activationRequiresEnabledVerifiedGqaEightAndBfloat16() {
            #expect(
                Qwen4ExpDecodePV.gateFusionReady(
                    gqa: 8, dtype: .bfloat16, enabled: true, verified: true))
            #expect(
                !Qwen4ExpDecodePV.gateFusionReady(
                    gqa: 8, dtype: .bfloat16, enabled: false, verified: true))
            #expect(
                !Qwen4ExpDecodePV.gateFusionReady(
                    gqa: 8, dtype: .bfloat16, enabled: true, verified: false))
            #expect(
                !Qwen4ExpDecodePV.gateFusionReady(
                    gqa: 12, dtype: .bfloat16, enabled: true, verified: true))
            #expect(
                !Qwen4ExpDecodePV.gateFusionReady(
                    gqa: 8, dtype: .float16, enabled: true, verified: true))
            #expect(
                !Qwen4ExpDecodePV.gateFusionReady(
                    gqa: 8, dtype: .float32, enabled: true, verified: true))
        }

        @Test func stockValuesSourceIsUnchangedAndGatedSourceCarriesTheEpilogue() {
            let stock = Qwen4ExpDecodePV.valuesSource(gqa: 8)
            let gated = Qwen4ExpDecodePV.valuesSource(gqa: 8, gated: true)
            #expect(!stock.contains("qwen4QsaGateSigmoid"))
            #expect(!stock.contains("gate_strides"))
            #expect(!stock.contains("gate_base"))
            #expect(gated.contains("qwen4QsaGateSigmoid"))
            #expect(gated.contains("gate_strides"))
            #expect(gated.contains("gate_base"))
            #expect(stock != gated)
            #expect(Qwen4ExpDecodePV.covers(valueTile: 8, partitions: 32, compactKV: true))
            #expect(!Qwen4ExpDecodePV.covers(valueTile: 64, partitions: 1, compactKV: true))
        }

        @Test func loadCheckRefusesOffSwitchAndKeepsFusionInactive() {
            guard !Qwen4ExpDecodePV.gateFusionEnabledInProcess else { return }
            #expect(!Qwen4ExpDecodePV.preCheckGate(gqa: 8, dtype: .bfloat16))
            #expect(!Qwen4ExpDecodePV.gateFusionReady(gqa: 8, dtype: .bfloat16))
            #expect(!Qwen4ExpDecodePV.gateFusionReady(gqa: 12, dtype: .bfloat16))
            #expect(!Qwen4ExpDecodePV.gateFusionReady(gqa: 8, dtype: .float16))
        }
    }
}
