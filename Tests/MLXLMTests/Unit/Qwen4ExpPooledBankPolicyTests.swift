import Testing

@testable import MLXLLM

extension UnitTests {
    /// W8E pooled-bank policy switches are opt-in on words only; unset and
    /// any other value keep the original pooled append/rollback paths.
    @Suite("Qwen4 pooled bank policy")
    struct Qwen4ExpPooledBankPolicyTests {
        static let flags = [
            Qwen4ExpPooledBankPolicy.keepFlag,
            Qwen4ExpPooledBankPolicy.tightFlag,
            Qwen4ExpPooledBankPolicy.appendEvalFlag,
        ]

        @Test func flagsUseTheW8ECleanNames() {
            #expect(Self.flags == [
                "DARKBLOOM_QWEN4_QSA_POOLED_BANK_KEEP",
                "DARKBLOOM_QWEN4_QSA_POOLED_BANK_TIGHT",
                "DARKBLOOM_QWEN4_QSA_POOLED_APPEND_EVAL",
            ])
        }

        @Test func defaultOffAndOnlyOnWordsEnable() {
            for flag in Self.flags {
                for env in [
                    [String: String](),
                    [flag: ""],
                    [flag: "0"],
                    [flag: "false"],
                    [flag: "no"],
                    [flag: "off"],
                    [flag: "2"],
                    [flag: "on1"],
                    [flag: "bogus"],
                ] {
                    #expect(!Qwen4ExpPooledBankPolicy.enabled(flag, environment: env), "\(env)")
                }
                for word in ["1", "true", "yes", "on", " TRUE ", "On"] {
                    #expect(
                        Qwen4ExpPooledBankPolicy.enabled(flag, environment: [flag: word]),
                        "\(flag)=\(word)")
                }
            }
        }
    }
}
