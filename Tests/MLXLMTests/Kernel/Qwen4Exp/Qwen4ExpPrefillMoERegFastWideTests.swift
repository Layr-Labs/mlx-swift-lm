import Testing

@testable import MLXLLM

@Suite(.serialized)
struct Qwen4ExpPrefillMoERegFastWideTests {
    /// The wide-window switch is default off: key absent keeps the parent
    /// schedule and adds no load-time probe.
    @Test func wideSwitchDefaultsOff() {
        #expect(Qwen4ExpPrefillMoENax.wideRowsFlag([:]) == false)
        #expect(Qwen4ExpPrefillMoENax.wideRowsByEnvironment == false)
        #expect(Qwen4ExpPrefillMoENax.wideRowsEnabled == false)
        #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 4096) == Qwen4ExpPrefillMoENax.standard)
    }

    /// Opt-in contract: only on words enable it, off words/unknown values keep
    /// it off, and an explicit PFMOE master off still disables it.
    @Test func wideSwitchParserIsOptIn() {
        let key = "DARKBLOOM_QWEN4_PFMOE_REG_FAST_WIDE"
        #expect(Qwen4ExpPrefillMoENax.wideRowsFlag([:]) == false)
        for value in ["0", "false", "no", "off", "garbage", ""] {
            #expect(Qwen4ExpPrefillMoENax.wideRowsFlag([key: value]) == false, "value \(value)")
        }
        for value in ["1", "true", "on", "yes", "force", "auto", "race"] {
            #expect(Qwen4ExpPrefillMoENax.wideRowsFlag([key: value]) == true, "value \(value)")
        }
        #expect(
            Qwen4ExpPrefillMoENax.wideRowsFlag([
                "DARKBLOOM_QWEN4_PFMOE": "0", key: "1",
            ]) == false)
        #expect(
            Qwen4ExpPrefillMoENax.wideRowsFlag([
                "DARKBLOOM_QWEN4_PFMOE": "1", key: "1",
            ]) == true)
    }

    /// Switch on: windows past the small-window limit up to the cap take the
    /// small schedule family (bm64 bk128) when the tensor units are present;
    /// larger windows, non-NAX hosts and switch-off keep the parent schedule.
    @Test func wideScheduleCoversPromptStripesOnlyWhenEnabled() {
        let small = Qwen4ExpPrefillMoENax.small
        let standard = Qwen4ExpPrefillMoENax.standard
        Qwen4ExpPrefillMoENax.$wideRowsOverride.withValue(true) {
            Qwen4ExpPrefillMoENax.$wideRowsAvailableOverride.withValue(true) {
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 32) == small)
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 768) == small)
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 769) == small)
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 2048) == small)
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 4096) == small)
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 8192) == small)
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 8193) == standard)
            }
            Qwen4ExpPrefillMoENax.$wideRowsAvailableOverride.withValue(false) {
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 4096) == standard)
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 8192) == standard)
            }
        }
        Qwen4ExpPrefillMoENax.$wideRowsOverride.withValue(false) {
            Qwen4ExpPrefillMoENax.$wideRowsAvailableOverride.withValue(true) {
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 4096) == standard)
                #expect(Qwen4ExpPrefillMoENax.schedule(tokens: 8192) == standard)
            }
        }
    }
}
