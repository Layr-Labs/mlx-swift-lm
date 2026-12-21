import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// The opt-in mixed-sample packed prompt prefill switch
    /// (`DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE`): default off, exact
    /// rollback on unset or any non-on value.
    struct CBv2PackedPrefillBatchingTests {
        @Test func environmentSwitchIsDefaultOff() {
            #expect(!CBv2PackedPrefillBatching.mixesSamples(environment: [:]))
            for raw in ["", "0", "false", "no", "off", "2", "enabled", "yes please"] {
                #expect(
                    !CBv2PackedPrefillBatching.mixesSamples(
                        environment: [CBv2PackedPrefillBatching.mixedSampleFlag: raw]),
                    "value \(raw.debugDescription) must stay off")
            }
        }

        @Test func environmentSwitchAcceptsOnWords() {
            for raw in ["1", "true", "TRUE", "yes", "Yes", "on", " On "] {
                #expect(
                    CBv2PackedPrefillBatching.mixesSamples(
                        environment: [CBv2PackedPrefillBatching.mixedSampleFlag: raw]),
                    "value \(raw.debugDescription) must turn the switch on")
            }
        }

        @Test func engineConfigLeavesTheSwitchToTheEnvironment() {
            #expect(CBv2EngineLoopConfig().packedPrefillMixesSamples == nil)
        }
    }
}
