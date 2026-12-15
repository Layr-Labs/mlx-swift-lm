import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite("Inkling2PrewarmSwitchesTests")
    struct Inkling2PrewarmSwitchesTests {
        @Test("CBv2PrewarmAll defaults to enabled with empty promptRows (no hardcoded [512])")
        func defaultsToEnabledWithEmptyPromptRows() {
            #expect(CBv2PrewarmAll.defaultPromptRows.isEmpty)
            #expect(CBv2PrewarmAll.parseEnabled(environment: [:]))
            #expect(CBv2PrewarmAll.parsePromptRows(environment: [:]).isEmpty)
        }

        @Test("DARKBLOOM_PREWARM_ALL and DARKBLOOM_TTFT_SHAPE_WARMUP disable prewarm")
        func parseEnabledHonorsBothRollbackSwitches() {
            let offWords = ["0", " 0 ", "false", "FALSE", " off ", "No", "\tno\n"]
            let onWords = ["1", " 1 ", "true", "TRUE", "on", "yes", "anything"]

            for off in offWords {
                #expect(
                    !CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.enabledKey: off]),
                    "DARKBLOOM_PREWARM_ALL=\(off) must disable prewarm")
                #expect(
                    !CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.shapeWarmupKey: off]),
                    "DARKBLOOM_TTFT_SHAPE_WARMUP=\(off) must disable prewarm")
                #expect(
                    !CBv2PrewarmAll.parseEnabled(environment: [
                        CBv2PrewarmAll.enabledKey: "1",
                        CBv2PrewarmAll.shapeWarmupKey: off,
                    ]),
                    "DARKBLOOM_TTFT_SHAPE_WARMUP=\(off) must still disable prewarm when PREWARM_ALL=1"
                )
            }

            for on in onWords {
                #expect(
                    CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.enabledKey: on]),
                    "DARKBLOOM_PREWARM_ALL=\(on) must keep prewarm enabled")
                #expect(
                    CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.shapeWarmupKey: on]),
                    "DARKBLOOM_TTFT_SHAPE_WARMUP=\(on) must keep prewarm enabled")
            }
        }

        @Test("DARKBLOOM_PREWARM_PROMPT_ROWS parses, deduplicates, and bounds serving buckets")
        func parsePromptRowsParsesDeduplicatesAndBounds() {
            #expect(
                CBv2PrewarmAll.parsePromptRows(environment: [
                    CBv2PrewarmAll.promptRowsKey: "  "
                ]).isEmpty)
            #expect(
                CBv2PrewarmAll.parsePromptRows(environment: [
                    CBv2PrewarmAll.promptRowsKey: "64, 512, 2048"
                ]) == [64, 512, 2048])
            #expect(
                CBv2PrewarmAll.parsePromptRows(environment: [
                    CBv2PrewarmAll.promptRowsKey: "2048, 64, 2048, 0, -8, abc, 999999, 512"
                ]) == [2048, 64, 512])
            #expect(
                CBv2PrewarmAll.parsePromptRows(environment: [
                    CBv2PrewarmAll.promptRowsKey: "\(CBv2PrewarmAll.maxPromptRowsBucket)"
                ]) == [CBv2PrewarmAll.maxPromptRowsBucket])
            #expect(
                CBv2PrewarmAll.parsePromptRows(environment: [
                    CBv2PrewarmAll.promptRowsKey: "\(CBv2PrewarmAll.maxPromptRowsBucket + 1)"
                ]).isEmpty)
        }

        @Test("sanitizePromptRows and TaskLocal overrides work deterministically")
        func sanitizeAndTaskLocalOverrides() {
            #expect(
                CBv2PrewarmAll.sanitizePromptRows([-1, 0, 128, 2048, 128, 32_768]) == [128, 2048])

            CBv2PrewarmAll.$enabledOverride.withValue(false) {
                #expect(!CBv2PrewarmAll.enabled)
            }
            CBv2PrewarmAll.$enabledOverride.withValue(true) {
                #expect(CBv2PrewarmAll.enabled)
            }
            CBv2PrewarmAll.$promptRowsOverride.withValue([64, 2048, 64, 0]) {
                #expect(CBv2PrewarmAll.promptRows == [64, 2048])
            }
        }
    }
}
