import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite("Inkling2PrewarmSwitchesTests")
    struct Inkling2PrewarmSwitchesTests {
        @Test("CBv2PrewarmAll defaults on with empty promptRows")
        func defaultsOnWithEmptyPromptRows() {
            #expect(CBv2PrewarmAll.defaultPromptRows.isEmpty)
            #expect(CBv2PrewarmAll.parseEnabled(environment: [:]))
            #expect(CBv2PrewarmAll.fitsFeatureBudget(rows: 2048, width: 2304))
            #expect(!CBv2PrewarmAll.fitsFeatureBudget(rows: 2048, width: 4096))
            #expect(!CBv2PrewarmAll.fitsFeatureBudget(rows: 0, width: 1))
            #expect(!CBv2PrewarmAll.fitsFeatureBudget(rows: Int.max, width: Int.max))
            #expect(CBv2PrewarmAll.sanitizePromptRows([5, 1, 5, 4, 2, 3]) == [5, 1, 4, 2])
            #expect(CBv2PrewarmAll.parsePromptRows(environment: [:]).isEmpty)
        }

        @Test(
            "DARKBLOOM_PREWARM_ALL uses strict boolean parsing and honors TTFT_SHAPE_WARMUP=0 kill switch"
        )
        func parseEnabledUsesStrictBooleansAndKillSwitch() {
            let onWords = ["1", " 1 ", "true", "TRUE", " on ", "Yes", "\tyes\n"]
            let offWords = ["0", " 0 ", "false", "FALSE", " off ", "No", "\tno\n"]
            let invalidWords = ["", "   ", "banana", "anything", "2", "enabled", "y", "t"]

            for on in onWords {
                #expect(
                    CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.enabledKey: on]),
                    "DARKBLOOM_PREWARM_ALL=\(on) must enable prewarm")
                #expect(
                    CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.shapeWarmupKey: on]),
                    "DARKBLOOM_TTFT_SHAPE_WARMUP=\(on) preserves the default")
            }

            for off in offWords {
                #expect(
                    !CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.enabledKey: off]),
                    "DARKBLOOM_PREWARM_ALL=\(off) must stay disabled")
                #expect(
                    !CBv2PrewarmAll.parseEnabled(environment: [
                        CBv2PrewarmAll.enabledKey: "1",
                        CBv2PrewarmAll.shapeWarmupKey: off,
                    ]),
                    "DARKBLOOM_TTFT_SHAPE_WARMUP=\(off) must disable prewarm even when PREWARM_ALL=1"
                )
            }

            for invalid in invalidWords {
                #expect(
                    !CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.enabledKey: invalid]),
                    "DARKBLOOM_PREWARM_ALL=\(invalid) must stay disabled (never treat typos as ON)")
            }
        }

        @Test(
            "DARKBLOOM_PREWARM_PROMPT_ROWS parses, deduplicates, bounds, and flags rejected tokens")
        func parsePromptRowsParsesDeduplicatesBoundsAndFlagsRejected() {
            let blank = CBv2PrewarmAll.parsePromptRowsDetailed(environment: [
                CBv2PrewarmAll.promptRowsKey: "  "
            ])
            #expect(blank.rows.isEmpty)
            #expect(blank.rejectedTokens.isEmpty)

            let clean = CBv2PrewarmAll.parsePromptRowsDetailed(environment: [
                CBv2PrewarmAll.promptRowsKey: "64, 512, 2048"
            ])
            #expect(clean.rows == [64, 512, 2048])
            #expect(clean.rejectedTokens.isEmpty)

            let mixed = CBv2PrewarmAll.parsePromptRowsDetailed(environment: [
                CBv2PrewarmAll.promptRowsKey: "2048, 64, 2048, 0, -8, abc, 999999, 512"
            ])
            #expect(mixed.rows == [2048, 64, 512])
            #expect(mixed.rejectedTokens == ["0", "-8", "abc", "999999"])

            #expect(
                CBv2PrewarmAll.parsePromptRows(environment: [
                    CBv2PrewarmAll.promptRowsKey: "\(CBv2PrewarmAll.maxPromptRowsBucket)"
                ]) == [CBv2PrewarmAll.maxPromptRowsBucket])
            let overLimit = CBv2PrewarmAll.parsePromptRowsDetailed(environment: [
                CBv2PrewarmAll.promptRowsKey: "\(CBv2PrewarmAll.maxPromptRowsBucket + 1)"
            ])
            #expect(overLimit.rows.isEmpty)
            #expect(overLimit.rejectedTokens == ["\(CBv2PrewarmAll.maxPromptRowsBucket + 1)"])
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
