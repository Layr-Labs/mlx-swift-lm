import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS` is an explicit opt-in: only the
    /// four on words enable it, and only a genuinely mixed plan (at least one
    /// carry-ready row and one carry-missing row) keeps its positive depth
    /// instead of forcing a synchronized seed.
    struct CBv2MTPMixedCarryRoundsTests {
        @Test(arguments: [nil, "", " ", "1", "true", "TRUE", " yes ", "on", "On\n"] as [String?])
        func defaultsOnAndAcceptsOnWords(_ raw: String?) {
            #expect(CBv2MTPMixedCarryRounds.parse(raw))
        }

        @Test(
            arguments: ["0", "false", "FALSE", "no", "off", " Off\n"]
                as [String?])
        func killSwitchWordsKeepTheParentSynchronizedSeed(_ raw: String?) {
            #expect(!CBv2MTPMixedCarryRounds.parse(raw))
        }

        @Test func mixedPlanRequiresBothCarryStates() {
            #expect(
                CBv2MTPMixedCarryRounds.defersSynchronizedSeed(
                    enabled: true, carryReadyRows: 1, carryMissingRows: 1))
            #expect(
                CBv2MTPMixedCarryRounds.defersSynchronizedSeed(
                    enabled: true, carryReadyRows: 2, carryMissingRows: 1))
            #expect(
                !CBv2MTPMixedCarryRounds.defersSynchronizedSeed(
                    enabled: true, carryReadyRows: 0, carryMissingRows: 2))
            #expect(
                !CBv2MTPMixedCarryRounds.defersSynchronizedSeed(
                    enabled: true, carryReadyRows: 2, carryMissingRows: 0))
            #expect(
                !CBv2MTPMixedCarryRounds.defersSynchronizedSeed(
                    enabled: false, carryReadyRows: 1, carryMissingRows: 1))
        }

        @Test func configDefaultsToTheProcessSwitch() {
            #expect(CBv2EngineLoopConfig().mtpMixedCarryRounds == nil)
            #expect(
                CBv2MTPMixedCarryRounds.environmentKey
                    == "DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS")
        }

        @Test func mixedCarryVerifyStepsAreCostIneligibleOnlyWhenEnabled() {
            #expect(
                !CBv2MTPMixedCarryRounds.costEligible(
                    parentEligible: true, enabled: true, hasVerify: true, hasSeedRows: true))
            #expect(
                CBv2MTPMixedCarryRounds.costEligible(
                    parentEligible: true, enabled: false, hasVerify: true, hasSeedRows: true))
            #expect(
                CBv2MTPMixedCarryRounds.costEligible(
                    parentEligible: true, enabled: true, hasVerify: true, hasSeedRows: false))
            #expect(
                CBv2MTPMixedCarryRounds.costEligible(
                    parentEligible: true, enabled: true, hasVerify: false, hasSeedRows: true))
            #expect(
                !CBv2MTPMixedCarryRounds.costEligible(
                    parentEligible: false, enabled: false, hasVerify: false, hasSeedRows: false))
        }
    }
}
