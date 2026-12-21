// CBv2MTPVerifyWidthPlannerTests.swift
//
// Pure policy and driver wiring tests for the default-off verify-width
// depth planner (`DARKBLOOM_CBV2_MTP_VERIFY_WIDTH_PLANNER`). Policy only:
// every depth still verifies target-authoritatively.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("CBv2MTPVerifyWidthPlanner")
struct CBv2MTPVerifyWidthPlannerTests {
    private let strong = [Double](repeating: 1.0, count: 7)

    private func row(
        _ probabilities: [Double], remaining: Int = 100, margin: Double? = nil
    ) -> CBv2MTPMarginalDepthPolicy.BatchRow {
        .init(
            remainingTokens: remaining, acceptanceProbabilities: probabilities,
            previousTargetTopTwoMargin: margin)
    }

    private func ledgerWithPlain(width: Int, nanos: UInt64) -> CBv2MTPVerifyWidthCostLedger {
        var ledger = CBv2MTPVerifyWidthCostLedger()
        let observed1 = ledger.observe(verifyWidth: width, depth: 0, wallTimeNanos: nanos)
        #expect(observed1)
        return ledger
    }

    private func measure(
        _ ledger: inout CBv2MTPVerifyWidthCostLedger, width: Int, depth: Int, nanos: UInt64
    ) {
        if depth > 0 {
            _ = ledger.observe(verifyWidth: width, depth: depth, wallTimeNanos: nanos)
        }
        let observed2 = ledger.observe(verifyWidth: width, depth: depth, wallTimeNanos: nanos)
        #expect(observed2)
    }

    @Test func switchParserIsDefaultOffAndAcceptsOnlyOnWords() {
        #expect(!CBv2MTPRoundDriver.verifyWidthPlannerSwitch(nil))
        #expect(!CBv2MTPRoundDriver.verifyWidthPlannerSwitch(""))
        for value in ["0", "false", "no", "off", "OFF", "2", "trueish", "on "] {
            #expect(!CBv2MTPRoundDriver.verifyWidthPlannerSwitch(value))
        }
        for value in ["1", "true", "TRUE", "yes", "Yes", "on", "ON"] {
            #expect(CBv2MTPRoundDriver.verifyWidthPlannerSwitch(value))
        }
    }

    @Test func verifyWidthCountsEveryTargetColumnAndFixedRows() {
        #expect(CBv2MTPVerifyWidthPlanner.verifyWidth(draftRows: 3, fixedRows: 1, depth: 2) == 10)
        #expect(CBv2MTPVerifyWidthPlanner.verifyWidth(draftRows: 1, fixedRows: 0, depth: 0) == 1)
        #expect(CBv2MTPVerifyWidthPlanner.verifyWidth(draftRows: 4, fixedRows: 2, depth: 3) == 18)
        #expect(CBv2MTPVerifyWidthPlanner.verifyWidth(draftRows: 0, fixedRows: 2, depth: 3) == 2)
        #expect(CBv2MTPVerifyWidthPlanner.verifyWidth(draftRows: -1, fixedRows: -2, depth: -3) == 0)
    }

    @Test func ledgerWarmsPositiveWidthsAndKeepsExactWidthsSeparate() {
        var ledger = CBv2MTPVerifyWidthCostLedger()
        let observed3 = ledger.observe(verifyWidth: 4, depth: 1, wallTimeNanos: 20_000_000)
        #expect(!observed3)
        #expect(ledger.sampleCount(verifyWidth: 4) == 0)
        #expect(ledger.measuredWidths.isEmpty)
        let observed4 = ledger.observe(verifyWidth: 4, depth: 1, wallTimeNanos: 20_000_000)
        #expect(observed4)
        #expect(ledger.exactEstimateNanos(verifyWidth: 4) == 20_000_000)
        let observed5 = ledger.observe(verifyWidth: 4, depth: 1, wallTimeNanos: 24_000_000)
        #expect(observed5)
        let clamped = ledger.exactEstimateNanos(verifyWidth: 4) ?? 0
        #expect(abs(clamped - 21_200_000) < 1)
        let observed6 = ledger.observe(verifyWidth: 8, depth: 3, wallTimeNanos: 30_000_000)
        #expect(!observed6)
        let observed7 = ledger.observe(verifyWidth: 8, depth: 3, wallTimeNanos: 30_000_000)
        #expect(observed7)
        #expect(ledger.measuredWidths == [4, 8])
        #expect(ledger.sampleCount(verifyWidth: 8) == 1)
        let observed8 = ledger.observe(verifyWidth: 0, depth: 1, wallTimeNanos: 1)
        #expect(!observed8)
        let observed9 = ledger.observe(verifyWidth: 4, depth: 1, wallTimeNanos: 0)
        #expect(!observed9)
    }

    @Test func ledgerDepthZeroUsesFirstSampleAndSnapsDownColdOutliers() {
        var ledger = CBv2MTPVerifyWidthCostLedger()
        let observed10 = ledger.observe(verifyWidth: 2, depth: 0, wallTimeNanos: 10_000_000)
        #expect(observed10)
        #expect(ledger.exactEstimateNanos(verifyWidth: 2) == 10_000_000)
        let observed11 = ledger.observe(verifyWidth: 2, depth: 0, wallTimeNanos: 4_000_000)
        #expect(observed11)
        #expect(ledger.exactEstimateNanos(verifyWidth: 2) == 4_000_000)
        let observed12 = ledger.observe(verifyWidth: 2, depth: 0, wallTimeNanos: 5_000_000)
        #expect(observed12)
        let updated = ledger.exactEstimateNanos(verifyWidth: 2) ?? 0
        #expect(abs(updated - 4_300_000) < 1)
    }

    @Test func ledgerInterpolatesInsideAndExtrapolatesOutsideMeasuredWidths() {
        var ledger = CBv2MTPVerifyWidthCostLedger()
        let observed13 = ledger.observe(verifyWidth: 2, depth: 0, wallTimeNanos: 10_000_000)
        #expect(observed13)
        measure(&ledger, width: 4, depth: 1, nanos: 20_000_000)
        measure(&ledger, width: 8, depth: 3, nanos: 40_000_000)
        #expect(ledger.exactEstimateNanos(verifyWidth: 3) == nil)
        #expect(abs((ledger.estimateNanos(verifyWidth: 3) ?? 0) - 15_000_000) < 1)
        #expect(abs((ledger.estimateNanos(verifyWidth: 6) ?? 0) - 30_000_000) < 1)
        #expect(abs((ledger.estimateNanos(verifyWidth: 10) ?? 0) - 50_000_000) < 1)
        #expect(abs((ledger.estimateNanos(verifyWidth: 1) ?? 0) - 5_000_000) < 1)
        var single = CBv2MTPVerifyWidthCostLedger()
        measure(&single, width: 4, depth: 1, nanos: 20_000_000)
        #expect(abs((single.estimateNanos(verifyWidth: 2) ?? 0) - 10_000_000) < 1)
        #expect(abs((single.estimateNanos(verifyWidth: 8) ?? 0) - 40_000_000) < 1)
        #expect(single.estimateNanos(verifyWidth: 0) == nil)
    }

    @Test func expectedTokensModelsPerRowAndCommonWidthCommits() {
        let both = [row(strong), row([Double](repeating: 0.5, count: 7))]
        #expect(
            CBv2MTPVerifyWidthPlanner.expectedCommittedTokens(
                depth: 0, rows: both, fixedTokenRows: 1, commitsPerRow: true) == 3)
        let perRow = CBv2MTPVerifyWidthPlanner.expectedCommittedTokens(
            depth: 2, rows: both, fixedTokenRows: 1, commitsPerRow: true)
        #expect(abs(perRow - 5.75) < 1e-9)
        let common = CBv2MTPVerifyWidthPlanner.expectedCommittedTokens(
            depth: 2, rows: both, fixedTokenRows: 1, commitsPerRow: false)
        #expect(abs(common - 4.5) < 1e-9)
    }

    @Test func topTwoMarginCapsOnlyTheFirstTwoDraftPositions() {
        let capped = row([Double](repeating: 1.0, count: 7), margin: 0)
        let expected = CBv2MTPVerifyWidthPlanner.expectedCommittedTokens(
            depth: 2, rows: [capped], fixedTokenRows: 0, commitsPerRow: true)
        #expect(abs(expected - 1.75) < 1e-9)
    }

    @Test func coldStartProbesOnlyTheClosestUnmeasuredWidth() {
        var ledger = ledgerWithPlain(width: 1, nanos: 10_000_000)
        let decision = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 4, verificationLimit: 4, rows: [row(strong)], fixedTokenRows: 0,
            commitsPerRow: true, ledger: ledger)
        #expect(decision.depth == 1)
        #expect(decision.verifyWidth == 2)
        #expect(decision.reason == "frontier_probe")
        let lowAcceptance = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 4, verificationLimit: 4, rows: [row([Double](repeating: 0.2, count: 7))],
            fixedTokenRows: 0, commitsPerRow: true, ledger: ledger)
        #expect(lowAcceptance.depth == 0)
        #expect(lowAcceptance.reason == "plain")
        measure(&ledger, width: 2, depth: 1, nanos: 12_000_000)
        let second = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 4, verificationLimit: 4, rows: [row(strong)], fixedTokenRows: 0,
            commitsPerRow: true, ledger: ledger)
        #expect(second.depth == 2)
        #expect(second.verifyWidth == 3)
        #expect(second.reason == "frontier_probe")
        measure(&ledger, width: 3, depth: 2, nanos: 30_000_000)
        let settled = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 4, verificationLimit: 4, rows: [row(strong)], fixedTokenRows: 0,
            commitsPerRow: true, ledger: ledger)
        #expect(settled.depth == 1)
        #expect(settled.reason == "measured")
    }

    @Test func measuredWidthTransfersAcrossBatchShapes() {
        var ledger = ledgerWithPlain(width: 2, nanos: 10_000_000)
        measure(&ledger, width: 8, depth: 1, nanos: 20_000_000)
        let decision = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 3, verificationLimit: 3, rows: [row(strong), row(strong)],
            fixedTokenRows: 0, commitsPerRow: true, ledger: ledger)
        #expect(decision.depth == 3)
        #expect(decision.verifyWidth == 8)
        #expect(decision.reason == "measured")
    }

    @Test func commonWidthAndPerRowCommitChooseDifferentDepths() {
        var ledger = ledgerWithPlain(width: 2, nanos: 10_000_000)
        measure(&ledger, width: 4, depth: 1, nanos: 12_000_000)
        let rows = [row(strong), row([Double](repeating: 0.1, count: 7))]
        let perRow = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 1, verificationLimit: 1, rows: rows, fixedTokenRows: 0,
            commitsPerRow: true, ledger: ledger)
        let common = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 1, verificationLimit: 1, rows: rows, fixedTokenRows: 0,
            commitsPerRow: false, ledger: ledger)
        #expect(perRow.depth == 1)
        #expect(common.depth == 0)
    }

    @Test func plannerRespectsOfferedVerificationAndRemainingTokenCaps() {
        var ledger = ledgerWithPlain(width: 1, nanos: 10_000_000)
        measure(&ledger, width: 2, depth: 1, nanos: 12_000_000)
        let offeredZero = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 0, verificationLimit: 5, rows: [row(strong)], fixedTokenRows: 0,
            commitsPerRow: true, ledger: ledger)
        #expect(offeredZero.depth == 0)
        let limitZero = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 5, verificationLimit: 0, rows: [row(strong)], fixedTokenRows: 0,
            commitsPerRow: true, ledger: ledger)
        #expect(limitZero.depth == 0)
        let oneToken = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 5, verificationLimit: 5, rows: [row(strong, remaining: 1)],
            fixedTokenRows: 0, commitsPerRow: true, ledger: ledger)
        #expect(oneToken.depth == 0)
        let twoTokens = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 5, verificationLimit: 5, rows: [row(strong, remaining: 2)],
            fixedTokenRows: 0, commitsPerRow: true, ledger: ledger)
        #expect(twoTokens.depth == 1)
        let empty = CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: 5, verificationLimit: 5, rows: [], fixedTokenRows: 2,
            commitsPerRow: true, ledger: ledger)
        #expect(empty.depth == 0)
        #expect(empty.reason == "no_draft_rows")
    }

    @Test func controllerResetClearsLearnedWidths() {
        let controller = CBv2MTPVerifyWidthController()
        #expect(controller.observeStepCost(verifyWidth: 1, depth: 0, wallTimeNanos: 10_000_000))
        #expect(controller.sampleCount(verifyWidth: 1) == 1)
        controller.reset()
        #expect(controller.sampleCount(verifyWidth: 1) == 0)
        #expect(controller.measuredWidths.isEmpty)
        #expect(controller.observeChainedPlain(verifyWidth: 3, wallTimeNanos: 9_000_000))
        #expect(controller.sampleCount(verifyWidth: 3) == 1)
    }

    @Test func driverOffSwitchLeavesPlannerUntouched() throws {
        let driver = try makeDriver()
        driver.verifyWidthPlannerForTesting = false
        #expect(!driver.verifyWidthPlannerEnabled)
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        recordStep(
            driver, decision: driver.planDecision, actualDepth: 0, plannedVerifyWidth: 1,
            wallTimeNanos: 10_000_000, finalizedPlainWork: true)
        #expect(driver.verifyWidthSamplesForTesting(verifyWidth: 1) == 0)
        #expect(driver.verifyWidthControllerForTesting == nil)
    }

    @Test func driverOnSwitchRecordsExactWidthsAndSelectsFromLedger() throws {
        let driver = try makeDriver()
        driver.verifyWidthPlannerForTesting = true
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        recordStep(
            driver, decision: driver.planDecision, actualDepth: 0, plannedVerifyWidth: 1,
            wallTimeNanos: 10_000_000, finalizedPlainWork: true)
        #expect(driver.verifyWidthSamplesForTesting(verifyWidth: 1) == 1)
        let depthOne = CBv2MTPDepthDecision(
            depth: 1, decodeRowBucket: driver.planDecision.decodeRowBucket,
            reason: "test", isExploration: false)
        recordStep(
            driver, decision: depthOne, actualDepth: 1, plannedVerifyWidth: 2,
            wallTimeNanos: 20_000_000, finalizedVerification: true)
        #expect(driver.verifyWidthSamplesForTesting(verifyWidth: 2) == 0)
        recordStep(
            driver, decision: depthOne, actualDepth: 1, plannedVerifyWidth: 2,
            wallTimeNanos: 12_000_000, finalizedVerification: true)
        #expect(driver.verifyWidthSamplesForTesting(verifyWidth: 2) == 1)
        driver.batchDepthEnabled = false
        #expect(driver.verifyWidthPlanCommitsPerRow)
        let selected = driver.verifyWidthMarginalDepth(
            rows: [(id: .init(1), remainingTokens: 100)], fixedTokenRows: 0,
            offeredDepth: 3, verificationLimit: 3)
        #expect(selected == 2)
        driver.verifyWidthPlannerForTesting = false
        #expect(driver.verifyWidthControllerForTesting == nil)
    }

    @Test func plannerOwnsColdProbePreviewAndWidthCap() throws {
        let driver = try makeDriver()
        driver.verifyWidthPlannerForTesting = true
        driver.maximumDepthByDecodeRowsForTesting = [3, 2, 1]
        let cold = driver.previewPlanDecision(plannedDecodeRows: 3, canSpeculate: true)
        #expect(driver.requiresNonChainedDepthZeroProbe(cold))
        #expect(driver.verifyWidthControllerForTesting == nil)
        driver.beginPlan(plannedDecodeRows: 3, canSpeculate: true)
        #expect(driver.planDecision == cold)
        recordStep(driver, decision: cold, actualDepth: 0, plannedVerifyWidth: 3,
                   wallTimeNanos: 100, finalizedPlainWork: true)
        let offer = driver.previewPlanDecision(plannedDecodeRows: 3, canSpeculate: true)
        driver.beginPlan(plannedDecodeRows: 3, canSpeculate: true)
        #expect(driver.planDecision == offer)
        #expect(offer.depth == 1)
        #expect(driver.controllerDecision.reason == "verify_width")
        #expect(driver.verifyWidthSamplesForTesting(verifyWidth: 3) == 1)
        driver.resetCostLearning()
        #expect(driver.previewPlanDecision(plannedDecodeRows: 3, canSpeculate: true) == cold)
    }

    @Test func replayTraceIsDeterministicAndBeatsAlwaysPlain() throws {
        let fixtureURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("tools/fixtures/mtp-verify-width-replay.json")
        let fixture = try JSONDecoder().decode(
            ReplayFixture.self, from: Data(contentsOf: fixtureURL))
        let first = replay(fixture)
        let second = replay(fixture)
        #expect(first.decisions == second.decisions)
        #expect(first.emittedTokens == second.emittedTokens)
        #expect(!first.decisions.isEmpty)
        #expect(first.decisions.count == fixture.steps.count)
        for (step, depth) in zip(fixture.steps, first.decisions) {
            let cap = min(
                CBv2MTPVerifyWidthPlanner.maximumDepth,
                min(step.offeredDepth, min(step.verificationLimit, step.remainingTokens - 1)))
            #expect(depth >= 0 && depth <= max(0, cap))
            #expect(depth <= step.offeredDepth && depth <= step.verificationLimit)
        }
        #expect(first.measuredWidths.count > 1)
        #expect(first.emittedTokens > first.plainEmittedTokens)
        let plannerRate = Double(first.emittedTokens) / Double(first.plannerNanos)
        let plainRate = Double(first.plainEmittedTokens) / Double(first.plainNanos)
        #expect(plannerRate > plainRate)
    }

    private struct ReplayFixture: Decodable {
        struct Step: Decodable {
            let draftRows: Int
            let fixedRows: Int
            let offeredDepth: Int
            let verificationLimit: Int
            let remainingTokens: Int
            let acceptance: Double
        }
        let seed: UInt64
        let baseNanos: UInt64
        let nanosPerWidth: UInt64
        let steps: [Step]
    }

    private struct ReplayResult {
        let decisions: [Int]
        let measuredWidths: [Int]
        let emittedTokens: Int
        let plainEmittedTokens: Int
        let plannerNanos: UInt64
        let plainNanos: UInt64
    }

    private func replay(_ fixture: ReplayFixture) -> ReplayResult {
        let controller = CBv2MTPVerifyWidthController()
        var lcg = fixture.seed
        func nextUnit() -> Double {
            lcg = lcg &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let top = (lcg >> 11) & 0x000F_FFFF_FFFF_FFFF
            return Double(top) / Double(0x0010_0000_0000_0000)
        }
        func roundCost(width: Int) -> UInt64 {
            fixture.baseNanos + fixture.nanosPerWidth &* UInt64(max(0, width))
        }
        var decisions: [Int] = []
        var emitted = 0
        var plainEmitted = 0
        var plannerNanos: UInt64 = 0
        var plainNanos: UInt64 = 0
        for step in fixture.steps {
            let rows = (0 ..< step.draftRows).map { _ in
                row([Double](repeating: step.acceptance, count: 7), remaining: step.remainingTokens)
            }
            let decision = controller.decide(
                offeredDepth: step.offeredDepth,
                verificationLimit: step.verificationLimit,
                rows: rows,
                fixedTokenRows: step.fixedRows,
                commitsPerRow: true)
            decisions.append(decision.depth)
            let width = decision.verifyWidth
            let cost = roundCost(width: width)
            plannerNanos &+= cost
            let plainWidth = CBv2MTPVerifyWidthPlanner.verifyWidth(
                draftRows: step.draftRows, fixedRows: step.fixedRows, depth: 0)
            plainNanos &+= roundCost(width: plainWidth)
            plainEmitted += step.fixedRows + step.draftRows
            var tokenCount = step.fixedRows
            for _ in 0 ..< step.draftRows {
                var accepted = 0
                var sawReject = false
                for _ in 0 ..< decision.depth {
                    if !sawReject, nextUnit() < step.acceptance {
                        accepted += 1
                    } else {
                        sawReject = true
                    }
                }
                tokenCount += 1 + accepted
            }
            emitted += tokenCount
            controller.observeStepCost(
                verifyWidth: width, depth: decision.depth, wallTimeNanos: cost)
        }
        return ReplayResult(
            decisions: decisions, measuredWidths: controller.measuredWidths,
            emittedTokens: emitted, plainEmittedTokens: plainEmitted,
            plannerNanos: plannerNanos, plainNanos: plainNanos)
    }

    private func makeDriver() throws -> CBv2MTPRoundDriver {
        let model = VerifyWidthTestModel()
        return try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: VerifyWidthTestDrafter(target: model),
                config: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 3, maxSpeculativeBatch: 4,
                    fixedDraftTokens: nil, verificationMode: .rectangular)))
    }

    private func recordStep(
        _ driver: CBv2MTPRoundDriver,
        decision: CBv2MTPDepthDecision,
        actualDepth: Int,
        plannedVerifyWidth: Int,
        wallTimeNanos: UInt64,
        finalizedPlainWork: Bool = false,
        finalizedVerification: Bool = false
    ) {
        driver.recordStepCost(
            CBv2MTPStepMeasurement(
                decision: decision, actualDepth: actualDepth, costEligible: true,
                chained: false, seedOnly: false, plannedVerifyWidth: plannedVerifyWidth),
            wallTimeNanos: wallTimeNanos,
            finalizedPlainWork: finalizedPlainWork,
            finalizedSeedIDs: [],
            finalizedVerification: finalizedVerification,
            claimedSeedCostNanos: 0)
    }
}

private final class VerifyWidthTestModel: CBv2MTPSteppableModel, CBv2MTPPolicyTopTwoProviding {
    var mtpCaptureLayers: CBv2MTPCaptureLayers? { nil }
    var supportsRequestStatefulMTP: Bool { true }
    var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(self) }
    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        preconditionFailure("verify-width tests never execute model graphs")
    }
    func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
        -> (logits: MLXArray, lastHidden: MLXArray)
    {
        preconditionFailure("verify-width tests never execute model graphs")
    }
    func cbv2MTPTopTwo(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray) {
        preconditionFailure("verify-width tests never score logits")
    }
}

private final class VerifyWidthTestDrafter: CBv2MTPRequestStatefulDrafter {
    final class Capture: CBv2MTPPreparedCapture {}
    final class State: CBv2MTPRequestState {
        var committedInputCount: Int { 0 }
        var stagedInputCount: Int { 0 }
    }
    let target: VerifyWidthTestModel
    init(target: VerifyWidthTestModel) {
        self.target = target
    }
    var mtpTargetIdentity: ObjectIdentifier? { target.mtpTargetIdentity }
    var commitsAcceptedPrefixPerRow: Bool { true }
    var maximumSpeculativeBatch: Int? { 4 }
    var requestStateBytesPerToken: Int { 1024 }
    func prepare(rows: [CBv2MTPRowCapture]) -> any CBv2MTPPreparedCapture { Capture() }
    func draftStep(tokens: MLXArray, hidden: MLXArray, prepared: any CBv2MTPPreparedCapture)
        -> (tokens: MLXArray, hidden: MLXArray)
    {
        preconditionFailure("verify-width tests never draft")
    }
    func makeRequestState() -> any CBv2MTPRequestState { State() }
    func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState
    ) {}
    func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        preconditionFailure("verify-width tests never draft")
    }
    func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] { [] }
    func finalizeRound(
        requestState: any CBv2MTPRequestState, confirmedInputTokens: Int,
        committedDraftTokens: MLXArray, committedTargetHidden: MLXArray
    ) {}
    func discardRound(requestState: any CBv2MTPRequestState) {}
    func releaseRequestState(_ requestState: any CBv2MTPRequestState) {}
}
