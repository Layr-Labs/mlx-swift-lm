import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("CBv2MTPDepthController")
struct CBv2MTPDepthControllerTests {
    /// The static cohort cap: a plan of at least `maximumRows` decode rows
    /// runs at depth zero; nil or a non-positive cap never holds.
    @Test func cohortCapHoldsPlansOfAtLeastItsRows() {
        #expect(!EngineLoopV2.mtpCohortHoldsDepthZero(plannedDecodeRows: 4, maximumRows: 5))
        #expect(EngineLoopV2.mtpCohortHoldsDepthZero(plannedDecodeRows: 5, maximumRows: 5))
        #expect(EngineLoopV2.mtpCohortHoldsDepthZero(plannedDecodeRows: 8, maximumRows: 5))
        #expect(EngineLoopV2.mtpCohortHoldsDepthZero(plannedDecodeRows: 2, maximumRows: 2))
        #expect(!EngineLoopV2.mtpCohortHoldsDepthZero(plannedDecodeRows: 8, maximumRows: nil))
        #expect(!EngineLoopV2.mtpCohortHoldsDepthZero(plannedDecodeRows: 8, maximumRows: 0))
    }

    @Test func unchainedTargetPrefixDriverUsesActualIsolatedBaseline() throws {
        let model = MTPControllerTestModel()
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model,
                drafter: MTPControllerTestDrafter(target: model, targetPrefixAcceptance: true),
                config: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 1,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil),
                supportsOrdinaryDecodeChaining: false))
        let isolated = begin(driver)
        #expect(isolated.reason == "warmup_baseline")
        record(
            driver, decision: isolated, actualDepth: 0,
            wallTimeNanos: 12_000_000, finalizedPlainWork: true)
        let probe = begin(driver)
        #expect(probe.depth == 1 && probe.reason == "explore_cost")
        let baseline = try #require(driver.metricsSnapshot().costInputs.first { $0.depth == 0 })
        #expect(baseline.samples == 1 && baseline.ewmaWallTimeNanos == 12_000_000)
        // An unchained step remains an isolated sample, even if a caller reports
        // an unrelated successor. It is never a chained-cadence observation.
        driver.recordCommittedDecodeBaseline(
            measurement: .init(
                decision: isolated, actualDepth: 0, costEligible: true,
                chained: false, seedOnly: false),
            completedAtNanos: 1_000_000_000, sampledRows: [.init(1)],
            finalizedPlainRowCount: 1, hasChainedSuccessor: true)
        #expect(driver.metricsSnapshot().costInputs.first { $0.depth == 0 }?.samples == 1)
    }

    @Test func targetPrefixDriverRequiresRealCommittedDecodeCalibration() throws {
        let model = MTPControllerTestModel()
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model,
                drafter: MTPControllerTestDrafter(target: model, targetPrefixAcceptance: true),
                config: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 1,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil,
                    maxAutomaticRectangularTokens: 2, requestProbeDepth: nil)))
        record(
            driver, decision: begin(driver), actualDepth: 0,
            wallTimeNanos: 12_000_000, finalizedPlainWork: true)
        let calibration = begin(driver)
        #expect(calibration.reason == "warmup_chained_baseline")
        let measurement = CBv2MTPStepMeasurement(
            decision: calibration, actualDepth: 0, costEligible: true,
            chained: true, seedOnly: false)
        let rows = [CBv2RequestID(1)]
        var timestamp: UInt64 = 1_000_000_000
        func commit(
            _ sample: CBv2MTPStepMeasurement?, finalizedRows: Int = 1,
            successor: Bool = true
        ) {
            timestamp += 8_000_000
            driver.recordCommittedDecodeBaseline(
                measurement: sample, completedAtNanos: timestamp,
                sampledRows: rows, finalizedPlainRowCount: finalizedRows,
                hasChainedSuccessor: successor)
        }
        // Each disqualifying finalize clears the preceding anchor. None of
        // these gaps may become the three required steady baseline samples.
        let invalidSamples: [CBv2MTPStepMeasurement?] = [
            nil,
            .init(
                decision: calibration, actualDepth: 0, costEligible: false,
                chained: true, seedOnly: false),
            .init(
                decision: calibration, actualDepth: 0, costEligible: true,
                chained: true, seedOnly: true),
            .init(
                decision: calibration, actualDepth: 0, costEligible: true,
                chained: false, seedOnly: false),
        ]
        for invalid in invalidSamples {
            commit(measurement)
            commit(invalid)
            #expect(begin(driver).reason == "warmup_chained_baseline")
        }
        commit(measurement)
        commit(measurement, finalizedRows: 0)
        commit(measurement)
        commit(measurement, successor: false)
        timestamp += 60_000_000_000  // idle between requests is excluded
        commit(measurement)  // pipeline fill anchor
        for _ in 0 ..< 2 {
            commit(measurement)
            #expect(begin(driver).reason == "warmup_chained_baseline")
        }
        commit(measurement)
        let probe = begin(driver)
        #expect(probe.depth == 1)
        #expect(probe.reason == "explore_cost")
        let baseline = try #require(
            driver.metricsSnapshot().costInputs.first {
                $0.depth == 0
            })
        #expect(baseline.samples == 3)
        #expect(baseline.ewmaWallTimeNanos == 8_000_000)
        #expect(baseline.totalWallTimeNanos == 24_000_000)
    }

    @Test func statelessDriverKeepsWarmupTelemetryAndLearnsRetainedCarry() throws {
        let model = MTPControllerTestModel()
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model,
                drafter: MTPControllerTestDrafter(target: model, targetPrefixAcceptance: true),
                config: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 1,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil,
                    maxAutomaticRectangularTokens: 2, requestProbeDepth: nil)))
        record(
            driver, decision: begin(driver), actualDepth: 0,
            wallTimeNanos: 12_000_000, finalizedPlainWork: true)
        let rows = [CBv2RequestID(1)]
        let calibration = CBv2MTPStepMeasurement(
            decision: begin(driver), actualDepth: 0,
            costEligible: true, chained: true, seedOnly: false)
        for index in 0 ..< 4 {
            driver.recordCommittedDecodeBaseline(
                measurement: calibration,
                completedAtNanos: 1_000_000_000 + UInt64(index) * 8_700_000,
                sampledRows: rows, finalizedPlainRowCount: 1, hasChainedSuccessor: true)
        }
        let probe = begin(driver)
        driver.recordStepCost(
            .init(
                decision: probe, actualDepth: 0, costEligible: true, chained: false, seedOnly: true),
            wallTimeNanos: 8_000_000, finalizedPlainWork: true,
            finalizedSeedIDs: Set(rows), finalizedVerification: false, claimedSeedCostNanos: 0,
            completedAtNanos: 2_000_000_000, committedRows: rows, committedTokenCount: 1)
        let seedCost = driver.claimPendingSeedCost(
            decodeRowBucket: 1, finalizedVerifyIDs: Set(rows))
        driver.recordStepCost(
            .init(
                decision: probe, actualDepth: 1, costEligible: true, chained: false, seedOnly: false
            ),
            wallTimeNanos: 900_000_000, finalizedPlainWork: false,
            finalizedSeedIDs: [], finalizedVerification: true, claimedSeedCostNanos: seedCost,
            completedAtNanos: 2_900_000_000, committedRows: rows, committedTokenCount: 2)
        #expect(driver.metricsSnapshot().totalRoundWallTimeNanos == 908_000_000)
        #expect(driver.metricsSnapshot().costInputs.allSatisfy { $0.depth == 0 })
        for index in 1 ..< 8 {
            let confirmation = begin(driver)
            #expect(confirmation.depth == 1)
            #expect(confirmation.reason == "explore_window")
            driver.recordStepCost(
                .init(
                    decision: confirmation, actualDepth: 1, costEligible: true, chained: false,
                    seedOnly: false),
                wallTimeNanos: 14_000_000, finalizedPlainWork: false,
                finalizedSeedIDs: [], finalizedVerification: true, claimedSeedCostNanos: 0,
                completedAtNanos: 2_900_000_000 + UInt64(index) * 16_000_000,
                committedRows: rows, committedTokenCount: 2)
            if index < 7 {
                #expect(driver.metricsSnapshot().costInputs.allSatisfy { $0.depth == 0 })
            }
        }
        let cost = try #require(driver.metricsSnapshot().costInputs.first { $0.depth == 1 })
        #expect(cost.samples == 1)
        #expect(cost.ewmaWallTimeNanos == 112_000_000)
        #expect(cost.ewmaNanosPerCommittedToken == 8_000_000)
        #expect(driver.metricsSnapshot().totalRoundWallTimeNanos == 1_020_000_000)
        let active = begin(driver)
        #expect(active.reason == "goodput")
        driver.recordStepCost(
            .init(
                decision: active, actualDepth: 1, costEligible: true, chained: false,
                seedOnly: false),
            wallTimeNanos: 14_000_000, finalizedPlainWork: false,
            finalizedSeedIDs: [], finalizedVerification: true, claimedSeedCostNanos: 0,
            completedAtNanos: 3_028_000_000, committedRows: rows, committedTokenCount: 2)
        #expect(begin(driver).reason == "goodput_window")
        #expect(driver.planDepth == 1)
        driver.clampPlanDepth(to: 0, reason: "tail_depth")
        #expect(driver.planDepth == 0)
        #expect(begin(driver).reason == "goodput")
        #expect(driver.metricsSnapshot().costInputs.first { $0.depth == 1 }?.samples == 1)
    }

    @Test func automaticVerificationCapsDepthByRectangularWork() throws {
        let model = MTPControllerTestModel()
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: MTPControllerTestDrafter(target: model),
                config: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 7, maxSpeculativeBatch: 8,
                    fixedDraftTokens: 7, verificationMode: .automatic,
                    maxAutomaticRectangularTokens: 8)))

        #expect(driver.maximumAutomaticDepth(plannedDecodeRows: 1) == 7)
        #expect(driver.maximumAutomaticDepth(plannedDecodeRows: 2) == 3)
        #expect(driver.maximumAutomaticDepth(plannedDecodeRows: 4) == 1)
        #expect(driver.maximumAutomaticDepth(plannedDecodeRows: 8) == 0)
        #expect(driver.previewDecision(plannedDecodeRows: 4, canSpeculate: true).depth == 1)
        let blocked = driver.previewDecision(plannedDecodeRows: 8, canSpeculate: true)
        #expect(blocked.depth == 0)
        #expect(blocked.reason == "automatic_rectangular_limit")
    }

    @Test func fixedOverrideIncludesZeroAndClampsToTestedMaximum() {
        let zero = CBv2MTPDepthController(maxDepth: 7, fixedDepth: 0)
        #expect(zero.select(plannedDecodeRows: 1, canSpeculate: true).depth == 0)

        let two = CBv2MTPDepthController(maxDepth: 7, fixedDepth: 2)
        #expect(two.select(plannedDecodeRows: 4, canSpeculate: true).depth == 2)

        let clamped = CBv2MTPDepthController(maxDepth: 99, fixedDepth: 99)
        #expect(clamped.maxDepth == 7)
        #expect(clamped.fixedDepth == 7)
    }

    @Test func fixedDepthByDecodeRowsFollowsThePlanWidth() {
        let table = CBv2MTPDepthController(
            maxDepth: 3, fixedDepth: 3, fixedDepthByDecodeRows: [3, 2, 2, 2, 1])
        let widths = [1: 3, 2: 2, 3: 2, 4: 2, 5: 1, 8: 1]
        for (rows, depth) in widths {
            let decision = table.select(plannedDecodeRows: rows, canSpeculate: true)
            #expect(decision.depth == depth, "rows \(rows)")
            #expect(decision.reason == "fixed_by_rows" && !decision.isExploration)
        }
        #expect(table.select(plannedDecodeRows: 2, canSpeculate: false).depth == 0)
        // The fixed depth caps every entry; without one the table is unused.
        let capped = CBv2MTPDepthController(
            maxDepth: 3, fixedDepth: 1, fixedDepthByDecodeRows: [3, 2])
        #expect(capped.select(plannedDecodeRows: 1, canSpeculate: true).depth == 1)
        let adaptive = CBv2MTPDepthController(
            maxDepth: 3, fixedDepth: nil, fixedDepthByDecodeRows: [3])
        #expect(adaptive.fixedDepthByDecodeRows == nil)
        // The config clamps entries and treats an empty table as none.
        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 3, fixedDraftTokens: 3,
            fixedDraftTokensByDecodeRows: [9, -1, 2])
        #expect(config.fixedDraftTokensByDecodeRows == [3, 0, 2])
        #expect(CBv2MTPConfig(fixedDraftTokensByDecodeRows: []).fixedDraftTokensByDecodeRows == nil)
    }

    /// The drafter's width caps (`cohortMaximumDraftDepth(decodeRows:)`): a
    /// capped width never explores, probes or selects past its cap, however
    /// cheap deeper rounds look; narrower widths keep the controller's own
    /// limit.
    @Test func widthCapsBoundEveryAdaptiveDecisionForTheirWidth() {
        let controller = CBv2MTPDepthController(
            maxDepth: 3, fixedDepth: nil, maxDepthByDecodeRows: [3, 3, 1])
        #expect(controller.depthCap(plannedDecodeRows: 1) == 3)
        #expect(controller.depthCap(plannedDecodeRows: 3) == 1)
        #expect(controller.depthCap(plannedDecodeRows: 8) == 1)
        #expect(
            controller.select(plannedDecodeRows: 4, canSpeculate: true).reason
                == "warmup_baseline")
        controller.observeCost(decodeRowBucket: 4, depth: 0, wallTimeNanos: 10_000_000)
        let explore = controller.select(plannedDecodeRows: 4, canSpeculate: true)
        #expect(explore.depth == 1 && explore.reason == "explore_cost")
        controller.observeCost(decodeRowBucket: 4, depth: 1, wallTimeNanos: 10_100_000)
        for _ in 0 ..< 20 {
            controller.observeAcceptance(decodeRowBucket: 4, drafted: 3, accepted: 3)
        }
        var depths = Set<Int>()
        for _ in 0 ..< 200 {
            let decision = controller.select(plannedDecodeRows: 4, canSpeculate: true)
            #expect(decision.depth <= 1, "\(decision.reason)")
            depths.insert(decision.depth)
        }
        #expect(depths.contains(1))
        for depth in 0 ... 3 {
            controller.observeCost(
                decodeRowBucket: 2, depth: depth,
                wallTimeNanos: UInt64(10_000_000 + depth * 100_000))
        }
        for _ in 0 ..< 20 {
            controller.observeAcceptance(decodeRowBucket: 2, drafted: 3, accepted: 3)
        }
        #expect(controller.select(plannedDecodeRows: 2, canSpeculate: true).depth == 3)
    }

    /// A fixed depth is held to the width cap (reason `cohort_depth_cap`);
    /// entries clamp to the maximum, an empty table is none, and without a
    /// table nothing changes.
    @Test func widthCapsHoldAFixedDepthAndClampTheirEntries() {
        let fixed = CBv2MTPDepthController(
            maxDepth: 3, fixedDepth: 2, maxDepthByDecodeRows: [3, 3, 1])
        let narrow = fixed.select(plannedDecodeRows: 2, canSpeculate: true)
        #expect(narrow.depth == 2 && narrow.reason == "fixed")
        let wide = fixed.select(plannedDecodeRows: 5, canSpeculate: true)
        #expect(wide.depth == 1 && wide.reason == "cohort_depth_cap" && !wide.isExploration)
        #expect(fixed.select(plannedDecodeRows: 5, canSpeculate: false).depth == 0)
        let clamped = CBv2MTPDepthController(
            maxDepth: 2, fixedDepth: nil, maxDepthByDecodeRows: [9, -1])
        #expect(clamped.maxDepthByDecodeRows == [2, 0])
        let empty = CBv2MTPDepthController(maxDepth: 3, fixedDepth: nil, maxDepthByDecodeRows: [])
        #expect(empty.maxDepthByDecodeRows == nil)
        let none = CBv2MTPDepthController(maxDepth: 3, fixedDepth: 3)
        #expect(none.depthCap(plannedDecodeRows: 8) == nil)
        #expect(none.select(plannedDecodeRows: 8, canSpeculate: true).depth == 3)
    }

    /// The round driver reads the caps from a stateful drafter only (a
    /// stateless drafter has none) and applies them to the scheduler's
    /// speculation ceiling and to every plan decision.
    @Test func driverWidthCapsBoundTheCeilingAndThePlan() throws {
        let model = MTPControllerTestModel()
        let drafter = MTPControllerTestDrafter(target: model)
        #expect(CBv2MTPRoundDriver.maximumDepthByDecodeRows(drafter: drafter, rows: 8) == nil)
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model, drafter: drafter,
                config: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 3, maxSpeculativeBatch: 8,
                    fixedDraftTokens: 3, verificationMode: .automatic,
                    maxAutomaticRectangularTokens: 8)))
        #expect(driver.maximumDepthByDecodeRowsForTesting == nil)
        #expect(driver.speculationDepthCeiling(decodeRows: 2) == 3)
        #expect(driver.previewDecision(plannedDecodeRows: 2, canSpeculate: true).depth == 3)
        driver.maximumDepthByDecodeRowsForTesting = [3, 1]
        #expect(driver.speculationDepthCeiling(decodeRows: 1) == 3)
        #expect(driver.speculationDepthCeiling(decodeRows: 2) == 1)
        #expect(driver.speculationDepthCeiling(decodeRows: 4) == 1)
        #expect(driver.speculationDepthCeiling(decodeRows: 9) == 0)
        let held = driver.previewDecision(plannedDecodeRows: 2, canSpeculate: true)
        #expect(held.depth == 1 && held.reason == "cohort_depth_cap")
        driver.maximumDepthByDecodeRowsForTesting = nil
        #expect(driver.speculationDepthCeiling(decodeRows: 2) == 3)
    }

    @Test func decodeRowsUsePowerOfTwoBuckets() {
        #expect(CBv2MTPDepthController.decodeRowBucket(0) == 0)
        #expect(CBv2MTPDepthController.decodeRowBucket(1) == 1)
        #expect(CBv2MTPDepthController.decodeRowBucket(2) == 2)
        #expect(CBv2MTPDepthController.decodeRowBucket(3) == 4)
        #expect(CBv2MTPDepthController.decodeRowBucket(4) == 4)
        #expect(CBv2MTPDepthController.decodeRowBucket(8) == 8)
    }

    @Test func poorAcceptanceAndSteepCostSelectDepthZero() {
        let controller = CBv2MTPDepthController(maxDepth: 1, fixedDepth: nil)
        controller.observeCost(decodeRowBucket: 1, depth: 0, wallTimeNanos: 30_000_000)
        controller.observeCost(decodeRowBucket: 1, depth: 1, wallTimeNanos: 60_000_000)
        for _ in 0 ..< 20 {
            controller.observeAcceptance(decodeRowBucket: 1, drafted: 1, accepted: 0)
        }

        let decision = controller.select(plannedDecodeRows: 1, canSpeculate: true)
        #expect(decision.depth == 0)
        #expect(decision.reason == "unprofitable")
    }

    @Test func flatCostAndStrongConditionalAcceptanceExploreDeeper() {
        let controller = CBv2MTPDepthController(maxDepth: 7, fixedDepth: nil)
        for depth in 0 ... 4 {
            controller.observeCost(
                decodeRowBucket: 2, depth: depth,
                wallTimeNanos: UInt64(100_000_000 + depth * 1_000_000))
        }
        for _ in 0 ..< 20 {
            controller.observeAcceptance(decodeRowBucket: 2, drafted: 4, accepted: 4)
        }

        let decision = controller.select(plannedDecodeRows: 2, canSpeculate: true)
        #expect(decision.depth >= 4)
    }

    @Test func conditionalAcceptanceOnlyUpdatesReachedPositions() {
        let controller = CBv2MTPDepthController(maxDepth: 7, fixedDepth: nil)
        for _ in 0 ..< 10 {
            controller.observeAcceptance(decodeRowBucket: 1, drafted: 4, accepted: 1)
        }
        _ = controller.select(plannedDecodeRows: 1, canSpeculate: true)
        let snapshot = controller.snapshot()
        #expect(snapshot.conditionalAcceptance.count == 2)
        #expect(snapshot.conditionalAcceptance[0] == 1)
        #expect(snapshot.conditionalAcceptance[1] == 0)
    }

    @Test func bucketLearningIsIsolated() {
        let controller = CBv2MTPDepthController(maxDepth: 7, fixedDepth: nil)
        controller.observeCost(decodeRowBucket: 1, depth: 0, wallTimeNanos: 10)
        controller.observeCost(decodeRowBucket: 1, depth: 1, wallTimeNanos: 12)
        #expect(
            controller.select(plannedDecodeRows: 1, canSpeculate: true).reason != "warmup_baseline")
        #expect(
            controller.select(plannedDecodeRows: 3, canSpeculate: true).reason == "warmup_baseline")
    }

    @Test func oneWallCostOutlierIsClamped() throws {
        let controller = CBv2MTPDepthController(maxDepth: 7, fixedDepth: nil)
        for _ in 0 ..< 20 {
            controller.observeCost(decodeRowBucket: 1, depth: 0, wallTimeNanos: 16_000_000)
        }
        controller.observeCost(decodeRowBucket: 1, depth: 0, wallTimeNanos: 160_000_000)
        _ = controller.select(plannedDecodeRows: 1, canSpeculate: true)
        let input = try #require(
            controller.snapshot().costInputs.first {
                $0.decodeRowBucket == 1 && $0.depth == 0
            })
        // alpha 0.3 * clamp 25% permits at most a 7.5% one-sample move.
        #expect(input.ewmaWallTimeNanos <= 17_200_001)
        #expect(input.samples == 21)
    }

    @Test func previewDoesNotConsumeExplorationCadence() {
        let controller = CBv2MTPDepthController(maxDepth: 7, fixedDepth: nil)
        let first = controller.preview(plannedDecodeRows: 1, canSpeculate: true)
        let second = controller.preview(plannedDecodeRows: 1, canSpeculate: true)
        #expect(first == second)
        #expect(controller.snapshot().decodeRowBucket == 0)
    }

    @Test func chainedDepthZeroElapsedCannotForceFalseSpeculation() throws {
        let driver = try makeDriver(maxDepth: 1)
        let baseline = begin(driver)
        #expect(baseline.reason == "warmup_baseline")
        #expect(driver.requiresNonChainedDepthZeroProbe(baseline))
        record(
            driver, decision: baseline, actualDepth: 0,
            wallTimeNanos: 100, finalizedPlainWork: true)

        let exploration = begin(driver)
        #expect(exploration.depth == 1)
        #expect(exploration.reason == "explore_cost")
        let row = CBv2RequestID(1)
        record(
            driver, decision: exploration, actualDepth: 0,
            wallTimeNanos: 20, seedOnly: true,
            finalizedSeedIDs: [row])
        let verify = begin(driver)
        let seedCost = driver.claimPendingSeedCost(
            decodeRowBucket: 1, finalizedVerifyIDs: [row])
        #expect(seedCost == 20)
        record(
            driver, decision: verify, actualDepth: 1,
            wallTimeNanos: 190, finalizedVerification: true,
            claimedSeedCostNanos: seedCost)

        let targetOnly = begin(driver)
        #expect(targetOnly.depth == 0)
        #expect(targetOnly.reason == "unprofitable")
        record(
            driver, decision: targetOnly, actualDepth: 0,
            wallTimeNanos: 1_000_000_000, chained: true,
            finalizedPlainWork: true)

        let baselineCost = try #require(
            driver.metricsSnapshot().costInputs.first {
                $0.decodeRowBucket == 1 && $0.depth == 0
            })
        #expect(baselineCost.samples == 1)
        #expect(baselineCost.totalWallTimeNanos == 100)
        #expect(begin(driver).depth == 0)
    }

    @Test func exploratorySeedBindsToVerifyAndActiveTransitionWaits() throws {
        let driver = try makeDriver(maxDepth: 1)
        let baseline = begin(driver)
        record(
            driver, decision: baseline, actualDepth: 0,
            wallTimeNanos: 100, finalizedPlainWork: true)

        let exploration = begin(driver)
        let row = CBv2RequestID(7)
        record(
            driver, decision: exploration, actualDepth: 0,
            wallTimeNanos: 30, seedOnly: true,
            finalizedSeedIDs: [row])
        #expect(driver.pendingSeedCostCountForTesting == 1)
        #expect(begin(driver).reason == "explore_cost")

        let verification = driver.controllerDecision
        let seedCost = driver.claimPendingSeedCost(
            decodeRowBucket: 1, finalizedVerifyIDs: [row])
        record(
            driver, decision: verification, actualDepth: 1,
            wallTimeNanos: 20, finalizedVerification: true,
            claimedSeedCostNanos: seedCost)
        let depthOne = try #require(
            driver.metricsSnapshot().costInputs.first {
                $0.decodeRowBucket == 1 && $0.depth == 1
            })
        #expect(depthOne.totalWallTimeNanos == 50)
        #expect(driver.activeDepthForTesting(decodeRowBucket: 1) == 0)

        let transition = begin(driver)
        #expect(transition.depth == 1)
        #expect(!transition.isExploration)
        record(
            driver, decision: transition, actualDepth: 0,
            wallTimeNanos: 1_000, finalizedPlainWork: true)
        #expect(driver.activeDepthForTesting(decodeRowBucket: 1) == 0)

        let retry = begin(driver)
        #expect(retry.depth == 1)
        record(
            driver, decision: retry, actualDepth: 1,
            wallTimeNanos: 50, finalizedVerification: true)
        #expect(driver.activeDepthForTesting(decodeRowBucket: 1) == 1)
    }

    @Test func cancellationAndCarryLossClearPendingSeedCost() throws {
        let driver = try makeDriver(maxDepth: 1)
        let baseline = begin(driver)
        record(
            driver, decision: baseline, actualDepth: 0,
            wallTimeNanos: 100, finalizedPlainWork: true)
        let exploration = begin(driver)
        let cancelled = CBv2RequestID(11)
        record(
            driver, decision: exploration, actualDepth: 0,
            wallTimeNanos: 30, seedOnly: true,
            finalizedSeedIDs: [cancelled])
        #expect(driver.pendingSeedCostCountForTesting == 1)
        driver.requestDidFinish(cancelled)
        #expect(driver.pendingSeedCostCountForTesting == 0)
        #expect(
            driver.claimPendingSeedCost(
                decodeRowBucket: 1, finalizedVerifyIDs: [CBv2RequestID(12)]) == 0)

        let retry = begin(driver)
        let invalidated = CBv2RequestID(13)
        record(
            driver, decision: retry, actualDepth: 0,
            wallTimeNanos: 40, seedOnly: true,
            finalizedSeedIDs: [invalidated])
        driver.invalidateCarry(invalidated)
        #expect(driver.pendingSeedCostCountForTesting == 0)
    }

    @Test func noVerificationDoesNotAdvanceProbeBackoff() throws {
        let driver = try makeDriver(maxDepth: 1)
        let baseline = begin(driver)
        record(
            driver, decision: baseline, actualDepth: 0,
            wallTimeNanos: 100, finalizedPlainWork: true)
        let initialExploration = begin(driver)
        record(
            driver, decision: initialExploration, actualDepth: 1,
            wallTimeNanos: 250, finalizedVerification: true)

        for _ in 0 ..< 7 {
            let targetOnly = begin(driver)
            #expect(targetOnly.depth == 0)
            record(
                driver, decision: targetOnly, actualDepth: 0,
                wallTimeNanos: 1_000_000, chained: true,
                finalizedPlainWork: true)
        }

        let probe = begin(driver)
        #expect(probe.depth == 1)
        #expect(probe.reason == "explore_deeper")
        #expect(driver.probeIntervalForTesting(decodeRowBucket: 1) == 8)
        record(
            driver, decision: probe, actualDepth: 0,
            wallTimeNanos: 1_000, finalizedPlainWork: true)

        let unchanged = begin(driver)
        #expect(unchanged.depth == 1)
        #expect(unchanged.reason == "explore_deeper")
        #expect(driver.probeIntervalForTesting(decodeRowBucket: 1) == 8)
        record(
            driver, decision: unchanged, actualDepth: 1,
            wallTimeNanos: 250, finalizedVerification: true)
        #expect(driver.probeIntervalForTesting(decodeRowBucket: 1) == 16)
    }

    @Test func seedCostLedgerIsDepthAgnosticAndRejectsChangedCohorts() {
        var ledger = CBv2MTPSeedCostLedger()
        let first = CBv2RequestID(21)
        let second = CBv2RequestID(22)
        ledger.record(decodeRowBucket: 2, requestIDs: [first, second], nanos: 77)
        #expect(ledger.take(decodeRowBucket: 1, requestIDs: [first, second]) == 0)
        #expect(ledger.take(decodeRowBucket: 2, requestIDs: [first]) == 0)
        #expect(ledger.count == 0)

        // No selected-depth input exists: the same row bucket/cohort claims
        // the seed cost for whichever depth its next verification uses.
        ledger.record(decodeRowBucket: 2, requestIDs: [first, second], nanos: 88)
        #expect(ledger.take(decodeRowBucket: 2, requestIDs: [first, second]) == 88)
    }

    @Test func marginalPolicyClampsEveryDepthInputToZeroThroughFive() {
        let probabilities = [1.0, 1.0, 1.0, 1.0, 1.0]
        func select(_ offered: Int, remaining: Int = 10, verification: Int = 10) -> Int {
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: offered,
                remainingTokens: remaining,
                verificationLimit: verification,
                acceptanceProbabilities: probabilities,
                previousTargetTopTwoMargin: nil,
                headStepCostRatio: 0)
        }

        for depth in 0 ... 5 {
            #expect(select(depth) == depth)
        }
        #expect(select(99) == 5)
        #expect(select(-1) == 0)
        #expect(select(5, remaining: 1) == 0)
        #expect(select(4, remaining: 2) == 1)
        #expect(select(4, remaining: 99, verification: 2) == 2)
        #expect(select(4, remaining: 99, verification: -1) == 0)
    }

    @Test func marginalPolicyStopsOnEqualityAtEveryNextPosition() {
        let equalityCases: [([Double], Int)] = [
            ([0.5, 1, 1, 1], 0),
            ([1, 2.0 / 3.0, 1, 1], 1),
            ([1, 1, 0.75, 1], 2),
            ([1, 1, 1, 0.8], 3),
        ]
        for (probabilities, expectedDepth) in equalityCases {
            let depth = CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 4,
                remainingTokens: 5,
                verificationLimit: 4,
                acceptanceProbabilities: probabilities,
                previousTargetTopTwoMargin: nil,
                headStepCostRatio: 0.5)
            #expect(depth == expectedDepth)
        }

        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 4,
                remainingTokens: 5,
                verificationLimit: 4,
                acceptanceProbabilities: [1, 1, 1, 1],
                previousTargetTopTwoMargin: nil,
                headStepCostRatio: 0.5) == 4)
    }

    @Test func marginalPolicyWiresMarginDivisorsAndPositionsIntoSelection() {
        let negativeMargin = -2.0
        let firstExponential = exp(negativeMargin / 2.0)
        let firstCap = firstExponential / (1.0 + firstExponential)
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 1,
                remainingTokens: 2,
                verificationLimit: 1,
                acceptanceProbabilities: [1, 1, 1, 1],
                previousTargetTopTwoMargin: negativeMargin,
                headStepCostRatio: firstCap) == 0)

        let positiveMargin = 4.0
        let firstProbability = 1.0 / (1.0 + exp(-positiveMargin / 2.0))
        let secondProbability = 1.0 / (1.0 + exp(-positiveMargin / 3.0))
        let correctReach = firstProbability * secondProbability
        let wrongReach = firstProbability * firstProbability
        let correctBoundary = correctReach / (1.0 + firstProbability - correctReach)
        let wrongBoundary = wrongReach / (1.0 + firstProbability - wrongReach)
        let discriminatingCost = (correctBoundary + wrongBoundary) / 2.0
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 2,
                remainingTokens: 3,
                verificationLimit: 2,
                acceptanceProbabilities: [1, 1, 1, 1],
                previousTargetTopTwoMargin: positiveMargin,
                headStepCostRatio: discriminatingCost) == 1)

        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 3,
                remainingTokens: 4,
                verificationLimit: 3,
                acceptanceProbabilities: [1, 1, 1, 1],
                previousTargetTopTwoMargin: positiveMargin,
                headStepCostRatio: 0.46) == 3)
    }

    @Test func marginalPolicyIgnoresMissingAndNonfiniteMargins() {
        let margins: [Double?] = [nil, .nan, .infinity, -.infinity]
        for margin in margins {
            #expect(
                CBv2MTPMarginalDepthPolicy.selectDepth(
                    offeredDepth: 4,
                    remainingTokens: 5,
                    verificationLimit: 4,
                    acceptanceProbabilities: [0.7, 0.6, 1, 1],
                    previousTargetTopTwoMargin: margin,
                    headStepCostRatio: 0.3) == 4)
        }
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 1,
                remainingTokens: 2,
                verificationLimit: 1,
                acceptanceProbabilities: [.nan],
                previousTargetTopTwoMargin: nil,
                headStepCostRatio: 0) == 0)
    }

    @Test func negativeMarginAndInvalidCostRatioDoNotOverdraft() {
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 4,
                remainingTokens: 5,
                verificationLimit: 4,
                acceptanceProbabilities: [1, 1, 1, 1],
                previousTargetTopTwoMargin: -6,
                headStepCostRatio: 0.18) == 0)

        let withFallback = CBv2MTPMarginalDepthPolicy.selectDepth(
            offeredDepth: 4,
            remainingTokens: 5,
            verificationLimit: 4,
            acceptanceProbabilities: [0.2, 0.2, 0.2, 0.2],
            previousTargetTopTwoMargin: nil,
            headStepCostRatio: .nan)
        let withBootstrap = CBv2MTPMarginalDepthPolicy.selectDepth(
            offeredDepth: 4,
            remainingTokens: 5,
            verificationLimit: 4,
            acceptanceProbabilities: [0.2, 0.2, 0.2, 0.2],
            previousTargetTopTwoMargin: nil,
            headStepCostRatio: CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio)
        #expect(withFallback == withBootstrap)
    }

    @Test func rawCostEstimatorUsesC0CkSlopeAndBootstrap() {
        var estimator = CBv2MTPRawCostEstimator()
        #expect(
            estimator.headStepCostRatio
                == CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio)
        let admittedBaseline = estimator.observe(depth: 0, rawWallTimeNanos: 100)
        #expect(admittedBaseline)
        #expect(
            estimator.headStepCostRatio
                == CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio)
        let ignoredWarmup = estimator.observe(depth: 1, rawWallTimeNanos: 10_000)
        #expect(!ignoredWarmup)
        #expect(estimator.needsSteadyStateProbe(depth: 1))
        #expect(
            estimator.headStepCostRatio
                == CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio)
        let admittedDepthOne = estimator.observe(depth: 1, rawWallTimeNanos: 118)
        #expect(admittedDepthOne)
        #expect(!estimator.needsSteadyStateProbe(depth: 1))
        #expect(abs(estimator.headStepCostRatio - 0.18) < 1e-12)

        var multipleDepths = CBv2MTPRawCostEstimator()
        multipleDepths.observe(depth: 0, rawWallTimeNanos: 100)
        multipleDepths.observe(depth: 1, rawWallTimeNanos: 999)
        multipleDepths.observe(depth: 1, rawWallTimeNanos: 120)
        multipleDepths.observe(depth: 2, rawWallTimeNanos: 999)
        multipleDepths.observe(depth: 2, rawWallTimeNanos: 150)
        #expect(abs(multipleDepths.headStepCostRatio - 0.225) < 1e-12)

        var noMeasuredIncrement = CBv2MTPRawCostEstimator()
        noMeasuredIncrement.observe(depth: 0, rawWallTimeNanos: 100)
        noMeasuredIncrement.observe(depth: 2, rawWallTimeNanos: 999)
        noMeasuredIncrement.observe(depth: 2, rawWallTimeNanos: 80)
        #expect(noMeasuredIncrement.headStepCostRatio == 0)

        var extreme = CBv2MTPRawCostEstimator()
        extreme.observe(depth: 0, rawWallTimeNanos: 1)
        extreme.observe(depth: 1, rawWallTimeNanos: Double.greatestFiniteMagnitude)
        extreme.observe(depth: 1, rawWallTimeNanos: Double.greatestFiniteMagnitude)
        let extremeRatio = extreme.headStepCostRatio
        #expect(extremeRatio > 1)
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 4,
                remainingTokens: 5,
                verificationLimit: 4,
                acceptanceProbabilities: [1, 1, 1, 1],
                previousTargetTopTwoMargin: nil,
                headStepCostRatio: extremeRatio) == 0)
    }

    /// A cohort's chained depth-zero cadence replaces the isolated probe as
    /// the plain-step cost once it has three samples; round costs stay.
    @Test func chainedBaselinePricesThePlainStepOnceEstablished() {
        var estimator = CBv2MTPRawCostEstimator()
        estimator.observe(depth: 0, rawWallTimeNanos: 120)
        estimator.observe(depth: 1, rawWallTimeNanos: 999)
        estimator.observe(depth: 1, rawWallTimeNanos: 180)
        #expect(abs(estimator.headStepCostRatio - 0.5) < 1e-12)
        estimator.observeChainedBaseline(nanos: 100)
        estimator.observeChainedBaseline(nanos: 100)
        #expect(abs(estimator.headStepCostRatio - 0.5) < 1e-12)
        #expect(estimator.chainedBaselineSamples == 2)
        estimator.observeChainedBaseline(nanos: 100)
        #expect(abs(estimator.headStepCostRatio - 0.8) < 1e-12)
        #expect(estimator.costRatios(upTo: 1) == [1.0, 1.8])
        estimator.observeChainedBaseline(nanos: .nan)
        estimator.observeChainedBaseline(nanos: 0)
        #expect(estimator.chainedBaselineSamples == 3)
        // With per-row acceptance 0.75 a depth-one round pays against the
        // isolated probe (1.75 / 1.5) but not against chained steps (1.75 / 1.8).
        let rows = (0 ..< 4).map { _ in
            CBv2MTPMarginalDepthPolicy.BatchRow(
                remainingTokens: 64, acceptanceProbabilities: [0.75, 0.75, 0.75, 0.75],
                previousTargetTopTwoMargin: nil)
        }
        #expect(
            CBv2MTPMarginalDepthPolicy.selectBatchDepthByCost(
                offeredDepth: 1, verificationLimit: 1, rows: rows, fixedTokenRows: 0,
                costRatios: [1.0, 1.5]) == 1)
        #expect(
            CBv2MTPMarginalDepthPolicy.selectBatchDepthByCost(
                offeredDepth: 1, verificationLimit: 1, rows: rows, fixedTokenRows: 0,
                costRatios: estimator.costRatios(upTo: 1)) == 0)
    }

    @Test func rawCostEstimatorCanTreatTheFirstPlainStepAsAWarmup() {
        var estimator = CBv2MTPRawCostEstimator(refreshesColdEstimates: true)
        let cold = estimator.observe(depth: 0, rawWallTimeNanos: 120)
        #expect(!cold)
        // No baseline yet: no steady-state probe, bootstrap slope and curve.
        #expect(!estimator.needsSteadyStateProbe(depth: 1))
        #expect(
            estimator.headStepCostRatio
                == CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio)
        #expect(estimator.sampleCount(depth: 0) == 0)
        let warm = estimator.observe(depth: 0, rawWallTimeNanos: 12)
        #expect(warm)
        #expect(estimator.sampleCount(depth: 0) == 1)
        #expect(estimator.needsSteadyStateProbe(depth: 1))
        let warmup = estimator.observe(depth: 1, rawWallTimeNanos: 900)
        #expect(!warmup)
        let steady = estimator.observe(depth: 1, rawWallTimeNanos: 15)
        #expect(steady)
        #expect(abs(estimator.headStepCostRatio - 0.25) < 1e-12)
        #expect(abs(estimator.costRatios(upTo: 1)[1] - 1.25) < 1e-12)

        var defaultEstimator = CBv2MTPRawCostEstimator()
        let kept = defaultEstimator.observe(depth: 0, rawWallTimeNanos: 120)
        #expect(kept)
        #expect(defaultEstimator.sampleCount(depth: 0) == 1)
        #expect(defaultEstimator.staleProbeDepth(upTo: 4, interval: 0) == nil)
    }

    @Test func refreshingEstimatorSnapsDownAndNamesStaleDepths() {
        var estimator = CBv2MTPRawCostEstimator(refreshesColdEstimates: true)
        estimator.observe(depth: 0, rawWallTimeNanos: 100)
        estimator.observe(depth: 0, rawWallTimeNanos: 10)
        estimator.observe(depth: 1, rawWallTimeNanos: 99)
        estimator.observe(depth: 1, rawWallTimeNanos: 13)
        estimator.observe(depth: 2, rawWallTimeNanos: 99)
        estimator.observe(depth: 2, rawWallTimeNanos: 50)
        // Clamped noise above, an outright replacement below half.
        estimator.observe(depth: 2, rawWallTimeNanos: 60)
        #expect(abs(estimator.costRatios(upTo: 2)[2] - 5.3) < 1e-9)
        estimator.observe(depth: 2, rawWallTimeNanos: 16)
        #expect(abs(estimator.costRatios(upTo: 2)[2] - 1.6) < 1e-9)
        // Ages count isolated samples at any depth since a depth's own last
        // one: depth 1 is four samples old, depth 2 none.
        #expect(estimator.staleProbeDepth(upTo: 4, interval: 5) == nil)
        estimator.observe(depth: 0, rawWallTimeNanos: 10)
        #expect(estimator.staleProbeDepth(upTo: 4, interval: 5) == 1)
        #expect(estimator.staleProbeDepth(upTo: 4, interval: 1) == 1)
        #expect(estimator.staleProbeDepth(upTo: 0, interval: 1) == nil)
        estimator.observe(depth: 1, rawWallTimeNanos: 13)
        #expect(estimator.staleProbeDepth(upTo: 4, interval: 2) == 2)
        #expect(estimator.staleProbeDepth(upTo: 1, interval: 2) == nil)
    }

    /// Warm round costs (Qwen 3.6 35B on an M5 Ultra, ms) are never cold
    /// outliers; a cold depth breaks one of the three warm relations.
    @Test func coldOutliersBreakTheWarmCostRelations() {
        func estimator(_ costs: [(Int, Double)]) -> CBv2MTPRawCostEstimator {
            var estimator = CBv2MTPRawCostEstimator(refreshesColdOutliers: true)
            for (depth, ms) in costs {
                // Each positive depth's first sample is its warm-up.
                if depth > 0 { estimator.observe(depth: depth, rawWallTimeNanos: 999e6) }
                estimator.observe(depth: depth, rawWallTimeNanos: ms * 1e6)
            }
            return estimator
        }
        let warm = estimator([(0, 9.1), (1, 11.7), (2, 13.4), (3, 15.5), (4, 17.5)])
        #expect((1 ... 4).allSatisfy { !warm.isColdOutlier(depth: $0) })
        #expect(!warm.isColdOutlier(depth: 0) && !warm.isColdOutlier(depth: 5))
        // A cohort round at two plain steps is expensive, not an outlier.
        #expect(!estimator([(0, 10), (1, 20)]).isColdOutlier(depth: 1))
        // At least 1.5 times its depth + 1 plain steps.
        let parked = estimator([(0, 9.26), (1, 57.3)])
        #expect(parked.isColdOutlier(depth: 1))
        // At least 1.5 times a shallower round's cost per verified position.
        let deep = estimator([(0, 10.14), (1, 13.69), (3, 58.1)])
        #expect(deep.isColdOutlier(depth: 3) && !deep.isColdOutlier(depth: 1))
        // At least 1.5 times a deeper round's cost.
        let shallow = estimator([(0, 9.1), (1, 21), (2, 13.4)])
        #expect(shallow.isColdOutlier(depth: 1) && !shallow.isColdOutlier(depth: 2))
    }

    @Test func coldOutlierRefreshProbesOnAPlanClockAndBacksOff() {
        var estimator = CBv2MTPRawCostEstimator(refreshesColdOutliers: true)
        estimator.observe(depth: 0, rawWallTimeNanos: 9e6)
        estimator.observe(depth: 1, rawWallTimeNanos: 150e6)
        estimator.observe(depth: 1, rawWallTimeNanos: 90e6)
        #expect(estimator.isColdOutlier(depth: 1))
        // Plans advance the clock without samples (chained plain steps).
        let base = CBv2MTPRawCostEstimator.coldProbeBaseInterval
        for _ in 0 ..< base - 1 { estimator.notePlan() }
        #expect(estimator.coldProbeDepth(upTo: 4) == nil)
        estimator.notePlan()
        #expect(estimator.coldProbeDepth(upTo: 4) == 1)
        #expect(estimator.coldProbeDepth(upTo: 0) == nil)
        // A lower sample replaces an outlier outright; still an outlier, the
        // next re-measurement waits twice as long.
        estimator.notePlan()
        estimator.observe(depth: 1, rawWallTimeNanos: 35e6)
        #expect(estimator.estimateNanos(depth: 1) == 35e6)
        #expect(estimator.isColdOutlier(depth: 1))
        for _ in 0 ..< 2 * base - 1 { estimator.notePlan() }
        #expect(estimator.coldProbeDepth(upTo: 4) == nil)
        estimator.notePlan()
        #expect(estimator.coldProbeDepth(upTo: 4) == 1)
        // The warm sample ends it.
        estimator.notePlan()
        estimator.observe(depth: 1, rawWallTimeNanos: 11.6e6)
        #expect(estimator.estimateNanos(depth: 1) == 11.6e6)
        #expect(!estimator.isColdOutlier(depth: 1))
        for _ in 0 ..< 1000 { estimator.notePlan() }
        #expect(estimator.coldProbeDepth(upTo: 4) == nil)
        // A sample above a warm estimate stays clamped.
        estimator.observe(depth: 1, rawWallTimeNanos: 50e6)
        #expect(abs(estimator.estimateNanos(depth: 1)! - 11.6e6 * 1.075) < 1)

        // Without the refresh: no clock, no probe, a clamped EWMA.
        var plain = CBv2MTPRawCostEstimator()
        plain.observe(depth: 0, rawWallTimeNanos: 9e6)
        plain.observe(depth: 1, rawWallTimeNanos: 150e6)
        plain.observe(depth: 1, rawWallTimeNanos: 90e6)
        for _ in 0 ..< 1000 { plain.notePlan() }
        #expect(plain.coldProbeDepth(upTo: 4) == nil)
        plain.observe(depth: 1, rawWallTimeNanos: 50e6)
        #expect(abs(plain.estimateNanos(depth: 1)! - 90e6 * 0.925) < 1)
    }

    @Test func steadyStateProbeStillRejectsGenuinelyExpensiveHeads() {
        var estimator = CBv2MTPRawCostEstimator()
        #expect(!estimator.needsSteadyStateProbe(depth: 1))
        estimator.observe(depth: 0, rawWallTimeNanos: 100)
        #expect(estimator.needsSteadyStateProbe(depth: 1))
        estimator.observe(depth: 1, rawWallTimeNanos: 1, chained: true)
        #expect(estimator.needsSteadyStateProbe(depth: 1))
        estimator.observe(depth: 1, rawWallTimeNanos: 10_000)
        #expect(estimator.needsSteadyStateProbe(depth: 1))
        estimator.observe(depth: 1, rawWallTimeNanos: 500)
        #expect(!estimator.needsSteadyStateProbe(depth: 1))
        #expect(abs(estimator.headStepCostRatio - 4.0) < 1e-12)
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: 4,
                remainingTokens: 5,
                verificationLimit: 4,
                acceptanceProbabilities: [1, 1, 1, 1],
                previousTargetTopTwoMargin: nil,
                headStepCostRatio: estimator.headStepCostRatio) == 0)
    }

    @Test func costConfirmationProbeIsBoundedByOrdinaryCapacity() {
        #expect(
            CBv2MTPMarginalDepthPolicy.boundedProbeDepth(
                offeredDepth: 4, remainingTokens: 5, verificationLimit: 4) == 1)
        #expect(
            CBv2MTPMarginalDepthPolicy.boundedProbeDepth(
                offeredDepth: 0, remainingTokens: 5, verificationLimit: 4) == 0)
        #expect(
            CBv2MTPMarginalDepthPolicy.boundedProbeDepth(
                offeredDepth: 4, remainingTokens: 1, verificationLimit: 4) == 0)
        #expect(
            CBv2MTPMarginalDepthPolicy.boundedProbeDepth(
                offeredDepth: 4, remainingTokens: 5, verificationLimit: 0) == 0)
    }

    @Test func rawCostEstimatorRejectsInvalidAndChainedIntervals() {
        var estimator = CBv2MTPRawCostEstimator()
        let rejectedZero = estimator.observe(depth: 0, rawWallTimeNanos: 0)
        let rejectedNegative = estimator.observe(depth: 0, rawWallTimeNanos: -1)
        let rejectedNaN = estimator.observe(depth: 0, rawWallTimeNanos: .nan)
        let rejectedInfinity = estimator.observe(depth: 0, rawWallTimeNanos: .infinity)
        let rejectedDepth = estimator.observe(depth: 5, rawWallTimeNanos: 100)
        let rejectedChained = estimator.observe(
            depth: 0, rawWallTimeNanos: 100, chained: true)
        #expect(!rejectedZero)
        #expect(!rejectedNegative)
        #expect(!rejectedNaN)
        #expect(!rejectedInfinity)
        #expect(!rejectedDepth)
        #expect(!rejectedChained)
        #expect(estimator.sampleCount(depth: 0) == 0)
        #expect(
            estimator.headStepCostRatio
                == CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio)
    }

    @Test func rawCostSlopeExcludesSeedAttributionAndClampsOutliers() {
        var estimator = CBv2MTPRawCostEstimator()
        estimator.observe(depth: 0, rawWallTimeNanos: 100)
        // The raw depth-one interval is 118. A separately attributed seed cost
        // of 50 has no parameter here and must not turn h from 0.18 into 0.68.
        estimator.observe(depth: 1, rawWallTimeNanos: 999)
        estimator.observe(depth: 1, rawWallTimeNanos: 118)
        #expect(abs(estimator.headStepCostRatio - 0.18) < 1e-12)

        var clamped = CBv2MTPRawCostEstimator()
        clamped.observe(depth: 0, rawWallTimeNanos: 100)
        clamped.observe(depth: 1, rawWallTimeNanos: 999)
        clamped.observe(depth: 1, rawWallTimeNanos: 100)
        clamped.observe(depth: 1, rawWallTimeNanos: 1_000)
        #expect(abs(clamped.headStepCostRatio - 0.075) < 1e-12)
    }

    @Test func rawCostCurveInterpolatesExtrapolatesAndCapsThePlainStep() {
        let empty = CBv2MTPRawCostEstimator()
        #expect(
            empty.costRatios(upTo: 2)
                == [
                    1, 1 + CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio,
                    1 + 2 * CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio,
                ])

        var curve = CBv2MTPRawCostEstimator()
        curve.observe(depth: 0, rawWallTimeNanos: 100)
        curve.observe(depth: 1, rawWallTimeNanos: 999)  // first sample: warm-up
        curve.observe(depth: 1, rawWallTimeNanos: 140)
        curve.observe(depth: 1, rawWallTimeNanos: 140)
        curve.observe(depth: 3, rawWallTimeNanos: 999)
        curve.observe(depth: 3, rawWallTimeNanos: 170)
        let ratios = curve.costRatios(upTo: 4)
        #expect(ratios.count == 5)
        #expect(ratios[0] == 1)
        #expect(abs(ratios[1] - 1.4) < 1e-12)
        #expect(abs(ratios[2] - 1.55) < 1e-12)  // between depths 1 and 3
        #expect(abs(ratios[3] - 1.7) < 1e-12)
        #expect(abs(ratios[4] - 1.85) < 1e-12)  // the last measured slope

        // A lone slow plain-step sample cannot cost more than a round measured twice.
        var slowPlain = CBv2MTPRawCostEstimator()
        slowPlain.observe(depth: 0, rawWallTimeNanos: 200)
        slowPlain.observe(depth: 1, rawWallTimeNanos: 999)
        slowPlain.observe(depth: 1, rawWallTimeNanos: 120)
        slowPlain.observe(depth: 1, rawWallTimeNanos: 120)
        #expect(slowPlain.costRatios(upTo: 1) == [1, 1])
    }

    @Test func costCurveSelectionTakesTheBestTokensPerCost() {
        // Flattening costs: deeper drafts keep paying at 90 % acceptance.
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepthByCost(
                offeredDepth: 4, remainingTokens: 10, verificationLimit: 7,
                acceptanceProbabilities: [0.9, 0.9, 0.9, 0.9], previousTargetTopTwoMargin: nil,
                costRatios: [1, 1.4, 1.5, 1.6, 1.7]) == 4)
        // Steep costs at 50 %: no draft pays for itself.
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepthByCost(
                offeredDepth: 4, remainingTokens: 10, verificationLimit: 7,
                acceptanceProbabilities: [0.5, 0.5, 0.5, 0.5], previousTargetTopTwoMargin: nil,
                costRatios: [1, 2, 3, 4, 5]) == 0)
        // Every ordinary limit still bounds the depth.
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepthByCost(
                offeredDepth: 4, remainingTokens: 3, verificationLimit: 7,
                acceptanceProbabilities: [0.9, 0.9, 0.9, 0.9], previousTargetTopTwoMargin: nil,
                costRatios: [1, 1.4, 1.5, 1.6, 1.7]) == 2)
        #expect(
            CBv2MTPMarginalDepthPolicy.selectDepthByCost(
                offeredDepth: 4, remainingTokens: 10, verificationLimit: 0,
                acceptanceProbabilities: [0.9, 0.9, 0.9, 0.9], previousTargetTopTwoMargin: nil,
                costRatios: [1, 1.4, 1.5, 1.6, 1.7]) == 0)
    }

    @Test func requestAcceptanceUpdatesOnlyObservedPositions() {
        var state = CBv2MTPRequestAcceptanceState()
        let initial = state.probabilities
        #expect(initial.count == 7)
        for position in 0 ..< initial.count {
            #expect(abs(initial[position] - 0.85 * pow(0.98, Double(position))) < 1e-12)
        }

        state.observe(draftedDepth: 4, acceptedDepth: 2, rejectionObserved: true)
        #expect(abs(state.probabilities[0] - (initial[0] + 0.15 * (1 - initial[0]))) < 1e-12)
        #expect(abs(state.probabilities[1] - (initial[1] + 0.15 * (1 - initial[1]))) < 1e-12)
        #expect(abs(state.probabilities[2] - (initial[2] + 0.15 * (0 - initial[2]))) < 1e-12)
        #expect(state.probabilities[3] == initial[3])
        #expect(state.probabilities[4] == initial[4])
    }

    @Test func truncationDoesNotRecordARejection() {
        var state = CBv2MTPRequestAcceptanceState()
        let initial = state.probabilities
        state.observe(
            draftedDepth: 4,
            acceptedDepth: 2,
            rejectionObserved: false,
            endedByTruncation: true)

        #expect(state.probabilities[0] > initial[0])
        #expect(state.probabilities[1] > initial[1])
        #expect(state.probabilities[2] == initial[2])
        #expect(state.probabilities[3] == initial[3])
        #expect(state.probabilities[4] == initial[4])
    }

    @Test func fullAcceptanceTransfersOnlyBoundedNontruncatedOptimism() {
        var recovering = CBv2MTPRequestAcceptanceState()
        for _ in 0 ..< 12 {
            recovering.observe(
                draftedDepth: 3, acceptedDepth: 2, rejectionObserved: true)
        }
        let depressedNextPosition = recovering.probabilities[2]
        for _ in 0 ..< 12 {
            recovering.observe(
                draftedDepth: 2, acceptedDepth: 2, rejectionObserved: false)
        }
        #expect(recovering.probabilities[2] > depressedNextPosition)
        #expect(recovering.probabilities[2] <= 0.95)

        var partial = CBv2MTPRequestAcceptanceState()
        let partialNextPosition = partial.probabilities[2]
        partial.observe(draftedDepth: 2, acceptedDepth: 1, rejectionObserved: true)
        #expect(partial.probabilities[2] == partialNextPosition)

        var truncated = CBv2MTPRequestAcceptanceState()
        let truncatedNextPosition = truncated.probabilities[2]
        truncated.observe(
            draftedDepth: 2,
            acceptedDepth: 2,
            rejectionObserved: false,
            endedByTruncation: true)
        #expect(truncated.probabilities[2] == truncatedNextPosition)
    }

    /// A drafter's `fullAcceptanceOptimismLimit` stops the transfer at that
    /// position; without a limit (every drafter but Qwen4 MoE) a fully
    /// accepted round still raises every next position, the third included.
    @Test func fullAcceptanceOptimismStopsAtTheDrafterLimit() {
        var limited = CBv2MTPRequestAcceptanceState()
        var unlimited = CBv2MTPRequestAcceptanceState()
        let initial = limited.probabilities
        for _ in 0 ..< 4 {
            limited.observe(
                draftedDepth: 2, acceptedDepth: 2, rejectionObserved: false, optimismLimit: 2)
            unlimited.observe(draftedDepth: 2, acceptedDepth: 2, rejectionObserved: false)
        }
        #expect(limited.probabilities[2] == initial[2])
        #expect(unlimited.probabilities[2] > initial[2])
        #expect(limited.probabilities[0] == unlimited.probabilities[0])
        #expect(limited.probabilities[1] == unlimited.probabilities[1])
        // Below the limit the optimism still applies: a one-draft round lends
        // the second position the same step with or without the limit.
        var one = CBv2MTPRequestAcceptanceState()
        var oneUnlimited = CBv2MTPRequestAcceptanceState()
        one.observe(draftedDepth: 1, acceptedDepth: 1, rejectionObserved: false, optimismLimit: 2)
        oneUnlimited.observe(draftedDepth: 1, acceptedDepth: 1, rejectionObserved: false)
        #expect(one == oneUnlimited)
        #expect(one.probabilities[1] > initial[1])
        // The third position still learns from its own outcomes.
        limited.observe(
            draftedDepth: 3, acceptedDepth: 3, rejectionObserved: false, optimismLimit: 2)
        #expect(limited.probabilities[2] > initial[2])
        // The protocol default keeps every other drafter unlimited.
        #expect(
            MTPControllerTestDrafter(target: MTPControllerTestModel()).fullAcceptanceOptimismLimit
                == nil)
    }

    @Test func acceptanceStateHasPerRequestValueIsolation() {
        var firstRequest = CBv2MTPRequestAcceptanceState()
        let secondRequest = firstRequest
        let secondInitial = secondRequest.probabilities

        firstRequest.observe(draftedDepth: 4, acceptedDepth: 0, rejectionObserved: true)
        #expect(firstRequest.probabilities[0] != secondRequest.probabilities[0])
        #expect(secondRequest.probabilities == secondInitial)
    }

    /// Executed-depth recording: a planned depth the width gate could not
    /// execute is remembered for that bucket, so adaptive exploration and
    /// probes stay at the depths that fit instead of repeating an unexecutable
    /// depth; with the opt-in off the controller keeps its existing behavior.
    @Test func narrowedPlannedDepthIsSkippedOnlyWithExecutedDepthRecording() {
        func exploreAfterNarrowed2to1(_ recorded: Bool) -> [CBv2MTPDepthDecision] {
            let controller = CBv2MTPDepthController(
                maxDepth: 3, fixedDepth: nil, maxDepthByDecodeRows: [2],
                recordsExecutedDraftDepth: recorded)
            _ = controller.select(plannedDecodeRows: 1, canSpeculate: true)
            controller.observeCost(decodeRowBucket: 1, depth: 0, wallTimeNanos: 30_000_000)
            controller.observeCost(decodeRowBucket: 1, depth: 1, wallTimeNanos: 9_000_000)
            for _ in 0 ..< 20 {
                controller.observeAcceptance(decodeRowBucket: 1, drafted: 3, accepted: 3)
            }
            let planned = controller.select(plannedDecodeRows: 1, canSpeculate: true)
            #expect(planned.depth == 2 && planned.reason == "explore_cost")
            controller.noteNarrowedExecution(
                decodeRowBucket: 1, plannedDepth: planned.depth, actualDepth: 1)
            return (0 ..< 200).map { _ in
                controller.select(plannedDecodeRows: 1, canSpeculate: true)
            }
        }
        let recorded = exploreAfterNarrowed2to1(true)
        #expect(recorded.allSatisfy { $0.depth <= 1 })
        #expect(recorded.contains { $0.depth == 1 })
        let legacy = exploreAfterNarrowed2to1(false)
        #expect(legacy.allSatisfy { $0.depth == 2 && $0.reason == "explore_cost" })
    }

    /// A width-gate-narrowed round measures the depth it executed only when the
    /// drafter opts into executed-depth recording; the rewritten decision is
    /// sampled at that depth, and the unmodified path keeps rejecting the
    /// mismatched round (no cost sample).
    @Test func narrowedMeasurementRecordsExecutedDepthOnlyWhenDrafterOptsIn() throws {
        let model = MTPControllerTestModel()
        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
            fixedDraftTokens: 2, verificationMode: .rectangular)
        let opted = MTPControllerTestStatefulDrafter(target: model, recordsExecuted: true)
        let driver = try #require(
            CBv2MTPRoundDriver.build(model: model, drafter: opted, config: config))
        #expect(driver.recordsExecutedDraftDepth)
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        let planned = driver.planDecision
        #expect(planned.depth == 2)
        let rewritten = driver.decisionRecordingExecutedDepth(
            planned: planned, actualDepth: 1, seedOnly: false)
        #expect(rewritten.depth == 1 && rewritten.reason == planned.reason)
        #expect(!rewritten.isExploration)
        #expect(driver.metricsSnapshot().selectedDepth == 1)
        #expect(driver.metricsSnapshot().depthSelections[1] == 1)
        #expect(driver.metricsSnapshot().depthSelections[2] == nil)
        driver.recordStepCost(
            CBv2MTPStepMeasurement(
                decision: rewritten, actualDepth: 1, costEligible: true,
                chained: false, seedOnly: false),
            wallTimeNanos: 9_000_000, finalizedPlainWork: false,
            finalizedSeedIDs: [], finalizedVerification: true, claimedSeedCostNanos: 0)
        let sampled = driver.metricsSnapshot().costInputs.first { $0.depth == 1 }
        #expect(sampled?.samples == 1)

        let legacyDrafter = MTPControllerTestStatefulDrafter(
            target: model, recordsExecuted: false)
        let legacy = try #require(
            CBv2MTPRoundDriver.build(model: model, drafter: legacyDrafter, config: config))
        #expect(!legacy.recordsExecutedDraftDepth)
        legacy.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        let legacyPlanned = legacy.planDecision
        let unchanged = legacy.decisionRecordingExecutedDepth(
            planned: legacyPlanned, actualDepth: 1, seedOnly: false)
        #expect(unchanged == legacyPlanned)
        #expect(legacy.metricsSnapshot().selectedDepth == 2)
        legacy.recordStepCost(
            CBv2MTPStepMeasurement(
                decision: unchanged, actualDepth: 1, costEligible: true,
                chained: false, seedOnly: false),
            wallTimeNanos: 9_000_000, finalizedPlainWork: false,
            finalizedSeedIDs: [], finalizedVerification: true, claimedSeedCostNanos: 0)
        #expect(legacy.metricsSnapshot().costInputs.isEmpty)
    }

    /// Policy OFF must keep the parent marginal offer width (`config.maxDraftTokens`)
    /// even when cohort width caps are configured: the width cap trims the
    /// marginal offer only when the drafter records executed draft depth
    /// (policy ON). A two-row plan is driven past warmup and exploration with a
    /// cap of one; OFF offers three, ON offers one.
    @Test func policyOffMarginalOfferKeepsParentWidthUnderCohortCaps() throws {
        func offered(recordsExecuted: Bool) throws -> CBv2MTPDepthDecision {
            let model = MTPControllerTestModel()
            let drafter = MTPControllerTestStatefulDrafter(
                target: model, recordsExecuted: recordsExecuted)
            let config = CBv2MTPConfig(
                enabled: true, maxDraftTokens: 3, maxSpeculativeBatch: 4,
                fixedDraftTokens: nil, verificationMode: .automatic,
                maxAutomaticRectangularTokens: 8)
            let driver = try #require(
                CBv2MTPRoundDriver.build(model: model, drafter: drafter, config: config))
            driver.maximumDepthByDecodeRowsForTesting = [3, 1]
            driver.beginPlan(plannedDecodeRows: 2, canSpeculate: true)
            let baseline = driver.controllerDecision
            #expect(baseline.depth == 0 && baseline.reason == "warmup_baseline")
            record(
                driver, decision: baseline, actualDepth: 0,
                wallTimeNanos: 10_000_000, finalizedPlainWork: true)
            // The raw cost estimator ignores a positive depth's first sample,
            // so the exploration is recorded twice before the controller
            // advances to a non-exploration plan.
            for _ in 0 ..< 2 {
                driver.beginPlan(plannedDecodeRows: 2, canSpeculate: true)
                let exploration = driver.controllerDecision
                #expect(exploration.depth == 1 && exploration.reason == "explore_cost")
                record(
                    driver, decision: exploration, actualDepth: 1,
                    wallTimeNanos: 12_000_000, finalizedVerification: true)
            }
            driver.beginPlan(plannedDecodeRows: 2, canSpeculate: true)
            #expect(!driver.controllerDecision.isExploration)
            return driver.planDecision
        }
        let off = try offered(recordsExecuted: false)
        #expect(off.depth == 3 && off.reason == "marginal_offer")
        let on = try offered(recordsExecuted: true)
        #expect(on.depth == 1 && on.reason == "marginal_offer")
    }

    private func makeDriver(maxDepth: Int) throws -> CBv2MTPRoundDriver {
        let model = MTPControllerTestModel()
        return try #require(
            CBv2MTPRoundDriver.build(
                model: model,
                drafter: MTPControllerTestDrafter(target: model),
                config: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: maxDepth,
                    maxSpeculativeBatch: 1, fixedDraftTokens: nil)))
    }

    private func begin(_ driver: CBv2MTPRoundDriver) -> CBv2MTPDepthDecision {
        driver.beginPlan(plannedDecodeRows: 1, canSpeculate: true)
        return driver.controllerDecision
    }

    private func record(
        _ driver: CBv2MTPRoundDriver,
        decision: CBv2MTPDepthDecision,
        actualDepth: Int,
        wallTimeNanos: UInt64,
        costEligible: Bool = true,
        chained: Bool = false,
        seedOnly: Bool = false,
        finalizedPlainWork: Bool = false,
        finalizedSeedIDs: Set<CBv2RequestID> = [],
        finalizedVerification: Bool = false,
        claimedSeedCostNanos: UInt64 = 0
    ) {
        driver.recordStepCost(
            CBv2MTPStepMeasurement(
                decision: decision, actualDepth: actualDepth,
                costEligible: costEligible, chained: chained,
                seedOnly: seedOnly),
            wallTimeNanos: wallTimeNanos,
            finalizedPlainWork: finalizedPlainWork,
            finalizedSeedIDs: finalizedSeedIDs,
            finalizedVerification: finalizedVerification,
            claimedSeedCostNanos: claimedSeedCostNanos)
    }

    /// `DARKBLOOM_CBV2_MTP_WIDTH_LEARNING`: exact planned decode rows key
    /// controller state, so widths 3 and 4 (one power-of-two bucket) keep
    /// separate cost and acceptance curves.
    @Test func exactWidthLearningKeepsWidthsInOneBucketSeparate() {
        let controller = CBv2MTPDepthController(
            maxDepth: 1, fixedDepth: nil, exactWidthKeys: true)
        #expect(controller.rowKey(0) == 0)
        #expect(controller.rowKey(3) == 3)
        #expect(controller.rowKey(4) == 4)
        controller.observeCost(
            decodeRowBucket: controller.rowKey(3), depth: 0, wallTimeNanos: 10_000_000)
        controller.observeCost(
            decodeRowBucket: controller.rowKey(3), depth: 1, wallTimeNanos: 12_000_000)
        controller.observeCost(
            decodeRowBucket: controller.rowKey(4), depth: 0, wallTimeNanos: 10_000_000)
        controller.observeCost(
            decodeRowBucket: controller.rowKey(4), depth: 1, wallTimeNanos: 60_000_000)
        for _ in 0 ..< 20 {
            controller.observeAcceptance(decodeRowBucket: 3, drafted: 1, accepted: 1)
            controller.observeAcceptance(decodeRowBucket: 4, drafted: 1, accepted: 1)
        }
        let three = controller.select(plannedDecodeRows: 3, canSpeculate: true)
        #expect(three.depth == 1 && three.decodeRowBucket == 3)
        let four = controller.select(plannedDecodeRows: 4, canSpeculate: true)
        #expect(four.depth == 0 && four.decodeRowBucket == 4)
        // Default off: both widths share bucket 4 exactly as before.
        let bucket = CBv2MTPDepthController(maxDepth: 1, fixedDepth: nil)
        #expect(bucket.rowKey(3) == 4 && bucket.rowKey(4) == 4)
    }

    @Test func driverExactWidthLearningKeysPlansByDecodeRows() throws {
        let model = MTPControllerTestModel()
        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 1, maxSpeculativeBatch: 4,
            fixedDraftTokens: nil)
        let exact = try #require(
            CBv2MTPRoundDriver.build(
                model: model,
                drafter: MTPControllerTestDrafter(target: model),
                config: config, exactWidthDepthLearning: true))
        #expect(
            exact.previewDecision(plannedDecodeRows: 3, canSpeculate: true).decodeRowBucket == 3)
        #expect(
            exact.previewDecision(plannedDecodeRows: 4, canSpeculate: true).decodeRowBucket == 4)
        let bucket = try #require(
            CBv2MTPRoundDriver.build(
                model: model,
                drafter: MTPControllerTestDrafter(target: model),
                config: config, exactWidthDepthLearning: false))
        #expect(
            bucket.previewDecision(plannedDecodeRows: 3, canSpeculate: true).decodeRowBucket == 4)
        #expect(
            bucket.previewDecision(plannedDecodeRows: 4, canSpeculate: true).decodeRowBucket == 4)
    }

    /// `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS`: only stateless drafters that opt
    /// into early submission get deeper steps submitted; step zero is
    /// unchanged and the switch off leaves every deeper step on the parent
    /// path.
    @Test func statelessDraftStepSubmissionHonorsEveryStepSwitch() throws {
        let driver = try makeDriver(maxDepth: 2)
        driver.earlyDraftStepsEnabled = false
        #expect(driver.submitsStatelessDraftStepEarly(0, supportsEarlyDraftSubmission: true))
        #expect(!driver.submitsStatelessDraftStepEarly(1, supportsEarlyDraftSubmission: true))
        #expect(!driver.submitsStatelessDraftStepEarly(0, supportsEarlyDraftSubmission: false))
        driver.earlyDraftStepsEnabled = true
        #expect(driver.submitsStatelessDraftStepEarly(0, supportsEarlyDraftSubmission: true))
        #expect(driver.submitsStatelessDraftStepEarly(1, supportsEarlyDraftSubmission: true))
        #expect(driver.submitsStatelessDraftStepEarly(7, supportsEarlyDraftSubmission: true))
        #expect(!driver.submitsStatelessDraftStepEarly(3, supportsEarlyDraftSubmission: false))
    }

    @Test func defaultOffMTPEnvFlagsAcceptOnlyExactOnValues() {
        for key in [
            "DARKBLOOM_CBV2_MTP_EARLY_DRAFTS", "DARKBLOOM_CBV2_MTP_WIDTH_LEARNING",
        ] {
            #expect(!CBv2MTPRoundDriver.envFlag(key, environment: [:]))
            for off in ["", "0", "false", "no", "off", "2", "truee"] {
                #expect(!CBv2MTPRoundDriver.envFlag(key, environment: [key: off]))
            }
            for on in ["1", "true", "TRUE", " yes ", "On"] {
                #expect(CBv2MTPRoundDriver.envFlag(key, environment: [key: on]))
            }
        }
    }

    @Test func driverExactWidthLearningKeepsWidthCostStatesSeparate() throws {
        let model = MTPControllerTestModel()
        let driver = try #require(
            CBv2MTPRoundDriver.build(
                model: model,
                drafter: MTPControllerTestDrafter(target: model),
                config: CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 1, maxSpeculativeBatch: 4,
                    fixedDraftTokens: nil),
                exactWidthDepthLearning: true))
        for (rows, nanos) in [(3, UInt64(10_000_000)), (4, UInt64(30_000_000))] {
            let decision = CBv2MTPDepthDecision(
                depth: 0, decodeRowBucket: rows, reason: "warmup_baseline",
                isExploration: true)
            driver.recordStepCost(
                CBv2MTPStepMeasurement(
                    decision: decision, actualDepth: 0, costEligible: true,
                    chained: false, seedOnly: false),
                wallTimeNanos: nanos, finalizedPlainWork: true, finalizedSeedIDs: [],
                finalizedVerification: false, claimedSeedCostNanos: 0)
        }
        let inputs = driver.metricsSnapshot().costInputs
        #expect(
            inputs.contains {
                $0.decodeRowBucket == 3 && $0.depth == 0 && $0.samples == 1
                    && $0.ewmaWallTimeNanos == 10_000_000
            })
        #expect(
            inputs.contains {
                $0.decodeRowBucket == 4 && $0.depth == 0 && $0.samples == 1
                    && $0.ewmaWallTimeNanos == 30_000_000
            })
    }
}

private final class MTPControllerTestPrepared: CBv2MTPPreparedCapture {}

private final class MTPControllerTestDrafter: CBv2MTPDrafter {
    let mtpTargetIdentity: ObjectIdentifier?
    let supportsTargetPrefixAcceptance: Bool

    init(target: MTPControllerTestModel, targetPrefixAcceptance: Bool = false) {
        self.mtpTargetIdentity = ObjectIdentifier(target)
        self.supportsTargetPrefixAcceptance = targetPrefixAcceptance
    }

    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        MTPControllerTestPrepared()
    }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        (tokens, hidden)
    }
}

private final class MTPControllerTestStatefulDrafter: CBv2MTPRequestStatefulDrafter {
    final class Capture: CBv2MTPPreparedCapture {}
    final class State: CBv2MTPRequestState {
        var committedInputCount: Int { 0 }
        var stagedInputCount: Int { 0 }
    }
    let target: MTPControllerTestModel
    let recordsExecuted: Bool
    init(target: MTPControllerTestModel, recordsExecuted: Bool) {
        self.target = target
        self.recordsExecuted = recordsExecuted
    }
    var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(target) }
    var recordsExecutedDraftDepth: Bool { recordsExecuted }
    func makeRequestState() -> any CBv2MTPRequestState { State() }
    func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState
    ) {}
    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Capture() }
    func draftStep(tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture)
        -> (tokens: MLXArray, hidden: MLXArray)
    {
        (tokens, hidden)
    }
    func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        (tokens, hidden)
    }
    func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] { [] }
    func finalizeRound(
        requestState: any CBv2MTPRequestState, confirmedInputTokens: Int,
        committedDraftTokens: MLXArray, committedTargetHidden: MLXArray
    ) {}
    func discardRound(requestState: any CBv2MTPRequestState) {}
    func releaseRequestState(_ requestState: any CBv2MTPRequestState) {}
}

private final class MTPControllerTestModel: CBv2MTPSteppableModel, CBv2MTPPolicyTopTwoProviding {
    let mtpCaptureLayers: CBv2MTPCaptureLayers? = .init(full: 0, sliding: 0)
    // The stateful test drafter needs a target that serves request-stateful MTP.
    var supportsRequestStatefulMTP: Bool { true }
    var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(self) }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        fatalError("controller tests do not execute model graphs")
    }

    func cbv2MTPTopTwo(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray) {
        fatalError("controller tests do not execute model graphs")
    }

    func forwardWithHidden(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache]
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        fatalError("controller tests do not execute model graphs")
    }
}
