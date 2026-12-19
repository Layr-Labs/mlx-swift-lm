import MLX
import XCTest

@testable import MLXLMCommon

final class CBv2DemandedShortCheckpointRangeTests: XCTestCase {
    private func config() -> CBv2SchedulerConfig {
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: 2_048,
            prefillChunkSize: 512, soloPrefillStripeTokens: 4_096,
            maxConcurrentPartialPrefills: 1, enablePrefixCache: true)
        config.demandedShortCheckpointMinimumTokens = 1_024
        return config
    }

    private func chunk(
        _ config: CBv2SchedulerConfig, prompt: Int = 2_800, hint: Int? = 2_311,
        computed: Int = 0, proposed: Int = 2_800, stripe: Int? = 4_096,
        reused: Bool = false, scoped: Bool = true, media: Bool = false
    ) -> Int {
        config.demandedShortCheckpointChunk(
            promptTokens: prompt, hintTokens: hint, computedTokens: computed,
            proposed: proposed, armedSoloStripeTokens: stripe, hasPrefixReuse: reused,
            requestAllowsCheckpoint: scoped && !media)
    }

    func testOneDemandedAlignedInteriorBoundaryAndUnchangedTail() {
        XCTAssertEqual(chunk(config()), 2_304)
        XCTAssertEqual(chunk(config(), hint: 1_400), 1_280)
        XCTAssertEqual(chunk(config(), hint: Int.max), 2_560)
        XCTAssertEqual(chunk(config(), computed: 2_304, proposed: 496), 496)
        XCTAssertEqual(chunk(config(), proposed: 512), 512)
        XCTAssertEqual(chunk(config(), computed: 1_024, proposed: 1_776), 1_280)
    }

    func testNovelUnsupportedMediaAdopterAndLongRequestsKeepExistingGeometry() {
        var disabled = config()
        disabled.demandedShortCheckpointMinimumTokens = nil
        XCTAssertEqual(chunk(disabled), 2_800)
        disabled = config()
        disabled.enablePrefixCache = false
        XCTAssertEqual(chunk(disabled), 2_800)
        for hint in [nil, 0, 1_023] as [Int?] {
            XCTAssertEqual(chunk(config(), hint: hint), 2_800)
        }
        XCTAssertEqual(chunk(config(), stripe: nil), 2_800)
        XCTAssertEqual(chunk(config(), reused: true), 2_800)
        XCTAssertEqual(chunk(config(), scoped: false), 2_800)
        XCTAssertEqual(chunk(config(), media: true), 2_800)
        XCTAssertEqual(chunk(config(), prompt: 4_096, proposed: 4_096), 4_096)
        XCTAssertEqual(chunk(config(), prompt: 900, hint: 2_000, proposed: 900), 900)
    }

    func testSchedulerAndDeadlineProjectionChargeTheSameExtraStepWithoutRaisingTheCap() throws {
        let scheduler = SchedulerV2(config: config())
        let request = CBv2Request(
            id: .init(7_001), promptTokens: Array(repeating: 1, count: 2_800),
            maxTokens: 1, cacheSalt: "tenant-fixture", prefixCheckpointTargetTokens: 2_311)
        let record = try scheduler.enqueue(request)
        guard case .bounded(let work, _) = scheduler.firstTokenWorkProjection(for: request.id)
        else {
            return XCTFail("short demand projection must be bounded")
        }
        XCTAssertEqual(work.prefillTokens, 2_800)
        XCTAssertEqual(work.scheduledSteps, 2)
        let first = scheduler.plan()
        XCTAssertEqual(first.assignments.map(\.numTokens), [2_304])
        XCTAssertEqual(record.plannedPrefillChunkSize, 4_096)
        let second = scheduler.plan()
        XCTAssertEqual(second.assignments.map(\.numTokens), [496])
        XCTAssertEqual(record.plannedPrefillChunkSize, 4_096)
        XCTAssertEqual(record.numComputedTokens, 2_800)
    }

    func testNovelColdProjectionAndScheduleRemainOneStep() throws {
        let scheduler = SchedulerV2(config: config())
        let request = CBv2Request(
            id: .init(7_002), promptTokens: Array(repeating: 1, count: 2_800),
            maxTokens: 1, cacheSalt: "tenant-fixture", prefixCheckpointTargetTokens: 0)
        try scheduler.enqueue(request)
        guard case .bounded(let work, _) = scheduler.firstTokenWorkProjection(for: request.id)
        else {
            return XCTFail("novel projection must be bounded")
        }
        XCTAssertEqual(work.scheduledSteps, 1)
        XCTAssertEqual(scheduler.plan().assignments.map(\.numTokens), [2_800])
    }

    func testDisabledCacheAndPositionOnlyInputsKeepOrdinaryScheduleAndProjection() throws {
        for positionOnly in [false, true] {
            let scheduler = SchedulerV2(config: config())
            let positions =
                positionOnly
                ? CBv2PositionState(
                    promptPositionIds: MLXArray.zeros([3, 1, 2_800], dtype: .int32, stream: .cpu),
                    decodeDeltas: [0]) : nil
            let request = CBv2Request(
                id: .init(7_003), promptTokens: Array(repeating: 1, count: 2_800),
                maxTokens: 1, cacheSalt: "tenant-fixture", prefixCacheEnabled: positionOnly,
                positionState: positions, prefixCheckpointTargetTokens: 2_311)
            let record = try scheduler.enqueue(request)
            guard case .bounded(let work, _) = scheduler.firstTokenWorkProjection(for: request.id)
            else {
                return XCTFail("ordinary text-work projection must remain bounded")
            }
            XCTAssertEqual(work.prefillTokens, 2_800)
            XCTAssertEqual(work.scheduledSteps, 1)
            XCTAssertEqual(scheduler.plan().assignments.map(\.numTokens), [2_800])
            XCTAssertEqual(record.plannedPrefillChunkSize, 4_096)
            XCTAssertEqual(record.numComputedTokens, 2_800)
        }
    }

    func testRunningRequestsRespectParticipationWithoutRestrictingEligibleProgress() throws {
        for participates in [false, true] {
            var settings = config()
            settings.maxConcurrentRequests = 2
            let scheduler = SchedulerV2(config: settings)
            let neighbor = CBv2Request(id: .init(7_005), promptTokens: [1], maxTokens: 1)
            try scheduler.enqueue(neighbor)
            let request = CBv2Request(
                id: .init(7_004), promptTokens: Array(repeating: 1, count: 2_800),
                maxTokens: 1, cacheSalt: "tenant-fixture", prefixCacheEnabled: participates,
                prefixCheckpointTargetTokens: 2_311)
            let record = try scheduler.enqueue(request)
            XCTAssertEqual(scheduler.plan().assignments.map(\.numTokens), [1, 512])
            XCTAssertEqual(record.numComputedTokens, 512)
            scheduler.finish(id: neighbor.id, reason: .cancelled)
            guard case .bounded(let work, _) = scheduler.firstTokenWorkProjection(for: request.id)
            else { return XCTFail("running text-work projection must be bounded") }
            XCTAssertEqual(work.prefillTokens, 2_288)
            XCTAssertEqual(work.scheduledSteps, participates ? 2 : 1)
            XCTAssertEqual(
                scheduler.plan().assignments.map(\.numTokens), participates ? [1_792] : [2_288])
            XCTAssertEqual(record.plannedPrefillChunkSize, 4_096)
            if participates {
                XCTAssertEqual(scheduler.plan().assignments.map(\.numTokens), [496])
            }
            XCTAssertEqual(record.numComputedTokens, 2_800)
        }
    }

    func testLatestMinimumGainOverrideCapsTailWithoutLoweringStoreFloor() {
        var settings = config()
        settings.demandedLatestCheckpointMinimumTokens = 1_024
        // Default gain floor (1,024): 512-token gain over 28,672 is not cut.
        let defaultRange = settings.demandedCheckpointRange(
            promptTokens: 29_300, hintTokens: nil, computedTokens: 28_672, proposed: 628,
            armedSoloStripeTokens: 4_096, hasPrefixReuse: false, requestAllowsCheckpoint: true,
            continuation: nil)
        XCTAssertEqual(defaultRange.count, 628)
        // Company-invariant 256-token gain floor: cuts at 29,184 (tail = 116).
        let companyInvariantRange = settings.demandedCheckpointRange(
            promptTokens: 29_300, hintTokens: nil, computedTokens: 28_672, proposed: 628,
            armedSoloStripeTokens: 4_096, hasPrefixReuse: false, requestAllowsCheckpoint: true,
            continuation: nil,
            latestMinimumGainTokens: CBv2SchedulerConfig.demandedBoundaryAlignment)
        XCTAssertEqual(companyInvariantRange.count, 512)
        // Store effective-token floor (`latest >= 1_024`) is still enforced.
        let belowFloor = settings.demandedCheckpointRange(
            promptTokens: 900, hintTokens: nil, computedTokens: 0, proposed: 900,
            armedSoloStripeTokens: 4_096, hasPrefixReuse: false, requestAllowsCheckpoint: true,
            continuation: nil,
            latestMinimumGainTokens: CBv2SchedulerConfig.demandedBoundaryAlignment)
        XCTAssertEqual(belowFloor.count, 900)
    }
}
