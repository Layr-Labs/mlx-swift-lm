// Copyright © 2026 Eigen Labs.

import XCTest

@testable import MLXLMCommon

final class CBv2UnboundedReasonTests: XCTestCase {
    private func scheduler(partialPrefills: Int = 1) -> SchedulerV2 {
        SchedulerV2(
            config: CBv2SchedulerConfig(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 4,
                prefillChunkSize: 4, maxConcurrentPartialPrefills: partialPrefills,
                maxWaiting: 8))
    }

    private func request() -> CBv2Request {
        CBv2Request(id: CBv2RequestID(12_900), promptTokens: [1, 2, 3, 4], maxTokens: 1)
    }

    func testUnsupportedSchedulerAndMissingTargetHaveSeparateReasons() throws {
        let unsupported = scheduler(partialPrefills: 2)
        let target = request()
        try unsupported.enqueue(target)
        XCTAssertEqual(
            unsupported.firstTokenWorkProjection(for: target.id),
            .unbounded(reason: .unsupportedScheduler))
        XCTAssertEqual(
            scheduler().firstTokenWorkProjection(for: target.id),
            .unbounded(reason: .targetMissing))
    }

    func testInvalidInFlightEvidenceDoesNotBecomeMissingRateEvidence() throws {
        let scheduler = scheduler()
        let target = request()
        try scheduler.enqueue(target)
        XCTAssertEqual(
            scheduler.firstTokenWorkProjection(
                for: target.id, inFlightAssignments: [(target.id, 0)]),
            .unbounded(reason: .invalidInFlightAssignment))
        XCTAssertEqual(
            scheduler.firstTokenWorkProjection(
                for: target.id, inFlightAssignments: [(target.id, 1)]),
            .unbounded(reason: .inconsistentTokenCursor))
    }

    func testRetiredChainedRowRefusesUnlessTheSwitchPlacesIt() throws {
        try checkRetiredRow(.stop)
        try checkRetiredRow(.cancelled)
    }

    private func checkRetiredRow(_ reason: CBv2FinishReason) throws {
        // A chained successor still carries a row its predecessor's
        // finalization finished (stop / EOS): no scheduler record remains.
        let scheduler = scheduler()
        let finished = CBv2Request(
            id: CBv2RequestID(12_901), promptTokens: [1, 2, 3, 4], maxTokens: 8)
        try scheduler.enqueue(finished)
        _ = scheduler.finish(id: finished.id, reason: reason)
        let target = request()
        try scheduler.enqueue(target)
        let retired: [(id: CBv2RequestID, numTokens: Int)] = [(finished.id, 1)]
        SchedulerV2.$retiredInFlightOverride.withValue(false) {
            XCTAssertEqual(
                scheduler.firstTokenWorkProjection(for: target.id, inFlightAssignments: retired),
                .unbounded(reason: .invalidInFlightAssignment))
        }
        SchedulerV2.$retiredInFlightOverride.withValue(true) {
            let placed = scheduler.firstTokenWorkProjection(
                for: target.id, inFlightAssignments: retired)
            if case .unbounded(let reason) = placed {
                XCTFail("retired in-flight row still refuses: \(reason)")
            }
            // A zero-token assignment stays invalid, and so does a LIVE row
            // with no remaining known work: only a finished row is placed.
            XCTAssertEqual(
                scheduler.firstTokenWorkProjection(
                    for: target.id, inFlightAssignments: [(finished.id, 0)]),
                .unbounded(reason: .invalidInFlightAssignment))
        }
    }

    func testRetiredInFlightSwitchParsing() {
        XCTAssertTrue(SchedulerV2.retiredInFlightSwitch(environment: [:]))
        XCTAssertFalse(
            SchedulerV2.retiredInFlightSwitch(environment: [
                "DARKBLOOM_CBV2_DEADLINE_RETIRED_INFLIGHT": "0"
            ]))
        XCTAssertTrue(
            SchedulerV2.retiredInFlightSwitch(environment: [
                "DARKBLOOM_CBV2_DEADLINE_RETIRED_INFLIGHT": " On "
            ]))
        XCTAssertTrue(
            SchedulerV2.retiredInFlightSwitch(environment: [
                "DARKBLOOM_CBV2_DEADLINE_RETIRED_INFLIGHT": "1"
            ]))
    }

    func testUnownedPendingSampleAndInvalidPrefixPreviewHaveSeparateReasons() throws {
        let scheduler = scheduler()
        let target = request()
        let record = try scheduler.enqueue(target)
        record.pendingSamples = 1
        XCTAssertEqual(
            scheduler.firstTokenWorkProjection(for: target.id),
            .unbounded(reason: .unownedPendingSample))
        record.pendingSamples = 0
        XCTAssertEqual(
            scheduler.firstTokenWorkProjection(
                for: target.id, unmaterializedPrefixAdoption: true),
            .unbounded(reason: .invalidPrefixReservation))
    }

    func testSchedulerReasonSurvivesEngineConversionBeforeRateChecks() async throws {
        let harness = CBv2SchedHarness()
        let target = request()
        let policy = CBv2FirstTokenDeadlineAdmission(
            deadline: .now.advanced(by: .seconds(30)),
            conservativePrefillTokensPerSecond: nil,
            conservativeDecodeTokensPerSecond: nil)
        let result = harness.engine.loopForTesting.onEngineQueueSync {
            harness.engine.loopForTesting.firstTokenProjectedWork(
                .unbounded(reason: .prefixGeometryBlocked), request: target,
                reusedPrefix: false, targetComputedTokens: 0, admission: policy)
        }
        XCTAssertEqual(result, .unbounded(reason: .prefixGeometryBlocked))
        await harness.engine.shutdown()
    }

    func testPhaseArithmeticFailurePrecedesLaterMissingRate() async throws {
        let harness = CBv2SchedHarness()
        let target = request()
        let policy = CBv2FirstTokenDeadlineAdmission(
            deadline: .now.advanced(by: .seconds(30)),
            conservativePrefillTokensPerSecond: .leastNonzeroMagnitude,
            conservativeDecodeTokensPerSecond: nil)
        let result = harness.engine.loopForTesting.onEngineQueueSync {
            harness.engine.loopForTesting.firstTokenProjectedWork(
                .bounded(
                    work: CBv2FirstTokenScheduledWork(
                        prefillTokens: 1, decodeTokens: 1, scheduledSteps: 1, mixedSteps: 1),
                    capacityOperations: []),
                request: target, reusedPrefix: false, targetComputedTokens: 0,
                admission: policy)
        }
        XCTAssertEqual(result, .unbounded(reason: .serviceDurationInvalid))
        await harness.engine.shutdown()
    }

    func testMissingPrefillRateRejectsBeforeForwardAndReleasesRequest() async throws {
        let harness = CBv2SchedHarness(
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 4,
                prefillChunkSize: 4, maxConcurrentPartialPrefills: 1, maxWaiting: 8))
        let policy = CBv2FirstTokenDeadlineAdmission(
            deadline: .now.advanced(by: .seconds(30)),
            conservativePrefillTokensPerSecond: nil,
            conservativeDecodeTokensPerSecond: 10)
        let result = try await harness.engine.submit(request(), firstTokenDeadline: policy)
        guard case .deadlineUnreachable(let work) = result else {
            XCTFail("missing required phase rate must remain a refusal")
            await harness.engine.shutdown()
            return
        }
        XCTAssertEqual(work, .unbounded(reason: .prefillRateUnavailable))
        XCTAssertTrue(harness.model.forwardShapes.isEmpty)
        XCTAssertEqual(harness.engine.capacity().activeRequests, 0)
        XCTAssertEqual(harness.engine.capacity().waitingRequests, 0)
        await harness.engine.shutdown()
    }
}
