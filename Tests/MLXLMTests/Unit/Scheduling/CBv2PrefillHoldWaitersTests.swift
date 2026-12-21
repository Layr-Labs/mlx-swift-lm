import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// The opt-in waiter-aware prefill hold suppression
    /// (`DARKBLOOM_CBV2_PREFILL_HOLD_WAITERS`): parser bounds, default-OFF
    /// parity with waiting rows present, and the cap's scheduler and
    /// first-token-projection behavior. No MLX arrays, engine or model forward.
    struct CBv2PrefillHoldWaitersTests {
        static let key = "DARKBLOOM_CBV2_PREFILL_HOLD_WAITERS"

        static func scheduler(
            decodeSteps: Int, cap: Int?, budget: Int = 64, chunk: Int = 16,
            maxConcurrent: Int = 8
        ) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: maxConcurrent, maxBatchedTokensPerStep: budget,
                prefillChunkSize: chunk, maxConcurrentPartialPrefills: 1,
                maxWaiting: 16)
            config.decodeStepsBetweenPrefillChunks = decodeSteps
            config.prefillHoldWaitersCap = cap
            config.finishingPromptsPassPartialCap = false
            return SchedulerV2(config: config)
        }

        static func projectionScheduler(decodeSteps: Int, cap: Int?) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 4, maxConcurrentPartialPrefills: 1, maxWaiting: 64)
            config.decodeStepsBetweenPrefillChunks = decodeSteps
            config.prefillHoldWaitersCap = cap
            config.finishingPromptsPassPartialCap = false
            return SchedulerV2(config: config)
        }

        static func request(_ id: UInt64, prompt: Int, maxTokens: Int = 500) -> CBv2Request {
            CBv2Request(
                id: CBv2RequestID(id), promptTokens: Array(repeating: 3, count: prompt),
                maxTokens: maxTokens)
        }

        static func confirm(_ scheduler: SchedulerV2, _ plan: CBv2StepPlan) {
            for (id, _) in plan.assignments {
                guard let rec = scheduler.record(for: id),
                    rec.numComputedTokens == rec.effectiveTokenCount
                else { continue }
                scheduler.markPendingSamples(ids: [id])
                scheduler.recordSampled(id: id, token: 5)
            }
        }

        static func holdsPattern(
            decoders: Int, decodeSteps: Int, cap: Int?, layerSliced: Bool = false,
            waiters: Int = 0, pausedWaiters: Int = 0, cancelledWaiters: Int = 0,
            pausedDecoders: Int = 0, cancelledDecoders: Int = 0
        ) throws -> (pattern: [Int], owedAfterFirstChunk: Int) {
            let scheduler = Self.scheduler(decodeSteps: decodeSteps, cap: cap)
            scheduler.layerSlicedPrefillEnabled = layerSliced
            var decoderIDs: [CBv2RequestID] = []
            for index in 0 ..< decoders {
                let request = Self.request(UInt64(100 + index), prompt: 4)
                try scheduler.enqueue(request)
                decoderIDs.append(request.id)
            }
            if decoders > 0 {
                Self.confirm(scheduler, scheduler.plan())
            }
            for id in decoderIDs.prefix(pausedDecoders) {
                scheduler.pause(id)
            }
            for id in decoderIDs.dropFirst(pausedDecoders).prefix(cancelledDecoders) {
                scheduler.requestCancel(id)
            }
            let long = Self.request(200, prompt: 48)
            try scheduler.enqueue(long)
            var waiterIDs: [CBv2RequestID] = []
            for index in 0 ..< waiters {
                let waiter = Self.request(UInt64(500 + index), prompt: 48)
                try scheduler.enqueue(waiter)
                waiterIDs.append(waiter.id)
            }
            for id in waiterIDs.prefix(pausedWaiters) { scheduler.pause(id) }
            for id in waiterIDs.dropFirst(pausedWaiters).prefix(cancelledWaiters) {
                scheduler.requestCancel(id)
            }
            var pattern: [Int] = []
            var owedAfterFirstChunk = 0
            for step in 0 ..< (3 * (max(decodeSteps, 1) + 2) + 4) {
                let plan = scheduler.plan()
                if step == 0 {
                    owedAfterFirstChunk = scheduler.decodeOnlyStepsOwed
                }
                pattern.append(
                    plan.assignments.first { $0.id == long.id }?.numTokens ?? 0)
                Self.confirm(scheduler, plan)
                if pattern.filter({ $0 == 16 }).count == 3 { break }
            }
            return (pattern, owedAfterFirstChunk)
        }

        static func expectedPattern(holds: Int) -> [Int] {
            [16] + Array(repeating: 0, count: holds) + [16]
                + Array(repeating: 0, count: holds) + [16]
        }

        static func bounded(_ projection: CBv2FirstTokenWorkProjection) throws
            -> CBv2FirstTokenScheduledWork
        {
            guard case .bounded(let work, _) = projection else {
                Issue.record("expected a bounded projection, got \(projection)")
                throw CBv2PrefillHoldWaitersTestFailure()
            }
            return work
        }

        @Test func parserDefaultsOffForUnsetAndMalformedValues() {
            #expect(CBv2SchedulerConfig.prefillHoldWaitersCap(environment: [:]) == nil)
            for raw in [
                "", "   ", "abc", "1.5", "-1", "-16", "65", "100", "1_0", "0x10",
                "off", "false", "no",
            ] {
                #expect(
                    CBv2SchedulerConfig.prefillHoldWaitersCap(
                        environment: [Self.key: raw]) == nil,
                    "\(raw)")
            }
        }

        @Test func parserAcceptsZeroThroughTheMaximumAndOnWordsAsZero() {
            for (raw, value) in [
                ("0", 0), ("1", 1), ("16", 16), (" 16 ", 16), ("64", 64),
                ("on", 0), (" ON ", 0), ("true", 0), ("True", 0), ("yes", 0),
            ] {
                #expect(
                    CBv2SchedulerConfig.prefillHoldWaitersCap(
                        environment: [Self.key: raw]) == value,
                    "\(raw)")
            }
        }

        @Test func offKeepsTheConfiguredDecodeHoldEvenWithAWaitingPrompt() throws {
            let off = try Self.holdsPattern(
                decoders: 2, decodeSteps: 4, cap: nil, waiters: 1)
            #expect(off.pattern == Self.expectedPattern(holds: 4))
            #expect(off.owedAfterFirstChunk == 4)
        }

        @Test func waiterBesideTwoDecodersCapsTheHoldAtTheConfiguredValue() throws {
            let capped = try Self.holdsPattern(
                decoders: 2, decodeSteps: 8, cap: 2, waiters: 1)
            #expect(capped.pattern == Self.expectedPattern(holds: 2))
            #expect(capped.owedAfterFirstChunk == 2)
        }

        @Test func singleDecoderBesideAwaiterAlsoCapsTheHold() throws {
            let capped = try Self.holdsPattern(
                decoders: 1, decodeSteps: 8, cap: 2, waiters: 1)
            #expect(capped.pattern == Self.expectedPattern(holds: 2))
            #expect(capped.owedAfterFirstChunk == 2)
        }

        @Test func noWaiterKeepsTheConfiguredDecodeHold() throws {
            let noWaiter = try Self.holdsPattern(
                decoders: 2, decodeSteps: 8, cap: 0, waiters: 0)
            #expect(noWaiter.pattern == Self.expectedPattern(holds: 8))
            #expect(noWaiter.owedAfterFirstChunk == 8)
        }

        @Test func pausedOrCancelledWaiterDoesNotSuppressTheHold() throws {
            for (paused, cancelled) in [(1, 0), (0, 1)] {
                let waiting = try Self.holdsPattern(
                    decoders: 2, decodeSteps: 8, cap: 0, waiters: 1,
                    pausedWaiters: paused, cancelledWaiters: cancelled)
                #expect(waiting.pattern == Self.expectedPattern(holds: 8))
                #expect(waiting.owedAfterFirstChunk == 8)
            }
        }

        @Test func noDecodersKeepNoHold() throws {
            let none = try Self.holdsPattern(
                decoders: 0, decodeSteps: 8, cap: 2, waiters: 1)
            #expect(none.pattern == [16, 16, 16])
            #expect(none.owedAfterFirstChunk == 0)
        }

        @Test func layerSlicedPrefillWinsZeroHolds() throws {
            let sliced = try Self.holdsPattern(
                decoders: 2, decodeSteps: 8, cap: 2, layerSliced: true, waiters: 1)
            #expect(sliced.pattern == [16, 16, 16])
            #expect(sliced.owedAfterFirstChunk == 0)
        }

        @Test func capAboveTheConfiguredHoldKeepsTheConfiguredHold() throws {
            let above = try Self.holdsPattern(
                decoders: 2, decodeSteps: 8, cap: 64, waiters: 1)
            #expect(above.pattern == Self.expectedPattern(holds: 8))
            #expect(above.owedAfterFirstChunk == 8)
        }

        @Test func capZeroRemovesHoldsBesideAWaitingPrompt() throws {
            let zero = try Self.holdsPattern(
                decoders: 2, decodeSteps: 8, cap: 0, waiters: 1)
            #expect(zero.pattern == [16, 16, 16])
            #expect(zero.owedAfterFirstChunk == 0)
        }

        @Test func firstTokenProjectionStillChargesTheConfiguredHolds() throws {
            func projection(cap: Int?) throws -> CBv2FirstTokenScheduledWork {
                let scheduler = Self.projectionScheduler(decodeSteps: 8, cap: cap)
                for index in 0 ..< 2 {
                    try scheduler.enqueue(
                        Self.request(UInt64(300 + index), prompt: 1, maxTokens: 200))
                }
                Self.confirm(scheduler, scheduler.plan())
                let target = Self.request(400, prompt: 12, maxTokens: 1)
                try scheduler.enqueue(target)
                return try Self.bounded(
                    scheduler.firstTokenWorkProjection(for: target.id))
            }
            let off = try projection(cap: nil)
            let capped = try projection(cap: 0)
            #expect(capped == off)
            #expect(capped.scheduledSteps == 19)
            #expect(capped.prefillTokens == 12)
            #expect(capped.decodeTokens == 38)
            #expect(capped.mixedSteps == 3)
            #expect(capped.decodeSteps == [CBv2DecodeStepShape(rows: 2, width: 1): 19])
        }
    }
}

private struct CBv2PrefillHoldWaitersTestFailure: Error {}
