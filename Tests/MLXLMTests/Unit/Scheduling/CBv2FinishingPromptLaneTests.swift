// Copyright © 2026 Eigen Labs.
//
// A text prompt that finishes in one step is admitted beside a full
// complement of partial prefills (`finishingPromptsPassPartialCap`), and the
// first-token projection mirrors it. Pure scheduler projections, checked
// against the scheduler's own plans. No MLX arrays, engine or model forward.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite("A finishing prompt runs beside a partial prefill")
    struct CBv2FinishingPromptLaneTests {
        private static let key = "DARKBLOOM_CBV2_FINISHING_PROMPT_LANE"

        private func scheduler(lane: Bool) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 4, maxConcurrentPartialPrefills: 1, maxWaiting: 64)
            config.finishingPromptsPassPartialCap = lane
            return SchedulerV2(config: config)
        }

        private func request(prompt: Int, maxTokens: Int = 1) -> CBv2Request {
            CBv2SchedFixtures.request(prompt: Array(1 ... prompt), maxTokens: maxTokens)
        }

        /// A long prompt that holds the one partial-prefill slot.
        private func startLong(_ scheduler: SchedulerV2, prompt: Int = 40) throws -> CBv2Request {
            let long = request(prompt: prompt, maxTokens: 200)
            try scheduler.enqueue(long)
            CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
            return long
        }

        private func work(_ projection: CBv2FirstTokenWorkProjection) throws
            -> CBv2FirstTokenScheduledWork
        {
            guard case .bounded(let work, _) = projection else {
                Issue.record("expected a bounded projection, got \(projection)")
                throw CBv2FinishingPromptLaneTestFailure()
            }
            return work
        }

        /// Plans and confirms until `target` samples, charging every step the
        /// way the projection does.
        private func simulate(_ scheduler: SchedulerV2, until target: CBv2RequestID)
            -> CBv2FirstTokenScheduledWork
        {
            var prefill = 0
            var decode = 0
            var steps = 0
            var mixed = 0
            var shapes: [CBv2DecodeStepShape: Int] = [:]
            for _ in 0 ..< 1_000 {
                let plan = scheduler.plan()
                var stepPrefill = 0
                var stepDecode = 0
                var decodeRows = 0
                var widest = 0
                for (id, count) in plan.assignments {
                    guard let rec = scheduler.record(for: id) else { continue }
                    let start = rec.numComputedTokens - count
                    let promptCount = min(count, max(0, rec.request.promptTokens.count - start))
                    stepPrefill += promptCount
                    stepDecode += count - promptCount
                    if count > promptCount {
                        decodeRows += 1
                        widest = max(widest, count - promptCount)
                    }
                }
                steps += 1
                prefill += stepPrefill
                decode += stepDecode
                if stepPrefill > 0, stepDecode > 0 { mixed += 1 }
                if decodeRows > 0 {
                    shapes[CBv2DecodeStepShape(rows: decodeRows, width: widest), default: 0] += 1
                }
                if CBv2SchedSim.confirm(scheduler, plan: plan).contains(target) { break }
                for rec in scheduler.running
                where rec.generatedTokenCount >= rec.request.maxTokens {
                    scheduler.finish(id: rec.id, reason: .length)
                }
            }
            return CBv2FirstTokenScheduledWork(
                prefillTokens: prefill, decodeTokens: decode, scheduledSteps: steps,
                mixedSteps: mixed, decodeSteps: shapes)
        }

        @Test func aShortPromptIsAdmittedBesideALongPrefill() throws {
            for lane in [true, false] {
                let scheduler = scheduler(lane: lane)
                let long = try startLong(scheduler)
                let short = request(prompt: 3)
                try scheduler.enqueue(short)
                let plan = scheduler.plan()
                #expect(plan.assignments.first { $0.id == long.id }?.numTokens == 4, "lane \(lane)")
                #expect(
                    plan.assignments.first { $0.id == short.id }?.numTokens == (lane ? 3 : nil),
                    "lane \(lane)")
                #expect(
                    CBv2SchedSim.confirm(scheduler, plan: plan).contains(short.id) == lane,
                    "lane \(lane)")
            }
        }

        @Test func aWaiterThatWouldStayMidPromptIsPassedOver() throws {
            let scheduler = scheduler(lane: true)
            let long = try startLong(scheduler)
            let second = request(prompt: 40)
            let short = request(prompt: 3)
            try scheduler.enqueue(second)
            try scheduler.enqueue(short)
            let plan = scheduler.plan()
            #expect(plan.assignments.map { $0.id } == [long.id, short.id])
            #expect(scheduler.waiting.map { $0.id } == [second.id])
        }

        @Test func theProjectionCoversBothFinishingLanePlans() throws {
            for lane in [true, false] {
                let scheduler = scheduler(lane: lane)
                _ = try startLong(scheduler, prompt: 24)
                let target = request(prompt: 3)
                try scheduler.enqueue(target)
                let projected = try work(scheduler.firstTokenWorkProjection(for: target.id))
                let live = simulate(scheduler, until: target.id)
                #expect(live.scheduledSteps == (lane ? 1 : 5))
                #expect(live.prefillTokens == (lane ? 7 : 23))
                // Both forecasts cover the five remaining chunks and the short prompt.
                #expect(projected.scheduledSteps == 6)
                #expect(projected.prefillTokens == 23)
                #expect(projected.decodeSteps == [.init(rows: 7, width: 1): 6])
                #expect(projected.scheduledTokens >= live.scheduledTokens)
            }
        }

        @Test func theSwitchIsOnOnlyForOnWords() {
            for on in ["1", "on", "true", "yes", " ON "] {
                #expect(
                    CBv2SchedulerConfig.finishingPromptLane(environment: [Self.key: on]), "\(on)")
            }
            for off in ["0", "off", "false", "no", "", "2"] {
                #expect(
                    !CBv2SchedulerConfig.finishingPromptLane(environment: [Self.key: off]), "\(off)"
                )
            }
            #expect(!CBv2SchedulerConfig.finishingPromptLane(environment: [:]))
            #expect(
                CBv2SchedulerConfig().finishingPromptsPassPartialCap
                    == CBv2SchedulerConfig.envFinishingPromptsPassPartialCap)
        }

        private func interleaveScheduler(lane: Bool, decodeSteps: Int = 2) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 4, maxConcurrentPartialPrefills: 1, maxWaiting: 64)
            config.finishingPromptsPassPartialCap = lane
            config.decodeStepsBetweenPrefillChunks = decodeSteps
            return SchedulerV2(config: config)
        }

        @Test func aSingleChunkFinishingWaiterBypassesPromptWorkHeldWhenLaneIsOn() throws {
            for lane in [true, false] {
                let scheduler = interleaveScheduler(lane: lane, decodeSteps: 2)
                // Establish an active decode row so decodeStepsBetweenPrefillChunks applies.
                let decoder = request(prompt: 1, maxTokens: 200)
                try scheduler.enqueue(decoder)
                CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
                // Run a single-chunk prompt beside the decoder to arm `decodeOnlyStepsOwed == 2`
                // with zero running partials, isolating the `promptWorkHeld` gate.
                try scheduler.enqueue(request(prompt: 4, maxTokens: 200))
                CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
                #expect(scheduler.decodeOnlyStepsOwed == 2)

                let short = request(prompt: 3, maxTokens: 1)
                try scheduler.enqueue(short)
                let projected = try work(scheduler.firstTokenWorkProjection(for: short.id))
                if lane {
                    #expect(projected.scheduledSteps == 1)
                } else {
                    #expect(projected.scheduledSteps == 3)
                }
                #expect(simulate(scheduler, until: short.id) == projected, "lane \(lane)")
            }
            // Also verify when BOTH a running partial prefill and `decodeOnlyStepsOwed == 2`
            // are active: the finishing lane still finishes `short` in 1 step, while off waits
            // for all 4 remaining chunks of `long` plus owed interleave steps (12 steps).
            for lane in [true, false] {
                let scheduler = interleaveScheduler(lane: lane, decodeSteps: 2)
                try scheduler.enqueue(request(prompt: 1, maxTokens: 200))
                CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
                try scheduler.enqueue(request(prompt: 20, maxTokens: 200))
                CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
                #expect(scheduler.decodeOnlyStepsOwed == 2)

                let short = request(prompt: 3, maxTokens: 1)
                try scheduler.enqueue(short)
                let projected = try work(scheduler.firstTokenWorkProjection(for: short.id))
                #expect(projected.scheduledSteps == (lane ? 1 : 12), "lane \(lane)")
                #expect(simulate(scheduler, until: short.id) == projected, "lane \(lane)")
            }
        }

        @Test func multiChunkWaiterStaysHeldWhileSingleChunkWaiterBehindItFinishes() throws {
            let scheduler = interleaveScheduler(lane: true, decodeSteps: 2)
            let decoder = request(prompt: 1, maxTokens: 200)
            try scheduler.enqueue(decoder)
            CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
            // Run a single-chunk prompt beside the decoder so `decodeOnlyStepsOwed == 2`
            // with zero running partials.
            try scheduler.enqueue(request(prompt: 4, maxTokens: 200))
            CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
            #expect(scheduler.decodeOnlyStepsOwed == 2)

            let multiChunk = request(prompt: 12, maxTokens: 1)
            let finishing = request(prompt: 4, maxTokens: 1)
            try scheduler.enqueue(multiChunk)
            try scheduler.enqueue(finishing)

            let projectedFinishing = try work(
                scheduler.firstTokenWorkProjection(for: finishing.id))
            let projectedMultiChunk = try work(
                scheduler.firstTokenWorkProjection(for: multiChunk.id))
            #expect(projectedFinishing.scheduledSteps == 1)
            #expect(projectedMultiChunk.scheduledSteps > 3)

            // First step admits `finishing` immediately and leaves `multiChunk` waiting.
            let step1 = scheduler.plan()
            #expect(step1.assignments.first { $0.id == finishing.id }?.numTokens == 4)
            #expect(step1.assignments.first { $0.id == multiChunk.id } == nil)
            #expect(scheduler.waiting.map(\.id) == [multiChunk.id])
            let sampled = CBv2SchedSim.confirm(scheduler, plan: step1)
            #expect(sampled.contains(finishing.id))
            scheduler.finish(id: finishing.id, reason: .length)

            // Remaining steps to finish `multiChunk` match the initial projection minus step 1.
            let rest = simulate(scheduler, until: multiChunk.id)
            #expect(rest.scheduledSteps + 1 == projectedMultiChunk.scheduledSteps)
        }
    }
}

private struct CBv2FinishingPromptLaneTestFailure: Error {}
