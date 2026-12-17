import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// Opt-in chained decode past deferred waiters
    /// (`CBv2SchedulerConfig.chainPastDeferredWaiters`): pure scheduler
    /// bookkeeping. Off keeps the historical break; on only continues when the
    /// waiting admission pass cannot assign a row, and the plan is unchanged.
    struct CBv2DeferredWaiterChainTests {
        struct ChainPlanStep: Equatable {
            let id: UInt64
            let tokens: Int
        }

        static func scheduler(
            chainPast: Bool, decodeSteps: Int = 0, mixedCap: Int? = nil,
            maxPrefillRows: Int? = nil, budget: Int = 64, chunk: Int = 16,
            maxConcurrent: Int = 8
        ) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: maxConcurrent, maxBatchedTokensPerStep: budget,
                prefillChunkSize: chunk, mixedStepPrefillTokenCap: mixedCap,
                maxWaiting: 16)
            config.decodeStepsBetweenPrefillChunks = decodeSteps
            config.maxPrefillRowsPerStep = maxPrefillRows
            config.chainPastDeferredWaiters = chainPast
            return SchedulerV2(config: config)
        }

        static func request(_ id: UInt64, prompt: Int, maxTokens: Int = 32) -> CBv2Request {
            CBv2Request(
                id: CBv2RequestID(id), promptTokens: Array(repeating: 3, count: prompt),
                maxTokens: maxTokens)
        }

        @discardableResult
        static func confirm(_ scheduler: SchedulerV2, _ plan: CBv2StepPlan) -> [CBv2RequestID] {
            var sampled: [CBv2RequestID] = []
            for (id, _) in plan.assignments {
                guard let rec = scheduler.record(for: id) else { continue }
                if rec.numComputedTokens == rec.effectiveTokenCount {
                    scheduler.markPendingSamples(ids: [id])
                    scheduler.recordSampled(id: id, token: (rec.tokens.last ?? 0) + 1)
                    sampled.append(id)
                }
            }
            return sampled
        }

        static func decodeReady(_ scheduler: SchedulerV2, _ req: CBv2Request) throws {
            try scheduler.enqueue(req)
            let plan = scheduler.plan()
            Self.confirm(scheduler, plan)
        }

        static func runBoth(
            _ off: SchedulerV2, _ on: SchedulerV2
        ) -> (off: [[ChainPlanStep]], on: [[ChainPlanStep]], divergentChain: Int) {
            var offTrace: [[ChainPlanStep]] = []
            var onTrace: [[ChainPlanStep]] = []
            var divergentChain = 0
            for _ in 0 ..< 200 {
                if !off.hasWork, !on.hasWork { break }
                let offChain = off.chainCandidateIDs()
                let onChain = on.chainCandidateIDs()
                if offChain == nil, let onChain, onChain.isEmpty == false {
                    divergentChain += 1
                }
                let offPlan = off.plan()
                let onPlan = on.plan()
                #expect(offPlan.assignments.map(\.id) == onPlan.assignments.map(\.id))
                #expect(offPlan.assignments.map(\.numTokens) == onPlan.assignments.map(\.numTokens))
                #expect(offPlan.preemptions == onPlan.preemptions)
                offTrace.append(
                    offPlan.assignments.map { ChainPlanStep(id: $0.id.raw, tokens: $0.numTokens) })
                onTrace.append(
                    onPlan.assignments.map { ChainPlanStep(id: $0.id.raw, tokens: $0.numTokens) })
                Self.confirm(off, offPlan)
                Self.confirm(on, onPlan)
                for scheduler in [off, on] {
                    for rec in scheduler.running + scheduler.waiting
                    where rec.generatedTokenCount >= rec.request.maxTokens {
                        scheduler.finish(id: rec.id, reason: .length)
                    }
                }
            }
            #expect(!offTrace.isEmpty)
            #expect(offTrace.count == onTrace.count)
            #expect(!off.hasWork && !on.hasWork, "scheduler pair must drain within 200 steps")
            return (offTrace, onTrace, divergentChain)
        }

        @Test func envSwitchDefaultsOnAndHonorsKillSwitch() {
            let key = "DARKBLOOM_CBV2_CHAIN_PAST_DEFERRED_WAITERS"
            #expect(CBv2SchedulerConfig.chainPastDeferredWaitersOn(environment: [:]))
            for value in ["", " ", "1", "true", "yes", "on", " ON ", "Yes"] {
                #expect(CBv2SchedulerConfig.chainPastDeferredWaitersOn(environment: [key: value]))
            }
            for value in ["0", "false", "off", "no", " FALSE ", "Off\n"] {
                #expect(!CBv2SchedulerConfig.chainPastDeferredWaitersOn(environment: [key: value]))
            }
            var config = CBv2SchedulerConfig()
            #expect(config.chainPastDeferredWaiters)
            config.chainPastDeferredWaiters = false
            #expect(!config.chainPastDeferredWaiters)
        }

        @Test func defaultOffBreaksOnDeferredWaiters() throws {
            let paused = Self.scheduler(chainPast: false)
            let decode = Self.request(1, prompt: 4)
            let queued = Self.request(2, prompt: 48)
            try Self.decodeReady(paused, decode)
            try paused.enqueue(queued)
            paused.pause(queued.id)
            #expect(paused.chainCandidateIDs() == nil, "paused waiter still breaks at default off")
        }

        @Test func decodeOnlyInterleaveChainsPastTheDeferredWaiter() throws {
            let off = Self.scheduler(chainPast: false, decodeSteps: 1, maxPrefillRows: 1)
            let on = Self.scheduler(chainPast: true, decodeSteps: 1, maxPrefillRows: 1)
            let d = Self.request(1, prompt: 4, maxTokens: 8)
            let p = Self.request(2, prompt: 4, maxTokens: 3)
            let q = Self.request(3, prompt: 48, maxTokens: 2)
            for scheduler in [off, on] {
                try Self.decodeReady(scheduler, d)
                try scheduler.enqueue(p)
                try scheduler.enqueue(q)
                let step = scheduler.plan()
                #expect(step.assignments.map(\.id) == [d.id, p.id])
                Self.confirm(scheduler, step)
                #expect(scheduler.record(for: d.id)?.isDecodeReady == true)
                #expect(scheduler.record(for: p.id)?.isDecodeReady == true)
                #expect(scheduler.waiting.map(\.id) == [q.id])
                #expect(scheduler.decodeOnlyStepsOwed == 1)
            }
            #expect(off.chainCandidateIDs() == nil)
            #expect(on.chainCandidateIDs() == [d.id, p.id])

            let traces = Self.runBoth(off, on)
            #expect(traces.off == traces.on)
            #expect(traces.divergentChain > 0)
            #expect(!off.hasWork)
            #expect(!on.hasWork)
        }

        @Test func zeroMixedPrefillCapChainsThroughTheDecodePhase() throws {
            let off = Self.scheduler(chainPast: false, mixedCap: 0)
            let on = Self.scheduler(chainPast: true, mixedCap: 0)
            let decode = Self.request(1, prompt: 4, maxTokens: 6)
            let queued = Self.request(2, prompt: 24, maxTokens: 2)
            for scheduler in [off, on] {
                try Self.decodeReady(scheduler, decode)
                try scheduler.enqueue(queued)
            }
            #expect(off.chainCandidateIDs() == nil)
            #expect(on.chainCandidateIDs() == [decode.id])

            let traces = Self.runBoth(off, on)
            #expect(traces.off == traces.on)
            #expect(traces.divergentChain > 0)
            #expect(!on.hasWork)
        }

        @Test func pausedOrPendingHeadWaiterDefersAdmission() throws {
            let pausedOff = Self.scheduler(chainPast: false)
            let pausedOn = Self.scheduler(chainPast: true)
            for scheduler in [pausedOff, pausedOn] {
                try Self.decodeReady(scheduler, Self.request(1, prompt: 4))
                try scheduler.enqueue(Self.request(2, prompt: 48))
                scheduler.pause(CBv2RequestID(2))
            }
            #expect(pausedOff.chainCandidateIDs() == nil)
            #expect(pausedOn.chainCandidateIDs() == [CBv2RequestID(1)])
            pausedOn.resume(CBv2RequestID(2))
            #expect(pausedOn.chainCandidateIDs() == nil, "a resumed waiter can join again")

            let pendingOff = Self.scheduler(chainPast: false)
            let pendingOn = Self.scheduler(chainPast: true)
            for scheduler in [pendingOff, pendingOn] {
                try Self.decodeReady(scheduler, Self.request(1, prompt: 4))
                try scheduler.enqueue(Self.request(2, prompt: 48))
                scheduler.markPendingSamples(ids: [CBv2RequestID(2)])
            }
            #expect(pendingOff.chainCandidateIDs() == nil)
            #expect(pendingOn.chainCandidateIDs() == [CBv2RequestID(1)])
            pendingOn.discardPendingSamples(id: CBv2RequestID(2), count: 1)
            #expect(pendingOn.chainCandidateIDs() == nil)
        }

        @Test func admissibleWaiterStillBreaksTheChain() throws {
            for config in [
                Self.scheduler(chainPast: true),
                Self.scheduler(chainPast: true, mixedCap: 1),
            ] {
                try Self.decodeReady(config, Self.request(1, prompt: 4))
                try config.enqueue(Self.request(2, prompt: 8))
                #expect(config.chainCandidateIDs() == nil)
                let plan = config.plan()
                #expect(plan.assignments.map(\.id) == [CBv2RequestID(1), CBv2RequestID(2)])
            }
        }

        @Test func recurrentChunkWaitResetsBreakTheChain() throws {
            let scheduler = Self.scheduler(chainPast: true)
            try Self.decodeReady(scheduler, Self.request(1, prompt: 4))
            try scheduler.enqueue(Self.request(2, prompt: 48))
            scheduler.record(for: CBv2RequestID(2))?.recurrentChunkWaits = 3
            #expect(scheduler.chainCandidateIDs() == nil)
            let plan = scheduler.plan()
            #expect(plan.preemptions.contains(CBv2RequestID(2)))
        }

        @Test func cancelPendingHeadWaiterDefersAdmission() throws {
            let off = Self.scheduler(chainPast: false)
            let on = Self.scheduler(chainPast: true)
            for scheduler in [off, on] {
                try Self.decodeReady(scheduler, Self.request(1, prompt: 4))
                try scheduler.enqueue(Self.request(2, prompt: 48))
                scheduler.requestCancel(CBv2RequestID(2))
            }
            #expect(off.chainCandidateIDs() == nil)
            #expect(on.chainCandidateIDs() == [CBv2RequestID(1)])
            let offPlan = off.plan()
            let onPlan = on.plan()
            #expect(offPlan.assignments.map(\.id) == [CBv2RequestID(1)])
            #expect(onPlan.assignments.map(\.id) == [CBv2RequestID(1)])
            #expect(onPlan.preemptions.isEmpty)
            #expect(on.waiting.map(\.id) == [CBv2RequestID(2)])
        }

        @Test func decodeRowsFillingStepBudgetChainPastWaiter() throws {
            let off = Self.scheduler(chainPast: false, budget: 2, maxConcurrent: 8)
            let on = Self.scheduler(chainPast: true, budget: 2, maxConcurrent: 8)
            for scheduler in [off, on] {
                let first = Self.request(1, prompt: 1, maxTokens: 3)
                let second = Self.request(2, prompt: 1, maxTokens: 3)
                try scheduler.enqueue(first)
                Self.confirm(scheduler, scheduler.plan())
                try scheduler.enqueue(second)
                let step = scheduler.plan()
                #expect(step.assignments.map(\.id) == [first.id, second.id])
                Self.confirm(scheduler, step)
                #expect(scheduler.record(for: first.id)?.isDecodeReady == true)
                #expect(scheduler.record(for: second.id)?.isDecodeReady == true)
                try scheduler.enqueue(Self.request(3, prompt: 8, maxTokens: 2))
            }
            #expect(off.chainCandidateIDs() == nil)
            #expect(on.chainCandidateIDs() == [CBv2RequestID(1), CBv2RequestID(2)])
            let traces = Self.runBoth(off, on)
            #expect(traces.off == traces.on)
            #expect(traces.divergentChain > 0)
        }
    }
}
