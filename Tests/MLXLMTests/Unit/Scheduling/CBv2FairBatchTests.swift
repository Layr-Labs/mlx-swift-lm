// Copyright © 2026 Eigen Labs.
//
// Pure scheduler tests for the opt-in fair batch policy (`CBv2FairBatchPolicy`)
// and its deterministic replay harness. No MLX arrays, no model forward, no
// GPU work: only `SchedulerV2` bookkeeping and its scheduling-independent
// token oracle.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2FairBatchSchedulerTests {
        typealias Harness = CBv2FairBatchReplayHarness

        static func request(
            _ id: UInt64, prompt: Int, maxTokens: Int = 16, priority: Int = 0
        ) -> CBv2Request {
            CBv2Request(
                id: CBv2RequestID(id),
                promptTokens: Array(repeating: 7, count: prompt),
                maxTokens: maxTokens,
                priority: priority)
        }

        static func config(
            policy: CBv2FairBatchPolicy?,
            budget: Int = 2048, chunk: Int = 512, maxConcurrent: Int = 4,
            maxWaiting: Int = 32, maxPartial: Int? = nil
        ) -> CBv2SchedulerConfig {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: maxConcurrent,
                maxBatchedTokensPerStep: budget,
                prefillChunkSize: chunk,
                maxWaiting: maxWaiting)
            config.maxConcurrentPartialPrefills = maxPartial
            config.finishingPromptsPassPartialCap = false
            config.finishingPromptsClaimUnderFixedGrid = false
            config.fairBatchPolicy = policy
            return config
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

        static func assignmentIDs(_ plan: CBv2StepPlan) -> [UInt64] {
            plan.assignments.map(\.id.raw)
        }

        @Test func environmentSwitchIsDefaultOffAndResolvesOnlyOnWords() {
            let key = CBv2FairBatchPolicy.environmentKey
            #expect(key == "DARKBLOOM_CBV2_FAIR_BATCH")
            #expect(CBv2FairBatchPolicy.resolved(environment: [:]) == nil)
            for word in ["", "0", "false", "off", "no", "2", "01", "on!", "  "] {
                #expect(
                    CBv2FairBatchPolicy.resolved(environment: [key: word]) == nil,
                    "\(word) must keep the parent scheduler")
            }
            for word in ["1", "true", "TRUE", "Yes", " on ", "ON\n"] {
                #expect(
                    CBv2FairBatchPolicy.resolved(environment: [key: word])
                        == CBv2FairBatchPolicy(),
                    "\(word) must select the default fair policy")
            }
            #expect(CBv2FairBatchPolicy(maxWaitingBypasses: -3).maxWaitingBypasses == 0)
            var config = CBv2SchedulerConfig()
            config.fairBatchPolicy = nil
            #expect(config.fairBatchPolicy == nil)
            let defaultConfig = CBv2SchedulerConfig()
            #expect(defaultConfig.fairBatchPolicy == CBv2FairBatchPolicy.environmentDefault)
        }

        @Test func policyOffKeepsParentAndPolicyOnProtectsYoungerDecode() throws {
            var parentConfig = Self.config(policy: nil, budget: 100, chunk: 100, maxPartial: nil)
            parentConfig.finishingPromptsPassPartialCap = false
            let fairConfig = Self.config(
                policy: CBv2FairBatchPolicy(), budget: 100, chunk: 100, maxPartial: nil)
            let parent = SchedulerV2(config: parentConfig)
            let fair = SchedulerV2(config: fairConfig)

            for scheduler in [parent, fair] {
                try scheduler.enqueue(Self.request(1, prompt: 1000, maxTokens: 8))
                let first = scheduler.plan()
                #expect(Self.assignmentIDs(first) == [1])
                #expect(first.assignments[0].numTokens == 100)
                Self.confirm(scheduler, first)
                scheduler.pause(CBv2RequestID(1))
                try scheduler.enqueue(Self.request(2, prompt: 4, maxTokens: 24))
                let second = scheduler.plan()
                #expect(Self.assignmentIDs(second) == [2])
                #expect(second.assignments[0].numTokens == 4)
                Self.confirm(scheduler, second)
                scheduler.resume(CBv2RequestID(1))
            }

            // Parent order: the resumed older prefill takes the whole budget
            // and the younger decode receives nothing this step.
            let parentPlan = parent.plan()
            #expect(Self.assignmentIDs(parentPlan) == [1])
            #expect(parentPlan.assignments[0].numTokens == 100)
            #expect(parent.record(for: CBv2RequestID(2))?.generatedTokenCount == 1)

            // Fair order: the decode row claims its token first, the prefill
            // receives the remaining budget.
            let fairPlan = fair.plan()
            #expect(Self.assignmentIDs(fairPlan) == [2, 1])
            #expect(fairPlan.assignments.map(\.numTokens) == [1, 99])
            #expect(fair.fairPrefillServedTokens[CBv2RequestID(1)] == 199)
        }

        @Test func prefillSharesRotateByServedTokens() throws {
            let parent = SchedulerV2(
                config: Self.config(policy: nil, budget: 20, chunk: 16))
            let fair = SchedulerV2(
                config: Self.config(policy: CBv2FairBatchPolicy(), budget: 20, chunk: 16))
            for scheduler in [parent, fair] {
                try scheduler.enqueue(Self.request(1, prompt: 100, maxTokens: 4))
                try scheduler.enqueue(Self.request(2, prompt: 100, maxTokens: 4))
            }
            var parentFirst: [[String]] = []
            var fairFirst: [[String]] = []
            for step in 0 ..< 4 {
                let parentPlan = parent.plan()
                let fairPlan = fair.plan()
                if step == 0 {
                    #expect(parentPlan.assignments.map(\.numTokens) == [16, 4])
                    #expect(fairPlan.assignments.map(\.numTokens) == [16, 4])
                }
                if step == 1 {
                    #expect(Self.assignmentIDs(parentPlan) == [1, 2])
                    #expect(parentPlan.assignments.map(\.numTokens) == [16, 4])
                    #expect(Self.assignmentIDs(fairPlan) == [2, 1])
                    #expect(fairPlan.assignments.map(\.numTokens) == [16, 4])
                }
                parentFirst.append(
                    parentPlan.assignments.map { "\($0.id.raw):\($0.numTokens)" })
                fairFirst.append(
                    fairPlan.assignments.map { "\($0.id.raw):\($0.numTokens)" })
                Self.confirm(parent, parentPlan)
                Self.confirm(fair, fairPlan)
            }
            let parentA = parent.record(for: CBv2RequestID(1))!.numComputedTokens
            let parentB = parent.record(for: CBv2RequestID(2))!.numComputedTokens
            let fairA = fair.record(for: CBv2RequestID(1))!.numComputedTokens
            let fairB = fair.record(for: CBv2RequestID(2))!.numComputedTokens
            #expect(parentA == 64 && parentB == 16)
            #expect(fairA == 40 && fairB == 40)
            #expect(abs(parentA - parentB) > 2 * 16)
            #expect(abs(fairA - fairB) <= 16)
            #expect(fair.fairPrefillServedTokens[CBv2RequestID(1)] == 40)
            #expect(fair.fairPrefillServedTokens[CBv2RequestID(2)] == 40)
            #expect(parent.fairPrefillServedTokens.isEmpty)
            #expect(parentFirst != fairFirst)
        }

        @Test func donePrefillLeavesFairAccounting() throws {
            let scheduler = SchedulerV2(
                config: Self.config(policy: CBv2FairBatchPolicy(), budget: 20, chunk: 16))
            try scheduler.enqueue(Self.request(1, prompt: 20, maxTokens: 4))
            try scheduler.enqueue(Self.request(2, prompt: 100, maxTokens: 4))
            for _ in 0 ..< 3 {
                let plan = scheduler.plan()
                Self.confirm(scheduler, plan)
            }
            // Request 1 finished its prompt and is decoding, so it is no
            // longer part of prefill fair-share accounting.
            #expect(scheduler.record(for: CBv2RequestID(1))?.isDecodeReady == true)
            #expect(scheduler.fairPrefillServedTokens[CBv2RequestID(1)] == nil)
            #expect(scheduler.fairPrefillServedTokens[CBv2RequestID(2)] != nil)
        }

        @Test func waitingOrderBypassesShortestWithBoundedPassesAndPriority() throws {
            for (maxBypasses, expected, expectedBypass) in [
                (0, [1, 2, 3] as [UInt64], 0),
                (1, [2, 1, 3], 1),
                (2, [2, 3, 1], 2),
                (5, [2, 3, 1], 2),
            ] {
                let scheduler = SchedulerV2(
                    config: Self.config(
                        policy: CBv2FairBatchPolicy(maxWaitingBypasses: maxBypasses),
                        budget: 100, chunk: 100, maxConcurrent: 1))
                try scheduler.enqueue(Self.request(99, prompt: 1, maxTokens: 10))
                let first = scheduler.plan()
                Self.confirm(scheduler, first)
                try scheduler.enqueue(Self.request(1, prompt: 5000, maxTokens: 4))
                try scheduler.enqueue(Self.request(2, prompt: 16, maxTokens: 4))
                try scheduler.enqueue(Self.request(3, prompt: 16, maxTokens: 4))
                let blocked = scheduler.plan()
                // The decode slot is full, so no waiter was admitted; the
                // reorder still charges each waiter that moved behind a
                // shorter candidate.
                #expect(blocked.assignments.map(\.id.raw) == [99])
                #expect(scheduler.waiting.map(\.id.raw) == expected, "maxBypasses \(maxBypasses)")
                #expect(
                    scheduler.fairWaitingBypasses[CBv2RequestID(1)]
                        == (expectedBypass == 0 ? nil : expectedBypass),
                    "maxBypasses \(maxBypasses) bypass count")
                #expect(
                    scheduler.fairWaitingBypasses.count == (expectedBypass == 0 ? 0 : 1))
            }

            let priorityScheduler = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(maxWaitingBypasses: 4),
                    budget: 100, chunk: 100, maxConcurrent: 1))
            try priorityScheduler.enqueue(Self.request(99, prompt: 1, maxTokens: 10))
            Self.confirm(priorityScheduler, priorityScheduler.plan())
            try priorityScheduler.enqueue(Self.request(10, prompt: 4, maxTokens: 4, priority: 0))
            try priorityScheduler.enqueue(
                Self.request(11, prompt: 5000, maxTokens: 4, priority: 3))
            let priorityPlan = priorityScheduler.plan()
            #expect(priorityPlan.assignments.map(\.id.raw) == [99])
            // A shorter lower-priority waiter never jumps a higher-priority class.
            #expect(priorityScheduler.waiting.map(\.id.raw) == [11, 10])
        }

        @Test func bypassCounterAgesAWaitingHeadAcrossPlans() throws {
            var config = Self.config(
                policy: CBv2FairBatchPolicy(maxWaitingBypasses: 1),
                budget: 512, chunk: 512, maxConcurrent: 4, maxPartial: nil)
            config.maxPrefillRowsPerStep = 1
            let scheduler = SchedulerV2(config: config)
            try scheduler.enqueue(Self.request(1, prompt: 5000, maxTokens: 4))
            try scheduler.enqueue(Self.request(2, prompt: 16, maxTokens: 4))
            let first = scheduler.plan()
            #expect(Self.assignmentIDs(first) == [2])
            Self.confirm(scheduler, first)
            #expect(scheduler.fairWaitingBypasses[CBv2RequestID(1)] == 1)
            try scheduler.enqueue(Self.request(3, prompt: 16, maxTokens: 4))
            let second = scheduler.plan()
            // The aged long head is forced ahead of the new short arrival.
            #expect(second.assignments.map(\.id.raw).contains(1))
            #expect(!second.assignments.map(\.id.raw).contains(3))
            #expect(scheduler.fairWaitingBypasses[CBv2RequestID(1)] == nil)
        }

        @Test func preemptedPausedAndPendingRowsAreNotBypassed() throws {
            let scheduler = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(maxWaitingBypasses: 5),
                    budget: 100, chunk: 100, maxConcurrent: 1))
            try scheduler.enqueue(Self.request(99, prompt: 1, maxTokens: 10))
            Self.confirm(scheduler, scheduler.plan())
            try scheduler.enqueue(Self.request(1, prompt: 5000, maxTokens: 4))
            scheduler.pause(CBv2RequestID(1))
            try scheduler.enqueue(Self.request(2, prompt: 4, maxTokens: 4))
            let pausedPlan = scheduler.plan()
            #expect(pausedPlan.assignments.map(\.id.raw) == [99])
            #expect(scheduler.waiting.map(\.id.raw) == [1, 2])

            let pending = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(maxWaitingBypasses: 5),
                    budget: 100, chunk: 100, maxConcurrent: 1))
            try pending.enqueue(Self.request(98, prompt: 1, maxTokens: 10))
            Self.confirm(pending, pending.plan())
            try pending.enqueue(Self.request(21, prompt: 5000, maxTokens: 4))
            try pending.enqueue(Self.request(22, prompt: 5000, maxTokens: 4))
            pending.markPendingSamples(ids: [CBv2RequestID(22)])
            try pending.enqueue(Self.request(23, prompt: 16, maxTokens: 4))
            let pendingPlan = pending.plan()
            #expect(pendingPlan.assignments.map(\.id.raw) == [98])
            #expect(pending.waiting.map(\.id.raw) == [21, 22, 23])
            #expect(pending.fairWaitingBypasses.isEmpty)

            var maxRowsConfig = Self.config(
                policy: CBv2FairBatchPolicy(maxWaitingBypasses: 5),
                budget: 100, chunk: 100, maxConcurrent: 2)
            maxRowsConfig.maxPrefillRowsPerStep = 1
            let postPreempt = SchedulerV2(config: maxRowsConfig)
            try postPreempt.enqueue(Self.request(41, prompt: 60, maxTokens: 4))
            Self.confirm(postPreempt, postPreempt.plan())
            #expect(postPreempt.requeueOnCapacity(CBv2RequestID(41)) == true)
            try postPreempt.enqueue(Self.request(42, prompt: 4, maxTokens: 4))
            let preemptPlan = postPreempt.plan()
            #expect(preemptPlan.assignments.map(\.id.raw).contains(41))
            #expect(!preemptPlan.assignments.map(\.id.raw).contains(42))
            #expect(postPreempt.record(for: CBv2RequestID(42))?.status == .waiting)
        }

        @Test func reorderChargesBypassesWithoutAdmissionAndChurnForcesHead() throws {
            var config = Self.config(
                policy: CBv2FairBatchPolicy(maxWaitingBypasses: 2),
                budget: 100, chunk: 100, maxConcurrent: 1)
            config.maxPrefillRowsPerStep = 1
            let scheduler = SchedulerV2(config: config)
            try scheduler.enqueue(Self.request(99, prompt: 1, maxTokens: 10))
            Self.confirm(scheduler, scheduler.plan())
            try scheduler.enqueue(Self.request(1, prompt: 4096, maxTokens: 4))
            try scheduler.enqueue(Self.request(2, prompt: 16, maxTokens: 4))
            let blocked1 = scheduler.plan()
            #expect(Self.assignmentIDs(blocked1) == [99])
            #expect(scheduler.fairWaitingBypasses[CBv2RequestID(1)] == 1)
            #expect(scheduler.waiting.map(\.id.raw) == [2, 1])
            Self.confirm(scheduler, blocked1)

            try scheduler.enqueue(Self.request(3, prompt: 16, maxTokens: 4))
            let blocked2 = scheduler.plan()
            #expect(Self.assignmentIDs(blocked2) == [99])
            #expect(scheduler.fairWaitingBypasses[CBv2RequestID(1)] == 2)
            #expect(scheduler.waiting.map(\.id.raw) == [2, 3, 1])
            Self.confirm(scheduler, blocked2)

            try scheduler.enqueue(Self.request(4, prompt: 16, maxTokens: 4))
            let blocked3 = scheduler.plan()
            #expect(Self.assignmentIDs(blocked3) == [99])
            #expect(scheduler.waiting.map(\.id.raw) == [2, 3, 1, 4])
            #expect(scheduler.fairWaitingBypasses[CBv2RequestID(1)] == 2)
            Self.confirm(scheduler, blocked3)

            scheduler.finish(id: CBv2RequestID(99), reason: .length)
            var longAssigned = false
            var churnAssignedBeforeLong = false
            for _ in 0 ..< 12 {
                let plan = scheduler.plan()
                let assigned = Set(plan.assignments.map(\.id.raw))
                if assigned.contains(4), !longAssigned { churnAssignedBeforeLong = true }
                if assigned.contains(1) { longAssigned = true }
                Self.confirm(scheduler, plan)
                for (id, _) in plan.assignments {
                    guard let rec = scheduler.record(for: id),
                        rec.generatedTokenCount >= rec.request.maxTokens
                    else { continue }
                    scheduler.finish(id: id, reason: .length)
                }
            }
            #expect(longAssigned)
            #expect(!churnAssignedBeforeLong)
        }

        @Test func atCapOrProtectedWaiterBlocksShorterCandidateBehindIt() throws {
            let scheduler = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(maxWaitingBypasses: 1),
                    budget: 100, chunk: 100, maxConcurrent: 1))
            try scheduler.enqueue(Self.request(1, prompt: 4096, maxTokens: 4))
            try scheduler.enqueue(Self.request(2, prompt: 2048, maxTokens: 4))
            try scheduler.enqueue(Self.request(3, prompt: 16, maxTokens: 4))
            let ordered = SchedulerV2.fairOrderedWaiting(
                scheduler.waiting,
                bypasses: [CBv2RequestID(2): 1],
                maxBypasses: 1)
            #expect(ordered.rows.map(\.id.raw) == [1, 2, 3])
            #expect(ordered.passed.isEmpty)
        }

        @Test func rollbackAfterPrefillCompletingPlanRestoresServedTokens() throws {
            let scheduler = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(), budget: 100, chunk: 100, maxConcurrent: 4))
            try scheduler.enqueue(Self.request(10, prompt: 150, maxTokens: 4))
            let first = scheduler.plan()
            #expect(first.assignments.map(\.id.raw) == [10])
            #expect(first.assignments.map(\.numTokens) == [100])
            #expect(scheduler.fairPrefillServedTokens[CBv2RequestID(10)] == 100)
            let second = scheduler.plan()
            #expect(second.assignments.map(\.numTokens) == [50])
            #expect(scheduler.fairPrefillServedTokens.isEmpty)
            scheduler.rollback(second)
            #expect(scheduler.record(for: CBv2RequestID(10))?.numComputedTokens == 100)
            #expect(scheduler.fairPrefillServedTokens[CBv2RequestID(10)] == 100)
            #expect(scheduler.running.map(\.id.raw) == [10])
        }

        @Test func staleRollbackCannotTransferServiceToReusedID() throws {
            let scheduler = SchedulerV2(config: Self.config(
                policy: CBv2FairBatchPolicy(), budget: 16, chunk: 16))
            let original = try scheduler.enqueue(Self.request(1, prompt: 100))
            _ = scheduler.plan()
            let stale = scheduler.plan()
            scheduler.finish(id: original.id, reason: .cancelled)
            let replacement = try scheduler.enqueue(Self.request(1, prompt: 100))
            scheduler.rollback(stale)
            #expect(replacement.numComputedTokens == 0)
            #expect(scheduler.fairPrefillServedTokens.isEmpty)
            #expect(scheduler.fairWaitingBypasses.isEmpty)
            #expect(Self.assignmentIDs(scheduler.plan()) == [1])
        }

        @Test func finishingPromptPassesPartialCapOnlyUnderFairPolicy() throws {
            var parentConfig = Self.config(policy: nil, budget: 1024, chunk: 512, maxPartial: 1)
            parentConfig.finishingPromptsPassPartialCap = false
            let fairConfig = Self.config(
                policy: CBv2FairBatchPolicy(), budget: 1024, chunk: 512, maxPartial: 1)
            let parent = SchedulerV2(config: parentConfig)
            let fair = SchedulerV2(config: fairConfig)
            for scheduler in [parent, fair] {
                try scheduler.enqueue(Self.request(1, prompt: 2048, maxTokens: 8))
                let prefill = scheduler.plan()
                #expect(Self.assignmentIDs(prefill) == [1])
                #expect(prefill.assignments[0].numTokens == 512)
                try scheduler.enqueue(Self.request(2, prompt: 16, maxTokens: 4))
            }
            let parentSecond = parent.plan()
            #expect(Self.assignmentIDs(parentSecond) == [1])
            #expect(parent.record(for: CBv2RequestID(2))?.status == .waiting)
            let fairSecond = fair.plan()
            #expect(Self.assignmentIDs(fairSecond) == [1, 2])
            #expect(fairSecond.assignments.map(\.numTokens) == [512, 16])
            Self.confirm(fair, fairSecond)
            #expect(fair.record(for: CBv2RequestID(2))?.status == .running)
            #expect(fair.record(for: CBv2RequestID(2))?.generatedTokenCount == 1)
        }

        @Test func rollbackRestoresFairStateAndRepeatPlan() throws {
            let scheduler = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(), budget: 64, chunk: 16, maxConcurrent: 4))
            try scheduler.enqueue(Self.request(1, prompt: 100, maxTokens: 8))
            try scheduler.enqueue(Self.request(2, prompt: 100, maxTokens: 8))
            let snapshotServed = scheduler.fairPrefillServedTokens
            let snapshotBypasses = scheduler.fairWaitingBypasses
            let first = scheduler.plan()
            let firstCounts = first.assignments.map(\.numTokens)
            scheduler.rollback(first)
            #expect(scheduler.record(for: CBv2RequestID(1))?.numComputedTokens == 0)
            #expect(scheduler.record(for: CBv2RequestID(2))?.numComputedTokens == 0)
            #expect(scheduler.fairPrefillServedTokens == snapshotServed)
            #expect(scheduler.fairWaitingBypasses == snapshotBypasses)
            #expect(scheduler.waiting.isEmpty)
            let second = scheduler.plan()
            #expect(second.assignments.map(\.numTokens) == firstCounts)
            #expect(Self.assignmentIDs(second) == Self.assignmentIDs(first))
        }

        @Test func fairPolicyStillPreemptsSameVictimUnderCapacityPressure() throws {
            let capacity = FairBatchTestCapacity(tokenLimit: 20)
            let scheduler = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(), budget: 64, chunk: 16, maxConcurrent: 4),
                capacity: capacity)
            try scheduler.enqueue(Self.request(1, prompt: 10, maxTokens: 4, priority: 1))
            try scheduler.enqueue(Self.request(2, prompt: 10, maxTokens: 4, priority: 0))
            try scheduler.enqueue(Self.request(3, prompt: 10, maxTokens: 4, priority: 0))
            let plan = scheduler.plan()
            #expect(Self.assignmentIDs(plan).contains(1))
            #expect(Self.assignmentIDs(plan).contains(2))
            Self.confirm(scheduler, plan)
            let next = scheduler.plan()
            #expect(!next.preemptions.isEmpty)
            #expect(next.preemptions.contains(CBv2RequestID(2)))
            #expect(scheduler.record(for: CBv2RequestID(2))?.status == .preempted)
        }

        @Test func speculationPlannerRunsAfterFairDecodeFirstOrder() throws {
            let scheduler = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(), budget: 4, chunk: 4, maxConcurrent: 4))
            scheduler.speculationPlanner = { _ in 2 }
            try scheduler.enqueue(Self.request(1, prompt: 100, maxTokens: 4))
            let first = scheduler.plan()
            #expect(Self.assignmentIDs(first) == [1])
            Self.confirm(scheduler, first)
            scheduler.pause(CBv2RequestID(1))
            try scheduler.enqueue(Self.request(2, prompt: 2, maxTokens: 8))
            let second = scheduler.plan()
            #expect(Self.assignmentIDs(second) == [2])
            Self.confirm(scheduler, second)
            scheduler.resume(CBv2RequestID(1))
            let fairPlan = scheduler.plan()
            #expect(Self.assignmentIDs(fairPlan) == [2, 1])
            #expect(fairPlan.assignments.map(\.numTokens) == [3, 1])
            #expect(fairPlan.speculationFallbacks.isEmpty)
        }

        @Test func deadlineProjectionFailsClosedUnderFairPolicy() throws {
            let parent = SchedulerV2(
                config: Self.config(policy: nil, budget: 64, chunk: 16, maxPartial: 1))
            let fair = SchedulerV2(
                config: Self.config(
                    policy: CBv2FairBatchPolicy(), budget: 64, chunk: 16, maxPartial: 1))
            for scheduler in [parent, fair] {
                try scheduler.enqueue(Self.request(1, prompt: 64, maxTokens: 4))
            }
            let parentProjection = parent.firstTokenWorkProjection(for: CBv2RequestID(1))
            let fairProjection = fair.firstTokenWorkProjection(for: CBv2RequestID(1))
            guard case .bounded = parentProjection else {
                Issue.record("parent projection should schedule when supported")
                return
            }
            guard case .unbounded(let reason) = fairProjection else {
                Issue.record("fair projection must fail closed")
                return
            }
            #expect(reason == .unsupportedScheduler)
        }

        @Test func replayHarnessShowsFairnessGainsAndTokenParity() throws {
            var rows: [(Harness.Scenario, Harness.RunResult, Harness.RunResult)] = []
            for scenario in Harness.scenarios() {
                let (parent, fair) = Harness.runBothArms(scenario)
                rows.append((scenario, parent, fair))
                #expect(parent.completed == parent.requests, "\(scenario.name) parent completed")
                #expect(fair.completed == fair.requests, "\(scenario.name) fair completed")
                #expect(parent.violations.isEmpty, "\(scenario.name) parent violations")
                #expect(fair.violations.isEmpty, "\(scenario.name) fair violations")
                #expect(
                    parent.tokenSequences == fair.tokenSequences,
                    "\(scenario.name) must keep identical per-request tokens")
                switch scenario.name {
                case "skewed-burst":
                    let parentShort = max(
                        parent.ttftByID[2] ?? .max, parent.ttftByID[3] ?? .max,
                        parent.ttftByID[4] ?? .max)
                    let fairShort = max(
                        fair.ttftByID[2] ?? .max, fair.ttftByID[3] ?? .max,
                        fair.ttftByID[4] ?? .max)
                    #expect(fairShort < parentShort)
                    #expect(fairShort == 0)
                    #expect(fair.ttftByID[1]! <= parent.ttftByID[1]! + 1)
                    #expect(fair.ttftP50 < parent.ttftP50)
                    #expect(fair.ttftMean < parent.ttftMean)
                    #expect(fair.steps <= parent.steps)
                case "prefill-share":
                    #expect(fair.ttftP95 < parent.ttftP95)
                    #expect(fair.ttftMax < parent.ttftMax)
                case "resumed-prefill-decode":
                    #expect(fair.decodeGapMax < parent.decodeGapMax)
                case "poisson-mixed":
                    #expect(fair.ttftMean < parent.ttftMean)
                    #expect(fair.ttftP50 < parent.ttftP50)
                    #expect(fair.ttftP95 <= parent.ttftP95 * 11 / 10)
                    #expect(fair.ttftMax <= parent.ttftMax + 2)
                default:
                    break
                }
            }
            let receipt = Harness.writeReceiptIfRequested(rows)
            #expect(receipt.contains("skewed-burst"))
            #expect(receipt.contains("\"fair\""))
        }
    }

    final class FairBatchTestCapacity: CBv2StepCapacity, @unchecked Sendable {
        var tokenLimit: Int
        private(set) var reserved: [CBv2RequestID: Int] = [:]
        var totalReserved: Int { reserved.values.reduce(0, +) }

        init(tokenLimit: Int) { self.tokenLimit = tokenLimit }

        func reserve(id: CBv2RequestID, additionalTokens: Int) throws {
            guard totalReserved + additionalTokens <= tokenLimit else {
                throw CBv2KVError.capacityExhausted(
                    needed: additionalTokens, available: tokenLimit - totalReserved)
            }
            reserved[id, default: 0] += additionalTokens
        }

        func unreserve(id: CBv2RequestID, tokens: Int) {
            let value = max(0, (reserved[id] ?? 0) - tokens)
            if value == 0 { reserved.removeValue(forKey: id) } else { reserved[id] = value }
        }

        func releaseAll(id: CBv2RequestID) {
            reserved.removeValue(forKey: id)
        }

        func hasHeadroom(additionalTokens: Int) -> Bool {
            totalReserved + additionalTokens <= tokenLimit
        }
    }
}
