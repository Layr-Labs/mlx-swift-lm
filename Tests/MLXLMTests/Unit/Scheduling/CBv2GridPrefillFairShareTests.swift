// Copyright © 2026 Eigen Labs.
//
// Fixed-grid prefill fair share (`DARKBLOOM_CBV2_GRID_PREFILL_FAIR_SHARE`):
// pure scheduler bookkeeping, checked against itself and against the parent
// plan. No model, KV backend or GPU required.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// Opt-in least-served grid-slice rotation on the company-invariant fixed
    /// prefill grid (Qwen4 A3B multirow geometry: grid cell == step budget).
    @Suite("Fixed-grid prefill fair share")
    struct CBv2GridPrefillFairShareTests {
        static let key = "DARKBLOOM_CBV2_GRID_PREFILL_FAIR_SHARE"

        private final class Ledger: CBv2StepCapacity {
            var balance = 0
            func reserve(id: CBv2RequestID, additionalTokens: Int) throws { balance += additionalTokens }
            func unreserve(id: CBv2RequestID, tokens: Int) { balance -= tokens }
            func releaseAll(id: CBv2RequestID) { Issue.record("Unexpected preemption") }
            func hasHeadroom(additionalTokens: Int) -> Bool { true }
        }

        @Test func selectorOwnsExactlyOneArm() {
            typealias Arm = CBv2SchedulerConfig.SchedulerPolicy
            let key = "DARKBLOOM_CBV2_SCHEDULER_POLICY"
            let legacy = [Self.key: "1", CBv2FairBatchPolicy.environmentKey: "yes"]
            #expect(Arm.resolved(environment: legacy) == .current)
            for name in ["current", "mixed", "grid", "fairbatch", "bad"] {
                var env = legacy
                env[key] = name
                #expect(Arm.resolved(environment: env) == (Arm(rawValue: name) ?? .current))
            }
        }

        @Test func cold50KTrioAndB1KeepCutsAndDebitOnce() throws {
            for arm in [CBv2SchedulerConfig.SchedulerPolicy.current, .mixed, .grid, .fairbatch] {
                for (count, budget) in [(1, 6208), (3, 6208), (3, 2048)] {
                    var config = CBv2SchedulerConfig(
                        maxConcurrentRequests: 3, maxBatchedTokensPerStep: budget,
                        prefillChunkSize: 2048, soloPrefillStripeTokens: 2048,
                        maxConcurrentPartialPrefills: 3, maxWaiting: 8)
                    config.schedulerPolicy = arm
                    let ledger = Ledger()
                    let scheduler = SchedulerV2(config: config, capacity: ledger)
                    scheduler.fixedPrefillChunkGrid = 2048
                    scheduler.disarmsSoloStripe = true
                    for id in 1 ... count {
                        try scheduler.enqueue(Self.request(UInt64(id), prompt: 50_070))
                    }
                    var cuts = [[Int]](repeating: [], count: count)
                    var last = [Int](repeating: -1, count: count)
                    var charged = 0
                    for turn in 0 ..< (25 * count) {
                        if cuts.allSatisfy({ $0.count == 25 }) { break }
                        let plan = scheduler.plan()
                        if turn == 0, arm != .current {
                            scheduler.rollback(plan)
                            scheduler.rollback(plan)
                            #expect(ledger.balance == 0)
                        }
                        let work = turn == 0 && arm != .current ? scheduler.plan() : plan
                        if turn == 0, count == 3, arm != .current {
                            let packed = budget == 6208 && arm != .grid
                            #expect(work.assignments.count == (packed ? 3 : 1))
                        }
                        for (id, n) in work.assignments {
                            charged += n
                            let index = Int(id.raw) - 1
                            if n == 1 { continue }
                            if arm != .current { #expect(turn - last[index] <= count) }
                            last[index] = turn
                            cuts[index].append(n)
                        }
                        #expect(ledger.balance == charged)
                        Self.confirm(scheduler, work)
                    }
                    for row in cuts { #expect(row == Array(repeating: 2048, count: 24) + [918]) }
                }
            }
        }

        static func scheduler(
            fairShare: Bool,
            grid: Int = 16,
            budget: Int? = nil,
            cap: Int? = 1,
            maxConcurrentRequests: Int = 8,
            armFixedGrid: Bool = true,
            finishingClaim: Bool = false
        ) -> SchedulerV2 {
            let stepBudget = budget ?? grid
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: maxConcurrentRequests,
                maxBatchedTokensPerStep: stepBudget,
                prefillChunkSize: 4,
                soloPrefillStripeTokens: grid,
                maxConcurrentPartialPrefills: cap,
                maxWaiting: 64)
            config.fixedGridPrefillFairShare = fairShare
            config.finishingPromptsClaimUnderFixedGrid = finishingClaim
            let scheduler = SchedulerV2(config: config)
            if armFixedGrid {
                scheduler.fixedPrefillChunkGrid = grid
                scheduler.disarmsSoloStripe = true
            }
            return scheduler
        }

        static func request(
            _ id: UInt64,
            prompt: Int,
            maxTokens: Int = 64,
            prefixCacheEnabled: Bool = false,
            cacheSalt: String? = nil
        ) -> CBv2Request {
            CBv2Request(
                id: CBv2RequestID(id), promptTokens: Array(repeating: 3, count: prompt),
                maxTokens: maxTokens, cacheSalt: cacheSalt,
                prefixCacheEnabled: prefixCacheEnabled)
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

        static func signature(_ plan: CBv2StepPlan) -> [String] {
            plan.assignments.map { "\($0.id.raw):\($0.numTokens)" }
        }

        struct ReplayMetrics {
            var steps = 0
            var promptChunks: [UInt64: [Int]] = [:]
            var firstSliceStep: [UInt64: Int] = [:]
            var promptDoneStep: [UInt64: Int] = [:]
            var maxSliceGap: [UInt64: Int] = [:]
            var perStep: [[(id: UInt64, tokens: Int)]] = []
            var promptTokens: [UInt64: Int] = [:]

            var maxFirstSliceStep: Int { firstSliceStep.values.max() ?? 0 }
            var meanPromptDoneStep: Double {
                guard !promptDoneStep.isEmpty else { return 0 }
                return Double(promptDoneStep.values.reduce(0, +)) / Double(promptDoneStep.count)
            }
            var maxPromptDoneStep: Int { promptDoneStep.values.max() ?? 0 }
            var maxGap: Int { maxSliceGap.values.max() ?? 0 }
        }

        /// Deterministic arrival/step replay over the real `SchedulerV2`.
        static func replay(
            fairShare: Bool,
            arrivals: [(step: Int, id: UInt64, prompt: Int)],
            maxSteps: Int = 64,
            configure: (SchedulerV2) -> Void = { _ in }
        ) throws -> ReplayMetrics {
            let scheduler = Self.scheduler(fairShare: fairShare)
            configure(scheduler)
            var metrics = ReplayMetrics()
            let promptLengths = Dictionary(
                uniqueKeysWithValues: arrivals.map { ($0.id, $0.prompt) })
            var lastSliceStep: [UInt64: Int] = [:]
            for step in 1 ... maxSteps {
                for event in arrivals where event.step == step {
                    try scheduler.enqueue(Self.request(event.id, prompt: event.prompt))
                }
                if scheduler.running.isEmpty, scheduler.waiting.isEmpty,
                    arrivals.allSatisfy({ $0.step < step })
                {
                    break
                }
                let plan = scheduler.plan()
                metrics.steps = step
                for (id, count) in plan.assignments {
                    guard let rec = scheduler.record(for: id) else { continue }
                    let raw = id.raw
                    let promptEnd = promptLengths[raw] ?? 0
                    let end = rec.numComputedTokens
                    let start = end - count
                    let promptCount = max(0, min(end, promptEnd) - start)
                    if promptCount > 0 {
                        metrics.promptChunks[raw, default: []].append(promptCount)
                        metrics.promptTokens[raw, default: 0] += promptCount
                        if metrics.firstSliceStep[raw] == nil {
                            metrics.firstSliceStep[raw] = step
                        }
                        if let last = lastSliceStep[raw] {
                            metrics.maxSliceGap[raw] = max(
                                metrics.maxSliceGap[raw] ?? 0, step - last)
                        }
                        lastSliceStep[raw] = step
                    }
                    if metrics.promptDoneStep[raw] == nil, end >= promptEnd, promptCount > 0 {
                        metrics.promptDoneStep[raw] = step
                    }
                }
                Self.confirm(scheduler, plan)
                let allPrompted = promptLengths.keys.allSatisfy {
                    metrics.promptDoneStep[$0] != nil
                }
                if allPrompted, arrivals.allSatisfy({ $0.step <= step }) { break }
            }
            return metrics
        }

        @Test func switchParsesOnlyOnWordsAndDefaultsOff() {
            for on in ["1", "on", "true", "yes", " ON "] {
                #expect(CBv2SchedulerConfig.gridPrefillFairShareOn(environment: [Self.key: on]))
            }
            for off in ["0", "off", "false", "no", "", "2"] {
                #expect(!CBv2SchedulerConfig.gridPrefillFairShareOn(environment: [Self.key: off]))
            }
            #expect(!CBv2SchedulerConfig.gridPrefillFairShareOn(environment: [:]))
            #expect(
                CBv2SchedulerConfig().fixedGridPrefillFairShare
                    == CBv2SchedulerConfig.envFixedGridPrefillFairShare)
        }

        /// Replay: a long prompt no longer parks a waiting short prompt behind
        /// its whole remainder. Parent waits for all 10 long-prompt cells before
        /// the 2-cell waiter starts; fair share interleaves cells, finishing the
        /// 2-cell prompt at step 5 instead of step 12 and the 3-cell at step 8
        /// instead of step 15, with identical per-row chunk sequences and the
        /// same total prompt tokens and replay length.
        @Test func replayInterleavesGridCellsWithoutChangingPerRowChunks() throws {
            let arrivals: [(step: Int, id: UInt64, prompt: Int)] = [
                (1, 1, 160), (2, 2, 32), (3, 3, 48),
            ]
            let off = try Self.replay(fairShare: false, arrivals: arrivals)
            let on = try Self.replay(fairShare: true, arrivals: arrivals)
            let tenCells = Array(repeating: 16, count: 10)
            #expect(off.promptChunks[1] == tenCells)
            #expect(on.promptChunks[1] == tenCells)
            #expect(off.promptChunks[2] == [16, 16])
            #expect(on.promptChunks[2] == [16, 16])
            #expect(off.promptChunks[3] == [16, 16, 16])
            #expect(on.promptChunks[3] == [16, 16, 16])
            #expect(off.firstSliceStep == [1: 1, 2: 11, 3: 13])
            #expect(on.firstSliceStep == [1: 1, 2: 2, 3: 3])
            #expect(off.promptDoneStep == [1: 10, 2: 12, 3: 15])
            #expect(on.promptDoneStep == [1: 15, 2: 5, 3: 8])
            #expect(abs(off.meanPromptDoneStep - 37.0 / 3.0) < 1e-9)
            #expect(abs(on.meanPromptDoneStep - 28.0 / 3.0) < 1e-9)
            #expect(off.steps == 15)
            #expect(on.steps == 15)
            #expect(off.promptTokens.values.reduce(0, +) == 240)
            #expect(on.promptTokens.values.reduce(0, +) == 240)
            #expect(off.maxFirstSliceStep == 13)
            #expect(on.maxFirstSliceStep == 3)
            // A live prompt row waits at most the number of live prompt rows
            // behind its own previous slice (3 here).
            #expect(on.maxGap <= 3)
            #expect(off.maxGap == 1)
            #expect(on.maxPromptDoneStep == off.maxPromptDoneStep)
        }

        /// A running decode row keeps its tokens (including a speculation
        /// width) before a waiting prompt's turn; only prompt rows rotate.
        @Test func decodeTokensAndSpeculationWidthArePreserved() throws {
            func run(fairShare: Bool) throws -> (step3: [String], dTokens: [Int]) {
                let scheduler = Self.scheduler(fairShare: fairShare)
                let decode = Self.request(1, prompt: 8)
                try scheduler.enqueue(decode)
                let first = scheduler.plan()
                Self.confirm(scheduler, first)
                #expect(Self.signature(first) == ["1:8"])
                let long = Self.request(2, prompt: 64)
                try scheduler.enqueue(long)
                let second = scheduler.plan()
                #expect(second.assignments.first?.id == decode.id)
                #expect(second.assignments.first?.numTokens == 1)
                Self.confirm(scheduler, second)
                let short = Self.request(3, prompt: 16)
                try scheduler.enqueue(short)
                scheduler.speculationPlanner = { rec in rec.isDecodeReady ? 1 : 0 }
                let third = scheduler.plan()
                return (Self.signature(third), [third.assignments.first?.numTokens ?? 0])
            }
            let off = try run(fairShare: false)
            let on = try run(fairShare: true)
            #expect(off.step3 == ["1:2", "2:16"])
            #expect(on.step3 == ["1:2", "3:16"])
            #expect(off.dTokens == [2])
            #expect(on.dTokens == [2])
        }

        /// Off restores the parent plan: with the switch off no rotation
        /// happens and the earliest running prompt row keeps every cell.
        @Test func offKeepsTheParentPlan() throws {
            let scheduler = Self.scheduler(fairShare: false)
            try scheduler.enqueue(Self.request(1, prompt: 48))
            try scheduler.enqueue(Self.request(2, prompt: 32))
            var steps: [[String]] = []
            for _ in 0 ..< 5 {
                let plan = scheduler.plan()
                steps.append(Self.signature(plan))
                Self.confirm(scheduler, plan)
            }
            #expect(
                steps == [
                    ["1:16"], ["1:16"], ["1:16"], ["1:1", "2:16"], ["1:1", "2:16"],
                ])
            #expect(scheduler.gridPrefillFairShareServed.isEmpty)
        }

        /// Only plain-text company-invariant grid rows rotate. Unsupported
        /// rows and geometries keep the parent plan byte for byte.
        @Test func unsupportedRowsAndGeometryKeepParentPlan() throws {
            func plans(
                fairShare: Bool,
                budget: Int? = nil,
                finishingClaim: Bool = false,
                salt: Bool = false
            ) throws -> [[String]] {
                let scheduler = Self.scheduler(
                    fairShare: fairShare, budget: budget, finishingClaim: finishingClaim)
                try scheduler.enqueue(
                    Self.request(
                        1, prompt: 64, prefixCacheEnabled: salt, cacheSalt: salt ? "salt" : nil))
                try scheduler.enqueue(
                    Self.request(
                        2, prompt: 32, prefixCacheEnabled: salt, cacheSalt: salt ? "salt" : nil))
                var result: [[String]] = []
                for _ in 0 ..< 4 {
                    let plan = scheduler.plan()
                    result.append(Self.signature(plan))
                    Self.confirm(scheduler, plan)
                }
                return result
            }
            let parent = try plans(fairShare: false)
            #expect(try plans(fairShare: true) != parent)
            // Prefix-cache eligibility marker: demanded short checkpoints.
            #expect(try plans(fairShare: true, salt: true) == plans(fairShare: false, salt: true))
            // Grid smaller than the step budget (parent packs more than one cell).
            #expect(try plans(fairShare: true, budget: 32) == plans(fairShare: false, budget: 32))
            // Not a company-invariant grid.
            func noGridPlans(fairShare: Bool) throws -> [[String]] {
                let scheduler = Self.scheduler(fairShare: fairShare)
                scheduler.disarmsSoloStripe = false
                try scheduler.enqueue(Self.request(1, prompt: 64))
                try scheduler.enqueue(Self.request(2, prompt: 32))
                var result: [[String]] = []
                for _ in 0 ..< 4 {
                    let plan = scheduler.plan()
                    result.append(Self.signature(plan))
                    Self.confirm(scheduler, plan)
                }
                return result
            }
            #expect(try noGridPlans(fairShare: true) == noGridPlans(fairShare: false))
            // Fixed-grid finishing claim owns the turn instead.
            func claimPlans(fairShare: Bool) throws -> [[String]] {
                let scheduler = Self.scheduler(fairShare: fairShare, finishingClaim: true)
                try scheduler.enqueue(Self.request(1, prompt: 64))
                try scheduler.enqueue(Self.request(2, prompt: 5))
                var result: [[String]] = []
                for _ in 0 ..< 3 {
                    let plan = scheduler.plan()
                    result.append(Self.signature(plan))
                    Self.confirm(scheduler, plan)
                }
                return result
            }
            #expect(try claimPlans(fairShare: true) == claimPlans(fairShare: false))
        }

        /// Rollback returns the slice count it advanced and restores waiting
        /// order, so the next plan selects the same owner.
        @Test func rollbackRestoresSliceAccountingAndWaitingOrder() throws {
            let scheduler = Self.scheduler(fairShare: true)
            let a = try scheduler.enqueue(Self.request(1, prompt: 48))
            let b = try scheduler.enqueue(Self.request(2, prompt: 32))
            let c = try scheduler.enqueue(Self.request(3, prompt: 32))
            let first = scheduler.plan()
            #expect(Self.signature(first) == ["1:16"])
            #expect(scheduler.gridPrefillFairShareServed[a.arrivalSeq] == 1)
            #expect(scheduler.waiting.map(\.id) == [b.id, c.id])
            scheduler.rollback(first)
            #expect(scheduler.gridPrefillFairShareServed[a.arrivalSeq] == nil)
            #expect(scheduler.record(for: a.id)?.numComputedTokens == 0)
            let second = scheduler.plan()
            #expect(Self.signature(second) == ["1:16"])
            #expect(scheduler.gridPrefillFairShareServed[a.arrivalSeq] == 1)
            #expect(scheduler.waiting.map(\.id) == [b.id, c.id])
            scheduler.rollback(second)
            Self.confirm(scheduler, scheduler.plan())
            let third = scheduler.plan()
            #expect(Self.signature(third) == ["2:16"])
            scheduler.rollback(third)
            let retried = scheduler.plan()
            #expect(Self.signature(retried) == ["2:16"])
        }

        /// Request-id reuse never inherits a finished row's slice count.
        @Test func requestIDReuseStartsAtZeroSlices() throws {
            let scheduler = Self.scheduler(fairShare: true)
            let first = try scheduler.enqueue(Self.request(1, prompt: 32))
            let firstPlan = scheduler.plan()
            Self.confirm(scheduler, firstPlan)
            #expect(scheduler.gridPrefillFairShareServed[first.arrivalSeq] == 1)
            scheduler.finish(id: first.id, reason: .cancelled)
            let replacement = try scheduler.enqueue(Self.request(1, prompt: 48))
            #expect(replacement.arrivalSeq != first.arrivalSeq)
            let plan = scheduler.plan()
            #expect(plan.assignments.first?.id == replacement.id)
            #expect(scheduler.gridPrefillFairShareServed[first.arrivalSeq] == nil)
            #expect(scheduler.gridPrefillFairShareServed[replacement.arrivalSeq] == 1)
        }

        /// The first-token deadline projection refuses to forecast under the
        /// switch, so deadline-constrained submits fail closed.
        @Test func firstTokenProjectionRefusesUnderTheSwitch() throws {
            let scheduler = Self.scheduler(fairShare: true)
            let request = Self.request(1, prompt: 32)
            try scheduler.enqueue(request)
            let projection = scheduler.firstTokenWorkProjection(for: request.id)
            var refused = false
            if case .unbounded(reason: .unsupportedScheduler) = projection { refused = true }
            #expect(refused)
        }

        /// Every cell boundary stays on the company-invariant grid and no
        /// prompt starves: a 3-row round-robin completes all prompts in the
        /// same number of cells as the sum of their grid partitions.
        @Test func roundRobinIsStarvationFreeAndKeepsGridCuts() throws {
            let scheduler = Self.scheduler(fairShare: true)
            for (id, prompt) in [(1, 80), (2, 48), (3, 32)] {
                try scheduler.enqueue(Self.request(UInt64(id), prompt: prompt))
            }
            let promptLengths: [UInt64: Int] = [1: 80, 2: 48, 3: 32]
            var chunks: [UInt64: [Int]] = [:]
            var slices: [UInt64: [Int]] = [:]
            var steps = 0
            for step in 1 ... 12 {
                let plan = scheduler.plan()
                steps = step
                for (id, count) in plan.assignments {
                    guard let rec = scheduler.record(for: id) else { continue }
                    let end = rec.numComputedTokens
                    let start = end - count
                    if start < promptLengths[id.raw] ?? 0 {
                        chunks[id.raw, default: []].append(count)
                        slices[id.raw, default: []].append(step)
                        #expect(start % 16 == 0)
                    }
                }
                Self.confirm(scheduler, plan)
                if chunks[1]?.reduce(0, +) == 80, chunks[2]?.reduce(0, +) == 48,
                    chunks[3]?.reduce(0, +) == 32
                {
                    break
                }
            }
            #expect(steps == 10)
            #expect(chunks[1] == [16, 16, 16, 16, 16])
            #expect(chunks[2] == [16, 16, 16])
            #expect(chunks[3] == [16, 16])
            for (_, rowSlices) in slices {
                for (lhs, rhs) in zip(rowSlices, rowSlices.dropFirst()) {
                    #expect(rhs - lhs <= 3)
                }
            }
        }
    }
}
