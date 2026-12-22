// Copyright © 2026 Eigen Labs.
//
// Arrival-order prefill (`CBv2SchedulerConfig.arrivalOrderShortPromptTokens`):
// long prompts one at a time in arrival order, short ones ahead of them, and
// every prompt cut exactly where it is cut alone. Pure scheduler bookkeeping.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2ArrivalOrderTests {
        /// Qwen4-35B-A3B's shapes: M5 Ultra on either grid, and the plain default.
        struct Shape: CustomTestStringConvertible, Sendable {
            let grid: Int
            let budget: Int
            let partials: Int
            var testDescription: String { "\(grid)/\(budget)/\(partials)" }
        }
        static let shapes = [
            Shape(grid: 2_048, budget: 6_208, partials: 3),
            Shape(grid: 4_096, budget: 12_288, partials: 3),
            Shape(grid: 4_096, budget: 4_096, partials: 1),
            Shape(grid: 2_048, budget: 6_208, partials: 1),
            // Beside other models: one 4,096-token cell a step.
            Shape(grid: 4_096, budget: 4_096, partials: 3),
        ]
        static let limit = CBv2SchedulerConfig.defaultArrivalOrderShortPromptTokens
        static let long = 131_188

        static func scheduler(
            _ shape: Shape, limit: Int? = limit, slots: Int = 8, spacing: Int = 2,
            capacity: CBv2StepCapacity? = nil, asksLedger: Bool = true
        ) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: slots, maxBatchedTokensPerStep: shape.budget,
                prefillChunkSize: 512, maxConcurrentPartialPrefills: shape.partials,
                maxWaiting: 512)
            config.arrivalOrderShortPromptTokens = limit
            config.arrivalOrderAsksLedger = asksLedger
            config.decodeStepsBetweenPrefillChunks = spacing
            // An answer's first turns are another rule (`CBv2ArrivalOrderFirstTurnsTests`).
            config.arrivalOrderFirstTurns = 0
            let scheduler = SchedulerV2(config: config, capacity: capacity)
            // As EngineV2 installs it for a company-invariant model.
            scheduler.fixedPrefillChunkGrid = shape.grid
            scheduler.disarmsSoloStripe = true
            return scheduler
        }

        static func cuts(_ tokens: Int, grid: Int) -> [Int] {
            stride(from: 0, to: tokens, by: grid).map { min(grid, tokens - $0) }
        }

        /// Runs a scheduler and records, per prompt, the plan and size of every
        /// cell and the plan of its first token.
        final class Run {
            let scheduler: SchedulerV2
            let grid: Int
            var step = 0
            var cells: [UInt64: [(step: Int, tokens: Int)]] = [:]
            var first: [UInt64: Int] = [:]
            var problems: [String] = []
            private var next: UInt64 = 0

            init(_ scheduler: SchedulerV2) {
                self.scheduler = scheduler
                grid = scheduler.fixedPrefillChunkGrid!
            }

            func add(_ tokens: Int, output: Int = 1, priority: Int = 0) throws -> UInt64 {
                next += 1
                try scheduler.enqueue(
                    CBv2Request(
                        id: CBv2RequestID(next), promptTokens: Array(repeating: 3, count: tokens),
                        maxTokens: output, priority: priority))
                return next
            }

            func cancel(_ id: UInt64) {
                scheduler.requestCancel(CBv2RequestID(id))
                scheduler.finish(id: CBv2RequestID(id), reason: .cancelled)
            }

            func left(_ id: UInt64) -> Int {
                scheduler.record(for: CBv2RequestID(id))?.remainingTokens ?? 0
            }

            @discardableResult
            func plan() -> CBv2StepPlan {
                let rows = scheduler.running + scheduler.waiting
                let before = Dictionary(
                    uniqueKeysWithValues: rows.map {
                        ($0.id, (left: $0.remainingTokens, decoding: $0.generatedTokenCount > 0))
                    })
                let queue = scheduler.waiting.map(\.id)
                let plan = scheduler.plan()
                var longs = 0
                var tokens = 0
                for (id, count) in plan.assignments {
                    tokens += count
                    guard let row = before[id], !row.decoding else { continue }
                    cells[id.raw, default: []].append((step, count))
                    if row.left > UnitTests.CBv2ArrivalOrderTests.limit { longs += 1 }
                }
                if scheduler.arrivalOrderShortLimit != nil, longs > 1 {
                    problems.append("plan \(step) reads \(longs) long prompts")
                }
                if tokens > scheduler.config.maxBatchedTokensPerStep + grid {
                    problems.append("plan \(step) carries \(tokens) tokens")
                }
                let kept = Set(scheduler.waiting.map(\.id))
                if scheduler.waiting.map(\.id) != queue.filter(kept.contains),
                    plan.preemptions.isEmpty
                {
                    problems.append("plan \(step) reordered the queue")
                }
                for (id, _) in plan.assignments {
                    guard let row = scheduler.record(for: id),
                        row.numComputedTokens == row.effectiveTokenCount
                    else { continue }
                    scheduler.markPendingSamples(ids: [id])
                    scheduler.recordSampled(id: id, token: 5)
                    if first[id.raw] == nil { first[id.raw] = step }
                    if row.generatedTokenCount >= row.request.maxTokens {
                        scheduler.finish(id: id, reason: .length)
                    }
                }
                step += 1
                return plan
            }

            func drain(limit: Int = 20_000) {
                let end = step + limit
                while scheduler.hasWork, step < end { plan() }
                if scheduler.hasWork { problems.append("work left after \(limit) plans") }
            }

            func steps(_ id: UInt64) -> [Int] { cells[id, default: []].map(\.step) }
            func sizes(_ id: UInt64) -> [Int] { cells[id, default: []].map(\.tokens) }
            func firstToken(_ id: UInt64) throws -> Int { try #require(first[id]) }
            func firstCell(_ id: UInt64) throws -> Int { try #require(steps(id).first) }
            func lastCell(_ id: UInt64) throws -> Int { try #require(steps(id).last) }
        }

        // MARK: Long prompts

        @Test(arguments: shapes)
        func longPromptsThatArriveTogetherAreReadOneAtATimeInOrder(_ shape: Shape) throws {
            let run = Run(Self.scheduler(shape))
            let ids = try (0 ..< 3).map { _ in try run.add(Self.long) }
            run.drain()
            #expect(run.problems.isEmpty)
            for (a, b) in zip(ids, ids.dropFirst()) {
                #expect(try run.firstToken(a) < run.firstToken(b))
            }
            #expect(run.first[ids[0]] == Self.cuts(Self.long, grid: shape.grid).count - 1)
            for id in ids { #expect(run.sizes(id) == Self.cuts(Self.long, grid: shape.grid)) }
        }

        @Test(arguments: shapes)
        func laterLongPromptsNeverDelayAnEarlierOne(_ shape: Shape) throws {
            let alone = Run(Self.scheduler(shape))
            let only = try alone.add(Self.long)
            alone.drain()

            let run = Run(Self.scheduler(shape))
            let first = try run.add(Self.long)
            for _ in 0 ..< 10 { run.plan() }
            let second = try run.add(Self.long)
            for _ in 0 ..< 10 { run.plan() }
            let third = try run.add(50_000)
            run.drain()
            #expect(run.problems.isEmpty)
            #expect(run.first[first] == alone.first[only])
            #expect(try run.firstToken(second) < run.firstToken(third))
        }

        /// Off, the three-partial shape reads all three side by side: the
        /// behaviour this policy replaces.
        @Test func offTheProfileReadsLongPromptsSideBySide() throws {
            let run = Run(Self.scheduler(Self.shapes[1], limit: nil))
            let ids = try (0 ..< 3).map { _ in try run.add(Self.long) }
            run.plan()
            #expect(ids.allSatisfy { run.steps($0) == [0] })
        }

        @Test func aResumedLongPromptFinishesBeforeTheOneThatStartedMeanwhile() throws {
            let run = Run(Self.scheduler(Self.shapes[1]))
            let a = try run.add(Self.long)
            let b = try run.add(Self.long)
            for _ in 0 ..< 5 { run.plan() }
            run.scheduler.pause(CBv2RequestID(a))
            for _ in 0 ..< 5 { run.plan() }
            #expect(run.sizes(b).count == 5)
            run.scheduler.resume(CBv2RequestID(a))
            run.drain()
            #expect(run.problems.isEmpty)
            #expect(try run.firstToken(a) < run.firstToken(b))
        }

        @Test func aStartedLongPromptFinishesBeforeAHigherPriorityOneStarts() throws {
            let run = Run(Self.scheduler(Self.shapes[1]))
            let low = try run.add(Self.long)
            run.plan()
            let high = try run.add(Self.long, priority: 5)
            run.drain()
            #expect(run.problems.isEmpty)
            #expect(try run.firstCell(high) > run.lastCell(low))
        }

        // MARK: Short prompts

        @Test(arguments: shapes, [22, 3_500, 4_118, 8_000, 16_000])
        func aShortPromptIsReadAtOnceBehindALongOne(_ shape: Shape, short: Int) throws {
            let run = Run(Self.scheduler(shape))
            let first = try run.add(Self.long)
            for _ in 0 ..< 8 { run.plan() }
            let arrived = run.step
            let quick = try run.add(short)
            run.drain()
            #expect(run.problems.isEmpty)
            let cells = Self.cuts(short, grid: shape.grid)
            #expect(run.sizes(quick) == cells)
            #expect(
                run.first[quick] == arrived + cells.count - 1, "no plan is spent on the long one")
            // The long prompt pays for the short one's cells and nothing else.
            #expect(
                run.first[first]
                    == Self.cuts(Self.long, grid: shape.grid).count + cells.count - 1)
        }

        @Test(arguments: shapes)
        func aShortPromptPassesLongOnesStillInTheQueue(_ shape: Shape) throws {
            let run = Run(Self.scheduler(shape))
            _ = try run.add(Self.long)
            run.plan()
            let waiting = try run.add(Self.long)
            _ = try run.add(60_000)
            let quick = try run.add(3_500)
            run.drain()
            #expect(run.problems.isEmpty)
            #expect(run.steps(quick).first == 1)
            #expect(try run.firstCell(waiting) > run.firstToken(quick))
        }

        /// With one partial prefill, short prompts that arrive together are read
        /// one after another, alone and ahead of a half-read long prompt: each
        /// starts beside the last cell of the one before. With three, they
        /// share every step.
        @Test func onePartialPrefillReadsShortPromptsOneAfterAnother() throws {
            let prompts = [2_375, 4_820, 9_276]
            let one = Self.shapes[3]
            for behindLong in [false, true] {
                let run = Run(Self.scheduler(one))
                let long = behindLong ? try run.add(Self.long) : nil
                if behindLong { for _ in 0 ..< 8 { run.plan() } }
                let arrived = run.step
                let ids = try prompts.map { try run.add($0) }
                run.drain()
                #expect(run.problems.isEmpty)
                var next = arrived
                for (id, tokens) in zip(ids, prompts) {
                    let cells = Self.cuts(tokens, grid: one.grid)
                    #expect(run.sizes(id) == cells)
                    #expect(run.steps(id) == Array(next ..< next + cells.count))
                    next += cells.count - 1
                }
                if let long {
                    #expect(run.sizes(long) == Self.cuts(Self.long, grid: one.grid))
                    #expect(try run.firstToken(long) > run.firstToken(ids[2]))
                }
            }
            let shared = Run(Self.scheduler(Self.shapes[0]))
            let ids = try prompts.map { try shared.add($0) }
            shared.plan()
            #expect(ids.allSatisfy { shared.steps($0) == [0] })
        }

        /// Without a competing long prompt, plans match those made with the
        /// policy off, plan for plan.
        @Test(arguments: shapes)
        func withoutACompetingLongPromptPlansAreUnchanged(_ shape: Shape) throws {
            for prompts in [[4_118, 4_118, 4_118], [900, 12_000, 4_118, 16_384], [Self.long]] {
                var plans: [[String]] = []
                for limit in [nil, Self.limit] {
                    let run = Run(Self.scheduler(shape, limit: limit))
                    for tokens in prompts { _ = try run.add(tokens, output: 12) }
                    var log: [String] = []
                    while run.scheduler.hasWork {
                        log.append(
                            run.plan().assignments.map { "\($0.id.raw):\($0.numTokens)" }.joined(
                                separator: " "))
                    }
                    #expect(run.problems.isEmpty)
                    plans.append(log)
                }
                #expect(plans[0] == plans[1])
            }
        }

        @Test func decodersKeepTheirTokensAndTheirSpacing() throws {
            let run = Run(Self.scheduler(Self.shapes[1]))
            let decoder = try run.add(100, output: 400)
            run.plan()
            let first = try run.add(Self.long)
            for _ in 0 ..< 6 { run.plan() }
            let quick = try run.add(4_118)
            for _ in 0 ..< 60 {
                let plan = run.plan()
                #expect(plan.assignments.contains { $0.id.raw == decoder && $0.numTokens == 1 })
            }
            #expect(run.problems.isEmpty)
            #expect(try run.firstCell(quick) <= 9, "after the decode-only plans already owed")
            let prompts = (run.steps(first) + run.steps(quick)).sorted()
            #expect(
                zip(prompts, prompts.dropFirst()).allSatisfy { $1 - $0 == 3 },
                "two decode-only plans between prompt cells, whichever prompt they belong to")
        }

        // MARK: No request waits forever

        /// Short prompts that never stop arriving. The long prompt still gets a
        /// cell after at most `limit` short tokens and the plan that crosses it.
        @Test(arguments: shapes)
        func aStreamOfShortPromptsCannotStopALongOne(_ shape: Shape) throws {
            for started in [true, false] {
                let run = Run(Self.scheduler(shape, slots: 6))
                var target: UInt64 = 0
                if started {
                    target = try run.add(Self.long)
                    run.plan()
                }
                for _ in 0 ..< 4 { _ = try run.add(4_118) }
                if !started { target = try run.add(Self.long) }
                while run.first[target] == nil, run.step < 2_000 {
                    while run.scheduler.waiting.count < 6 { _ = try run.add(4_118) }
                    run.plan()
                }
                #expect(run.problems.isEmpty)
                #expect(run.first[target] != nil)
                let steps = run.steps(target)
                let others = run.cells.filter { $0.key != target }.values.joined()
                func passed(_ range: Range<Int>) -> Int {
                    others.filter { range.contains($0.step) }.reduce(0) { $0 + $1.tokens }
                }
                for (a, b) in zip(steps, steps.dropFirst()) {
                    #expect(passed(a ..< b) <= Self.limit + shape.budget)
                }
                // Before its first cell, short prompts already started finish too.
                let start = try run.firstCell(target)
                #expect(passed(0 ..< start) <= Self.limit + 3 * shape.budget)
            }
        }

        /// Slots, not cells, are scarce: a waiting long prompt takes the next
        /// free one although short prompts keep arriving.
        @Test func aFullSetsNextSlotGoesInArrivalOrder() throws {
            let run = Run(Self.scheduler(Self.shapes[1], slots: 3))
            for output in [30, 60, 90] { _ = try run.add(100, output: output) }
            run.plan()
            let first = try run.add(Self.long, output: 5)
            for _ in 0 ..< 20 { _ = try run.add(100, output: 30) }
            while run.steps(first).isEmpty, run.step < 200 { run.plan() }
            #expect(run.problems.isEmpty)
            #expect(try run.firstCell(first) <= 32)
        }

        /// Short prompts may pass a waiting long one only while a slot is left
        /// for it, or their answers would keep it out.
        @Test func shortPromptsLeaveALongOneTheLastSlot() throws {
            let run = Run(Self.scheduler(Self.shapes[1], slots: 3, spacing: 0))
            _ = try run.add(100, output: 500)
            run.plan()
            let first = try run.add(Self.long, output: 5)
            let shorts = try (0 ..< 6).map { _ in try run.add(100, output: 400) }
            for _ in 0 ..< 4 { run.plan() }
            #expect(run.problems.isEmpty)
            #expect(shorts.map { run.steps($0).isEmpty } == [false, true, true, true, true, true])
            #expect(try run.firstCell(first) == 2)
        }

        @Test func aShortPromptThatCannotRunDoesNotHoldTheLongOne() throws {
            // Every slot is taken: one by the long prompt, two by decoders.
            let run = Run(Self.scheduler(Self.shapes[1], slots: 3, spacing: 0))
            for _ in 0 ..< 2 { _ = try run.add(100, output: 500) }
            run.plan()
            let first = try run.add(Self.long)
            run.plan()
            _ = try run.add(100)
            for _ in 0 ..< 10 { run.plan() }
            #expect(run.steps(first) == Array(1 ... 11))
        }

        @Test func aShortPromptWithoutRoomDoesNotHoldTheLongOne() throws {
            for honest in [true, false] {
                let capacity = Capacity(tokens: Self.long + 100, honest: honest)
                let run = Run(Self.scheduler(Self.shapes[2], capacity: capacity))
                let first = try run.add(Self.long)
                run.plan()
                capacity.held = capacity.tokens  // nothing else fits until the long prompt is done
                capacity.exempt = CBv2RequestID(first)
                let quick = try run.add(4_118)
                let cells = Self.cuts(Self.long, grid: 4_096).count
                while run.first[first] == nil, run.step < 100 { run.plan() }
                #expect(run.first[first] != nil)
                // A ledger that promises room it then refuses costs one plan.
                #expect(try run.lastCell(first) <= cells + (honest ? -1 : 0))
                #expect(run.steps(quick).isEmpty)
                capacity.held = 0
                run.drain()
                #expect(run.problems.isEmpty)
                #expect(run.first[quick] != nil)
            }
        }

        // MARK: Cancellation and rollback

        @Test(arguments: shapes)
        func cancellingAnyPromptHandsItsTurnOn(_ shape: Shape) throws {
            for victim in 0 ..< 4 {
                let run = Run(Self.scheduler(shape))
                let ids = [
                    try run.add(Self.long), try run.add(Self.long), try run.add(60_000),
                ]
                for _ in 0 ..< 5 { run.plan() }
                let quick = try run.add(12_000)
                run.plan()
                let all = ids + [quick]
                run.cancel(all[victim])
                let at = run.step
                run.plan()
                #expect(run.cells.values.contains { $0.contains { $0.step == at } }, "no idle plan")
                run.drain()
                #expect(run.problems.isEmpty)
                let rest = all.indices.filter { $0 != victim }.map { all[$0] }
                #expect(rest.allSatisfy { run.first[$0] != nil })
                let order = try ids.filter { $0 != all[victim] }.map { try run.firstToken($0) }
                #expect(order == order.sorted())
                #expect(
                    run.sizes(all[victim]).reduce(0, +)
                        < [Self.long, Self.long, 60_000, 12_000][victim])
            }
        }

        @Test func rollingAPlanBackRestoresWhoseTurnItIs() throws {
            let scheduler = Self.scheduler(Self.shapes[2])
            let run = Run(scheduler)
            _ = try run.add(Self.long)
            run.plan()
            for _ in 0 ..< 8 { _ = try run.add(4_000) }
            for _ in 0 ..< 14 {
                let before = scheduler.arrivalOrderPassedTokens
                let queue = scheduler.waiting.map(\.id)
                let plan = scheduler.plan()
                scheduler.rollback(plan)
                #expect(scheduler.arrivalOrderPassedTokens == before)
                let again = scheduler.plan()
                #expect(plan.assignments.map(\.id) == again.assignments.map(\.id))
                #expect(plan.assignments.map(\.numTokens) == again.assignments.map(\.numTokens))
                scheduler.rollback(again)
                #expect(Set(queue).isSuperset(of: scheduler.waiting.map(\.id)))
                run.plan()
            }
            run.drain()
            #expect(run.problems.isEmpty)
        }

        // MARK: Everything at once

        /// Random arrivals, lengths, priorities, pauses and cancels. Every
        /// request that is not cancelled finishes, with the cuts it has alone.
        @Test(arguments: shapes, 0 ..< 12)
        func everyPromptFinishesWithItsOwnCuts(_ shape: Shape, seed: Int) throws {
            var random = CBv2SchedSplitMix64(seed: UInt64(seed) &* 7_919 &+ 1)
            let run = Run(Self.scheduler(shape, slots: Int.random(in: 2 ... 8, using: &random)))
            var prompts: [UInt64: Int] = [:]
            var cancelled: Set<UInt64> = []
            var paused: [UInt64] = []
            for _ in 0 ..< 400 {
                if Int.random(in: 0 ..< 12, using: &random) == 0, prompts.count < 40 {
                    let tokens =
                        Bool.random(using: &random)
                        ? Int.random(in: 1 ... 9_000, using: &random)
                        : Int.random(in: 9_001 ... 90_000, using: &random)
                    let id = try run.add(
                        tokens, output: Int.random(in: 1 ... 40, using: &random),
                        priority: Int.random(in: 0 ..< 10, using: &random) == 0 ? 1 : 0)
                    prompts[id] = tokens
                }
                let live = (run.scheduler.running + run.scheduler.waiting).map(\.id.raw)
                switch Int.random(in: 0 ..< 60, using: &random) {
                case 0:
                    if let id = live.randomElement(using: &random) {
                        run.cancel(id)
                        cancelled.insert(id)
                    }
                case 1:
                    if let id = live.randomElement(using: &random) {
                        run.scheduler.pause(CBv2RequestID(id))
                        paused.append(id)
                    }
                case 2:
                    if let id = paused.popLast() { run.scheduler.resume(CBv2RequestID(id)) }
                default: break
                }
                run.plan()
            }
            for id in paused { run.scheduler.resume(CBv2RequestID(id)) }
            run.drain()
            #expect(run.problems.isEmpty)
            for (id, tokens) in prompts where !cancelled.contains(id) {
                #expect(run.first[id] != nil)
                #expect(run.sizes(id) == Self.cuts(tokens, grid: shape.grid))
            }
        }

        // MARK: Scope

        @Test func theSwitchParses() {
            let parse = { CBv2SchedulerConfig.arrivalOrderShortPromptTokens(environment: $0) }
            let key = "DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL"
            #expect(parse([:]) == nil)
            for on in ["1", " On ", "true", "YES"] { #expect(parse([key: on]) == Self.limit) }
            #expect(parse([key: "8192"]) == 8_192)
            for off in ["", "0", "off", "false", "2", "1023", "131073", "-1", "8k"] {
                #expect(parse([key: off]) == nil)
            }
        }

        @Test func itNeedsTheCompanyInvariantGrid() {
            let shape = Self.shapes[1]
            #expect(Self.scheduler(shape).arrivalOrderShortLimit == Self.limit)
            #expect(Self.scheduler(shape, limit: 1_024).arrivalOrderShortLimit == shape.grid)
            #expect(Self.scheduler(shape, limit: nil).arrivalOrderShortLimit == nil)
            let partitionDependent = Self.scheduler(shape)
            partitionDependent.disarmsSoloStripe = false
            #expect(partitionDependent.arrivalOrderShortLimit == nil)
            let ungridded = Self.scheduler(shape)
            ungridded.fixedPrefillChunkGrid = nil
            #expect(ungridded.arrivalOrderShortLimit == nil)
        }

        /// The first-token projection models neither the turns nor the passing,
        /// so it declines while they matter and is unchanged otherwise.
        @Test func theProjectionDeclinesOnlyWhileALongPromptCompetes() throws {
            let scheduler = Self.scheduler(Self.shapes[2], spacing: 0)
            let run = Run(scheduler)
            let first = CBv2RequestID(try run.add(Self.long))
            guard case .bounded = scheduler.firstTokenWorkProjection(for: first) else {
                Issue.record("a lone prompt keeps its forecast")
                return
            }
            let second = CBv2RequestID(try run.add(4_000))
            for id in [first, second] {
                #expect(
                    scheduler.firstTokenWorkProjection(for: id)
                        == .unbounded(reason: .unsupportedScheduler))
            }
        }

        final class Capacity: CBv2StepCapacity {
            let tokens: Int
            let honest: Bool
            var held = 0
            var exempt: CBv2RequestID?

            init(tokens: Int, honest: Bool) {
                self.tokens = tokens
                self.honest = honest
            }

            func reserve(id: CBv2RequestID, additionalTokens: Int) throws {
                guard id != exempt, held + additionalTokens > tokens else { return }
                throw CBv2KVError.capacityExhausted(needed: additionalTokens, available: 0)
            }
            func unreserve(id: CBv2RequestID, tokens: Int) {}
            func releaseAll(id: CBv2RequestID) {}
            func hasHeadroom(additionalTokens: Int) -> Bool {
                !honest || held + additionalTokens <= tokens
            }
        }
    }
}
