// Copyright © 2026 Eigen Labs.
//
// More decode-only steps for an answer that has just begun while a long prompt
// is read (`CBv2SchedulerConfig.arrivalOrderFirstTurns`): short answers finish
// early, the long prompt pays a bounded share, a waiting short prompt still goes
// first, and every prompt is cut as before. Pure scheduler bookkeeping, where a
// decode step writes one token.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2ArrivalOrderFirstTurnsTests {
        typealias Order = CBv2ArrivalOrderTests
        typealias Run = CBv2ArrivalOrderTests.Run
        /// Qwen4-35B-A3B on an M5 Ultra: beside other models, and alone.
        static let cases = [
            (shape: Order.Shape(grid: 4_096, budget: 4_096, partials: 3), spacing: 1),
            (shape: Order.Shape(grid: 2_048, budget: 6_208, partials: 3), spacing: 2),
        ]

        static func run(_ index: Int, turns: Int) -> Run {
            var config = Order.scheduler(cases[index].shape, spacing: cases[index].spacing).config
            config.arrivalOrderFirstTurns = turns
            let scheduler = SchedulerV2(config: config)
            scheduler.fixedPrefillChunkGrid = cases[index].shape.grid
            scheduler.disarmsSoloStripe = true
            return Run(scheduler)
        }

        /// Plans until `long` has its first token. Returns the cells of it that
        /// were read when each request in `watched` ended, and the plans it took.
        static func read(_ long: UInt64, watching watched: [UInt64], _ run: Run) -> (
            cells: [UInt64: Int], plans: Int
        ) {
            var ended: [UInt64: Int] = [:]
            let start = run.step
            while run.first[long] == nil, run.step - start < 5_000 {
                run.plan()
                for id in watched where ended[id] == nil && run.first[id] != nil {
                    if run.scheduler.record(for: CBv2RequestID(id)) == nil {
                        ended[id] = run.steps(long).count
                    }
                }
            }
            return (ended, run.step - start)
        }

        @Test(arguments: [0, 1], [40_000, 131_072])
        func aShortAnswerEndsWhileFewCellsOfTheLongPromptAreRead(_ index: Int, _ prompt: Int) throws
        {
            func measure(_ turns: Int) throws -> (cells: Int, plans: Int, sizes: [Int]) {
                let run = Self.run(index, turns: turns)
                let long = try run.add(prompt, output: 24)
                run.plan()
                let short = try run.add(1_000, output: Self.cases[index].spacing == 1 ? 12 : 18)
                let result = Self.read(long, watching: [short], run)
                #expect(run.problems.isEmpty)
                #expect(run.sizes(short) == [1_000])
                return (result.cells[short] ?? run.steps(long).count, result.plans, run.sizes(long))
            }
            let off = try measure(0)
            let on = try measure(8)
            // Rounds of eight steps instead of one or two steps per cell.
            #expect(on.cells <= 4 && off.cells >= 6, "\(on.cells) and \(off.cells) cells")
            // The same steps, only earlier, but for the token that each cell's own
            // step would have written beside it.
            #expect(
                on.plans <= off.plans + off.cells - on.cells + 1,
                "\(on.plans) and \(off.plans) plans")
            #expect(on.sizes == off.sizes)
            #expect(on.sizes == Order.cuts(prompt, grid: Self.cases[index].shape.grid))
        }

        /// However many answers begin beside it, a long prompt is held for at
        /// most one more step per 4,096 of its tokens.
        @Test(arguments: [0, 1], [20_000, 40_000, 131_072])
        func theLongPromptPaysABoundedShare(_ index: Int, _ prompt: Int) throws {
            let run = Self.run(index, turns: 8)
            let long = try run.add(prompt)
            run.plan()
            for _ in 0 ..< 5 { _ = try run.add(300, output: 400) }
            let start = run.step
            while run.first[long] == nil {
                run.plan()
                try #require(run.step < 5_000)
            }
            let cells = run.steps(long).filter { $0 >= start }.count
            let shorts = 5
            let held = run.step - start - cells - shorts
            #expect(run.problems.isEmpty)
            #expect(held <= Self.cases[index].spacing * (cells + shorts) + prompt / 4_096)
            #expect(run.sizes(long) == Order.cuts(prompt, grid: Self.cases[index].shape.grid))
        }

        @Test(arguments: [0, 1])
        func aWaitingShortPromptGoesBeforeTheAddedSteps(_ index: Int) throws {
            let run = Self.run(index, turns: 8)
            _ = try run.add(131_072)
            run.plan()
            let first = try run.add(1_000, output: 400)
            while run.first[first] == nil { run.plan() }
            for _ in 0 ..< 2 { run.plan() }
            #expect(
                run.scheduler.decodeOnlyStepsOwed > Self.cases[index].spacing,
                "added steps are owed")
            let second = try run.add(1_000, output: 400)
            let asked = run.step
            while run.first[second] == nil { run.plan() }
            #expect(run.first[second]! - asked <= Self.cases[index].spacing)
            #expect(run.problems.isEmpty)
        }

        /// Nothing changes for answers past their first 64 tokens, without a
        /// long prompt, or without arrival order.
        @Test(arguments: [0, 1])
        func otherwiseThePlansAreTheSame(_ index: Int) throws {
            func plans(_ turns: Int, prompt: Int, written: Int, limit: Int? = Order.limit) throws
                -> [[Int]]
            {
                var config = Self.run(index, turns: turns).scheduler.config
                config.arrivalOrderShortPromptTokens = limit
                let scheduler = SchedulerV2(config: config)
                scheduler.fixedPrefillChunkGrid = Self.cases[index].shape.grid
                scheduler.disarmsSoloStripe = true
                let run = Run(scheduler)
                _ = try run.add(100, output: 100_000)
                for _ in 0 ..< written { run.plan() }
                let long = try run.add(prompt)
                var seen: [[Int]] = []
                while run.first[long] == nil {
                    seen.append(run.plan().assignments.map(\.numTokens))
                }
                return seen
            }
            #expect(
                try plans(8, prompt: 60_000, written: 70) == plans(0, prompt: 60_000, written: 70))
            #expect(
                try plans(8, prompt: 16_000, written: 5) == plans(0, prompt: 16_000, written: 5))
            #expect(
                try plans(8, prompt: 60_000, written: 5, limit: nil)
                    == plans(0, prompt: 60_000, written: 5, limit: nil))
            #expect(
                try plans(8, prompt: 60_000, written: 5) != plans(0, prompt: 60_000, written: 5))
        }

        @Test(arguments: [0, 1])
        func aRolledBackPlanGivesTheStepsBack(_ index: Int) throws {
            let run = Self.run(index, turns: 8)
            let long = try run.add(131_072)
            run.plan()
            _ = try run.add(1_000, output: 400)
            var taken = 0
            for _ in 0 ..< 60 {
                let scheduler = run.scheduler
                let row = try #require(scheduler.record(for: CBv2RequestID(long)))
                let before = (scheduler.decodeOnlyStepsOwed, row.firstTurnsLeft)
                let plan = scheduler.plan()
                if plan.arrivalOrderFirstTurnsUndo != nil { taken += 1 }
                scheduler.rollback(plan)
                #expect(scheduler.decodeOnlyStepsOwed == before.0 && row.firstTurnsLeft == before.1)
                run.plan()
            }
            #expect(taken >= 3)
        }

        @Test func theSwitch() {
            func turns(_ value: String?) -> Int {
                CBv2SchedulerConfig.arrivalOrderFirstTurns(
                    environment: value.map { ["DARKBLOOM_CBV2_ARRIVAL_ORDER_FIRST_TURNS": $0] }
                        ?? [:])
            }
            for off in ["0", "false", "no", "off", " OFF "] { #expect(turns(off) == 0) }
            for on in [nil, "", "1", "on", "true", "33", "-2", "x"] { #expect(turns(on) == 8) }
            #expect(turns("2") == 2 && turns("12") == 12 && turns("32") == 32)
        }
    }
}
