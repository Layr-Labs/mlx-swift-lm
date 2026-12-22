// Copyright © 2026 Eigen Labs.
//
// Decode-only holds once per span of a prompt
// (`CBv2SchedulerConfig.decodeHoldSpanTokens`): the halves of a span follow
// each other, longer prompts keep their holds, and every prompt is cut exactly
// where it is cut without a span. Pure scheduler bookkeeping.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2DecodeHoldSpanTests {
        typealias Run = CBv2ArrivalOrderTests.Run
        static let span = 4_096
        static let grid = 2_048

        /// Qwen4-35B-A3B beside other models on M5 Ultra, with the given span.
        static func scheduler(_ span: Int?, partials: Int = 3, spacing: Int = 1) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 6_208, prefillChunkSize: 512,
                maxConcurrentPartialPrefills: partials, maxWaiting: 512)
            config.arrivalOrderShortPromptTokens =
                CBv2SchedulerConfig.defaultArrivalOrderShortPromptTokens
            config.decodeStepsBetweenPrefillChunks = spacing
            config.decodeHoldSpanTokens = span
            // The writers here have just begun; the steps they would get are another rule.
            config.arrivalOrderFirstTurns = 0
            let scheduler = SchedulerV2(config: config)
            scheduler.fixedPrefillChunkGrid = grid
            scheduler.disarmsSoloStripe = true
            return scheduler
        }

        /// A run with `writers` requests past their prompts that write until the end.
        static func writing(_ writers: Int, _ scheduler: SchedulerV2) throws -> Run {
            let run = Run(scheduler)
            let ids = try (0 ..< writers).map { _ in try run.add(100, output: 100_000) }
            while !ids.allSatisfy({ run.first[$0] != nil }) { run.plan() }
            for _ in 0 ..< 3 { run.plan() }
            return run
        }

        /// Plans until every prompt in `ids` has its first token. Returns, per
        /// plan, the prompt tokens read; every writer is in every plan.
        static func read(_ ids: [UInt64], writers: Int, _ run: Run) throws -> [Int] {
            var plans: [Int] = []
            while !ids.allSatisfy({ run.first[$0] != nil }) {
                let step = run.step
                let plan = run.plan()
                try #require(plans.count < 5_000)
                #expect(
                    (1 ... UInt64(writers)).allSatisfy { id in
                        plan.assignments.contains { $0.id.raw == id }
                    })
                plans.append(
                    run.cells.values.joined().filter { $0.step == step && $0.tokens > 1 }
                        .reduce(0) { $0 + $1.tokens })
            }
            #expect(run.problems.isEmpty)
            return plans
        }

        @Test(arguments: [2_000, 3_000, 4_096, 5_000, 20_000], [1, 3])
        func aPromptIsHeldOncePerSpan(_ prompt: Int, _ writers: Int) throws {
            func steps(_ span: Int?) throws -> (steps: [Int], sizes: [Int]) {
                let run = try Self.writing(writers, Self.scheduler(span))
                let start = run.step
                let id = try run.add(prompt)
                _ = try Self.read([id], writers: writers, run)
                return (run.steps(id).map { $0 - start }, run.sizes(id))
            }
            let every = try steps(nil)
            let spanned = try steps(Self.span)
            let cuts = CBv2ArrivalOrderTests.cuts(prompt, grid: Self.grid)
            #expect(every.sizes == cuts && spanned.sizes == cuts)
            // Without a span one hold follows each chunk; with it, each second one.
            #expect(every.steps == cuts.indices.map { $0 * 2 })
            #expect(spanned.steps == cuts.indices.map { $0 + $0 / 2 })
            #expect(try steps(Self.grid) == every, "a span of one chunk is the default")
        }

        @Test func promptsReadSideBySideDoNotUseUpEachOthersSpan() throws {
            let run = try Self.writing(2, Self.scheduler(Self.span))
            let start = run.step
            let ids = try (0 ..< 3).map { _ in try run.add(3_000) }
            #expect(try Self.read(ids, writers: 2, run) == [6_144, 2_856])
            #expect(ids.allSatisfy { run.steps($0) == [start, start + 1] })
            // A prompt after others starts its own span.
            for _ in 0 ..< 3 { run.plan() }
            let next = run.step
            let later = try run.add(4_000)
            _ = try Self.read([later], writers: 2, run)
            #expect(run.steps(later) == [next, next + 1])
        }

        /// Three prompts of one span arrive together beside a writing request:
        /// how many steps it writes in, and the most prompt tokens in one of
        /// them, until the last prompt is read and the step held for it ran.
        @Test func threePromptsAtOnceBesideAWritingRequest() throws {
            func meanwhile(_ scheduler: SchedulerV2) throws -> [Int] {
                let run = try Self.writing(1, scheduler)
                let ids = try (0 ..< 3).map { _ in try run.add(4_096) }
                let plans = try Self.read(ids, writers: 1, run)
                return [plans.count + scheduler.decodeOnlyStepsOwed, try #require(plans.max())]
            }
            // One prompt at a time in 4,096-token chunks, a hold after each.
            let whole = CBv2ArrivalOrderTests.scheduler(
                .init(grid: 4_096, budget: 4_160, partials: 1), limit: nil, spacing: 1)
            #expect(try meanwhile(whole) == [6, 4_096])
            #expect(try meanwhile(Self.scheduler(nil)) == [4, 6_144])
            #expect(try meanwhile(Self.scheduler(Self.span)) == [3, 6_144])
            // One prompt at a time in halves: the next one starts beside the
            // last half of the one before.
            #expect(try meanwhile(Self.scheduler(Self.span, partials: 1)) == [7, 4_096])
        }

        /// However prompts arrive, those writing get a step of their own after
        /// a few prompt chunks at most, and nobody's prompt is cut differently.
        @Test(arguments: [1, 3])
        func writersKeepTheirSteps(_ partials: Int) throws {
            var random = SplitMix64(state: 7)
            for _ in 0 ..< 40 {
                let scheduler = Self.scheduler(Self.span, partials: partials)
                let run = try Self.writing(2, scheduler)
                var prompts: [UInt64: Int] = [:]  // tokens by request
                var unheld = 0
                var worst = 0
                for _ in 0 ..< 400 {
                    if prompts.count < 40, random.next() % 3 == 0 {
                        let tokens =
                            Int(random.next() % 9_000) + (random.next() % 12 == 0 ? 40_000 : 2)
                        prompts[try run.add(tokens)] = tokens
                    }
                    let step = run.step
                    run.plan()
                    let read = run.cells.values.contains {
                        $0.last.map { $0.step == step && $0.tokens > 1 } ?? false
                    }
                    unheld = read ? unheld + 1 : 0
                    worst = max(worst, unheld)
                }
                #expect(worst <= partials + 2, "\(worst) prompt steps without a hold")
                while !prompts.keys.allSatisfy({ run.first[$0] != nil }) {
                    try #require(run.step < 20_000)
                    run.plan()
                }
                #expect(run.problems.isEmpty)
                for (id, tokens) in prompts {
                    #expect(run.sizes(id) == CBv2ArrivalOrderTests.cuts(tokens, grid: Self.grid))
                }
            }
        }

        @Test func longPromptsKeepArrivalOrderAndFinishSooner() throws {
            func finish(_ span: Int?) throws -> (first: [Int], holds: Int) {
                let run = try Self.writing(3, Self.scheduler(span))
                let start = run.step
                let ids = try (0 ..< 3).map { _ in try run.add(CBv2ArrivalOrderTests.long) }
                let plans = try Self.read(ids, writers: 3, run)
                for (one, two) in zip(ids, ids.dropFirst()) {
                    #expect(try run.lastCell(one) < run.firstCell(two))
                }
                return (
                    try ids.map { try run.firstToken($0) - start }, plans.filter { $0 == 0 }.count
                )
            }
            let every = try finish(nil)
            let spanned = try finish(Self.span)
            #expect(zip(spanned.first, every.first).allSatisfy { $0 < $1 })
            // 131,188 tokens are 65 chunks: a hold after each, or after each
            // second one and the last.
            #expect(every.holds == 3 * 65 - 1)
            #expect(spanned.holds == 3 * 33 - 1)
        }

        /// Chunks that do not end on a span's edge still pass it.
        @Test func aSpanIsPassedBetweenChunkEdges() throws {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 6_208, prefillChunkSize: 1_000,
                maxConcurrentPartialPrefills: 1, maxWaiting: 8)
            config.decodeStepsBetweenPrefillChunks = 1
            config.decodeHoldSpanTokens = Self.span
            let scheduler = SchedulerV2(config: config)
            func sample(_ plan: CBv2StepPlan) {
                for (id, _) in plan.assignments {
                    guard let row = scheduler.record(for: id),
                        row.numComputedTokens == row.effectiveTokenCount
                    else { continue }
                    scheduler.markPendingSamples(ids: [id])
                    scheduler.recordSampled(id: id, token: 5)
                }
            }
            try scheduler.enqueue(
                CBv2Request(id: CBv2RequestID(1), promptTokens: [3, 3], maxTokens: 1_000))
            for _ in 0 ..< 3 { sample(scheduler.plan()) }
            try scheduler.enqueue(
                CBv2Request(
                    id: CBv2RequestID(2), promptTokens: Array(repeating: 3, count: 9_500),
                    maxTokens: 2))
            var held: [Int] = []
            for _ in 0 ..< 40 {
                let plan = scheduler.plan()
                let row = try #require(scheduler.record(for: CBv2RequestID(2)))
                if !plan.assignments.contains(where: { $0.id == row.id }) {
                    held.append(row.numComputedTokens)
                }
                sample(plan)
                if row.numComputedTokens >= 9_500 { break }
            }
            #expect(held == [5_000, 9_000])
        }

        @Test func aRolledBackPlanIsPlannedAgain() throws {
            let scheduler = Self.scheduler(Self.span)
            let run = try Self.writing(2, scheduler)
            let id = try run.add(20_000)
            for _ in 0 ..< 16 {
                let owed = scheduler.decodeOnlyStepsOwed
                let plan = scheduler.plan()
                scheduler.rollback(plan)
                #expect(scheduler.decodeOnlyStepsOwed == owed)
                let again = run.plan()
                #expect(again.assignments.map(\.id) == plan.assignments.map(\.id))
                #expect(again.assignments.map(\.numTokens) == plan.assignments.map(\.numTokens))
            }
            #expect(run.sizes(id) == CBv2ArrivalOrderTests.cuts(20_000, grid: Self.grid))
        }

        /// A small fixed-seed generator.
        struct SplitMix64: RandomNumberGenerator {
            var state: UInt64
            mutating func next() -> UInt64 {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                return z ^ (z >> 31)
            }
        }
    }
}
