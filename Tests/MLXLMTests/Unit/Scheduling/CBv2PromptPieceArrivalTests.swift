// Copyright © 2026 Eigen Labs.
//
// A short prompt that arrives while a lone prompt's last two pieces run in one
// step (`SchedulerV2.joinLastPromptPiece`), with arrival order and first turns
// on: it neither passes the running step nor gets lost. Pure scheduler
// bookkeeping, where a decode step writes one token.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2PromptPieceArrivalTests {
        /// Books tokens per request, so that a leak shows at the end.
        final class Capacity: CBv2StepCapacity {
            var held: [CBv2RequestID: Int] = [:]
            func reserve(id: CBv2RequestID, additionalTokens: Int) {
                held[id, default: 0] += additionalTokens
            }
            func unreserve(id: CBv2RequestID, tokens: Int) { held[id, default: 0] -= tokens }
            func releaseAll(id: CBv2RequestID) { held[id] = nil }
            func hasHeadroom(additionalTokens: Int) -> Bool { true }
        }

        struct Outcome {
            /// The long prompt's reads, a joined one as its two pieces.
            var cells: [[Int]] = []
            var short: [Int] = []
            var joined: [Int] = []
            var arrival = 0
            var first: [UInt64: Int] = [:]
            var written: [UInt64: Int] = [:]
            /// Tokens booked for a request when it ends, and what is left after all.
            var booked: [UInt64: Int] = [:]
            var held = 0
        }

        /// `prompt` alone until the read with its last two pieces, then a short
        /// prompt: while that step runs, or just before it is planned.
        static func run(prompt: Int, join: Bool, duringTheStep: Bool) throws -> Outcome {
            var config = CBv2ArrivalOrderTests.scheduler(
                .init(grid: 2_048, budget: 6_208, partials: 3)
            ).config
            config.arrivalOrderFirstTurns = 8
            let capacity = Capacity()
            let scheduler = SchedulerV2(config: config, capacity: capacity)
            scheduler.fixedPrefillChunkGrid = 2_048
            scheduler.disarmsSoloStripe = true
            func request(_ id: UInt64, _ tokens: Int, output: Int) -> CBv2Request {
                CBv2Request(
                    id: .init(id), promptTokens: Array(repeating: 3, count: tokens),
                    maxTokens: output)
            }
            try scheduler.enqueue(request(1, prompt, output: 24))
            var outcome = Outcome()
            var step = 0
            var arrived = false
            func arrive() throws {
                try scheduler.enqueue(request(2, 1_000, output: 12))
                arrived = true
                outcome.arrival = step
            }
            // The whole piece before the last one starts here.
            let pair = (prompt - 1) / 2_048 * 2_048 - 2_048
            while scheduler.hasWork {
                try #require(step < 1_000)
                let row = scheduler.record(for: .init(1))
                let reading = row.map { $0.generatedTokenCount == 0 } ?? false
                let isPair = reading && row?.numComputedTokens == pair
                if isPair, !duringTheStep, !arrived { try arrive() }
                let shortReads = scheduler.record(for: .init(2))?.generatedTokenCount == 0
                var plan = scheduler.plan()
                if join { scheduler.joinLastPromptPiece(&plan) }
                if plan.firstPromptPieceTokens != nil { outcome.joined.append(step) }
                if isPair, duringTheStep, !arrived { try arrive() }
                for (id, count) in plan.assignments {
                    if id.raw == 1, reading {
                        outcome.cells.append(
                            plan.firstPromptPieceTokens.map { [$0, count - $0] } ?? [count])
                    }
                    if id.raw == 2, shortReads { outcome.short.append(count) }
                    guard let row = scheduler.record(for: id),
                        row.numComputedTokens == row.effectiveTokenCount
                    else { continue }
                    scheduler.markPendingSamples(ids: [id])
                    scheduler.recordSampled(id: id, token: 5)
                    outcome.written[id.raw, default: 0] += 1
                    if outcome.first[id.raw] == nil { outcome.first[id.raw] = step }
                    if row.generatedTokenCount >= row.request.maxTokens {
                        outcome.booked[id.raw] = capacity.held[id]
                        _ = scheduler.finish(id: id, reason: .length)
                        capacity.releaseAll(id: id)  // the engine loop's part
                    }
                }
                step += 1
            }
            outcome.held = capacity.held.values.reduce(0, +)
            return outcome
        }

        @Test(arguments: [2_176, 2_900, 4_096, 6_500, 40_000])
        func aShortPromptThatArrivesDuringTheJoinedStepIsServedNext(_ prompt: Int) throws {
            let apart = try Self.run(prompt: prompt, join: false, duringTheStep: true)
            let joined = try Self.run(prompt: prompt, join: true, duringTheStep: true)
            #expect(apart.joined.isEmpty)
            #expect(
                joined.joined == [joined.arrival],
                "one joined step, and the short prompt came during it")
            // It passes nothing: the long prompt has its first token from that very step.
            #expect(joined.first[1] == joined.arrival)
            // It isn't lost or held: read whole, right after the steps an answer that
            // is being written keeps.
            #expect(joined.short == [1_000])
            #expect(try #require(joined.first[2]) - joined.arrival <= 1 + 8)
            #expect(joined.written == [1: 24, 2: 12] && joined.written == apart.written)
            // Booked once: what was read and written, without the last token.
            #expect(joined.booked == [1: prompt + 23, 2: 1_011] && joined.booked == apart.booked)
            #expect(joined.held == 0 && apart.held == 0)
            // Every prompt is cut as without the join.
            #expect(joined.cells.flatMap { $0 } == apart.cells.flatMap { $0 })
            #expect(joined.cells.flatMap { $0 } == CBv2ArrivalOrderTests.cuts(prompt, grid: 2_048))
        }

        @Test(arguments: [2_176, 4_096, 40_000])
        func aShortPromptThatArrivesJustBeforeKeepsThePiecesApart(_ prompt: Int) throws {
            let result = try Self.run(prompt: prompt, join: true, duringTheStep: false)
            #expect(result.joined.isEmpty)
            #expect(result.short == [1_000])
            #expect(result.written == [1: 24, 2: 12] && result.held == 0)
            #expect(result.booked == [1: prompt + 23, 2: 1_011])
            #expect(result.cells.flatMap { $0 } == CBv2ArrivalOrderTests.cuts(prompt, grid: 2_048))
        }
    }
}
