// Copyright © 2026 Eigen Labs.
//
// The last two pieces of a lone prompt in one step
// (`SchedulerV2.joinLastPromptPiece`). Pure scheduler bookkeeping.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2PromptPieceTests {
        final class Capacity: CBv2StepCapacity {
            var room: Int
            var reserved = 0
            init(room: Int) { self.room = room }
            func reserve(id: CBv2RequestID, additionalTokens: Int) throws {
                guard reserved + additionalTokens <= room else {
                    throw CBv2KVError.capacityExhausted(
                        needed: additionalTokens, available: room - reserved)
                }
                reserved += additionalTokens
            }
            func unreserve(id: CBv2RequestID, tokens: Int) { reserved -= tokens }
            func releaseAll(id: CBv2RequestID) { reserved = 0 }
            func hasHeadroom(additionalTokens: Int) -> Bool {
                reserved + additionalTokens <= room
            }
        }

        static func scheduler(
            capacity: CBv2StepCapacity? = nil,
            configure: (inout CBv2SchedulerConfig) -> Void = { _ in }
        ) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 3, maxBatchedTokensPerStep: 2_048, prefillChunkSize: 512,
                maxConcurrentPartialPrefills: 3, maxWaiting: 64)
            configure(&config)
            let scheduler = SchedulerV2(config: config, capacity: capacity)
            scheduler.fixedPrefillChunkGrid = 2_048
            scheduler.disarmsSoloStripe = true
            return scheduler
        }

        static func request(_ id: UInt64, _ tokens: Int, hint: Int? = nil) -> CBv2Request {
            var request = CBv2Request(
                id: CBv2RequestID(id), promptTokens: Array(repeating: 3, count: tokens),
                maxTokens: 4)
            request.prefixCheckpointTargetTokens = hint
            return request
        }

        /// Prompt steps of one lone request, and the first piece where joined.
        static func steps(_ scheduler: SchedulerV2, _ tokens: Int) throws -> [[Int]] {
            try scheduler.enqueue(request(1, tokens))
            let row = try #require(scheduler.record(for: .init(1)))
            var result: [[Int]] = []
            while row.numComputedTokens < tokens {
                var plan = scheduler.plan()
                scheduler.joinLastPromptPiece(&plan)
                let count = try #require(plan.assignments.first).numTokens
                #expect(row.plannedPrefillChunkSize == 2_048)
                result.append(plan.firstPromptPieceTokens.map { [$0, count - $0] } ?? [count])
            }
            #expect(row.numComputedTokens == tokens)
            return result
        }

        @Test(arguments: [
            (2_048, [[2_048]]),
            (2_049, [[2_048], [1]]),
            (2_175, [[2_048], [127]]),
            (2_176, [[2_048, 128]]),
            (4_095, [[2_048, 2_047]]),
            (4_096, [[2_048, 2_048]]),
            (4_097, [[2_048], [2_048], [1]]),
            (6_500, [[2_048], [2_048], [2_048, 356]]),
            (700, [[700]]),
        ])
        func onlyTheLastTwoPiecesJoin(_ tokens: Int, _ expected: [[Int]]) throws {
            #expect(try Self.steps(Self.scheduler(), tokens) == expected)
        }

        @Test func companyKeepsThePiecesApart() throws {
            let scheduler = Self.scheduler()
            try scheduler.enqueue(Self.request(1, 3_000))
            try scheduler.enqueue(Self.request(2, 3_000))
            var plan = scheduler.plan()
            let before = plan.assignments.map(\.numTokens)
            scheduler.joinLastPromptPiece(&plan)
            #expect(plan.assignments.map(\.numTokens) == before)
            #expect(plan.firstPromptPieceTokens == nil)
        }

        @Test func aPausedOrCancelledRowDoesNotJoin() throws {
            for pause in [true, false] {
                let scheduler = Self.scheduler()
                try scheduler.enqueue(Self.request(1, 3_000))
                var plan = scheduler.plan()
                if pause { scheduler.pause(.init(1)) } else { scheduler.requestCancel(.init(1)) }
                scheduler.joinLastPromptPiece(&plan)
                #expect(plan.assignments.map(\.numTokens) == [2_048])
            }
        }

        /// The second piece's memory is reserved with the join, and rolling the
        /// plan back returns both pieces.
        @Test func memoryIsReservedAndReturned() throws {
            let capacity = Capacity(room: 10_000)
            let scheduler = Self.scheduler(capacity: capacity)
            try scheduler.enqueue(Self.request(1, 3_000))
            var plan = scheduler.plan()
            scheduler.joinLastPromptPiece(&plan)
            #expect(plan.assignments.map(\.numTokens) == [3_000])
            #expect(capacity.reserved == 3_000)
            scheduler.rollback(plan)
            #expect(capacity.reserved == 0)
            #expect(scheduler.record(for: .init(1))?.numComputedTokens == 0)

            capacity.room = 2_500
            plan = scheduler.plan()
            scheduler.joinLastPromptPiece(&plan)
            #expect(plan.assignments.map(\.numTokens) == [2_048])
            #expect(plan.firstPromptPieceTokens == nil)
            #expect(capacity.reserved == 2_048)
        }

        @Test func anotherGridOrPartitionStaysAsItIs() throws {
            let wide = Self.scheduler { $0.maxBatchedTokensPerStep = 4_096 }
            wide.fixedPrefillChunkGrid = 4_096
            #expect(try Self.stepsOnly(wide, 6_000) == [4_096, 1_904])
            let company = Self.scheduler()
            company.disarmsSoloStripe = false
            #expect(try !Self.stepsOnly(company, 3_000).contains(3_000))
        }

        /// Without positions: this group runs without a Metal library, and no array can be
        /// made there. The scheduler doesn't read them for a request with images.
        static func imageRequest(_ id: UInt64, _ tokens: Int) -> CBv2Request {
            CBv2Request(
                id: CBv2RequestID(id), promptTokens: Array(repeating: 3, count: tokens),
                maxTokens: 40,
                multimodal: .init(
                    spans: [.init(tokenOffset: 10, length: tokens - 100)], attention: .causal
                ) { [] })
        }

        @Test func imagesJoinOnlyWithinReach() throws {
            for images in [false, true] {
                let scheduler = Self.scheduler()
                try scheduler.enqueue(Self.imageRequest(1, 2_400))
                var plan = scheduler.plan()
                #expect(plan.assignments.map(\.numTokens) == [2_048])
                scheduler.joinLastPromptPiece(&plan, reach: .init(images: images))
                #expect(plan.assignments.map(\.numTokens) == [images ? 2_400 : 2_048])
                #expect(plan.firstPromptPieceTokens == (images ? 2_048 : nil))
            }
        }

        /// Two requests that write and one whose prompt has two pieces.
        static func company(
            _ prompt: CBv2Request, writers: Int = 2, budget: Int = 6_208
        ) throws -> (SchedulerV2, CBv2StepPlan) {
            let scheduler = Self.scheduler {
                $0.maxBatchedTokensPerStep = budget
                $0.decodeStepsBetweenPrefillChunks = 2
                $0.decodeHoldSpanTokens = 4_096
            }
            for id in 0 ..< writers {
                var writer = Self.request(UInt64(10 + id), 100)
                writer.maxTokens = 40
                try scheduler.enqueue(writer)
            }
            let first = scheduler.plan()
            scheduler.markPendingSamples(ids: first.assignments.map(\.id))
            for id in first.assignments.map(\.id) { scheduler.recordSampled(id: id, token: 5) }
            try scheduler.enqueue(prompt)
            return (scheduler, scheduler.plan())
        }

        @Test(arguments: [
            (0, 2_400, false), (300, 2_400, false), (352, 2_400, true), (1_024, 2_400, true),
            (1_024, 3_072, true), (1_024, 3_073, false), (1_024, 2_175, false),
        ])
        func besideWritersTheLastPieceIsBounded(
            _ limit: Int, _ tokens: Int, _ joins: Bool
        ) throws {
            for prompt in [Self.request(1, tokens), Self.imageRequest(1, tokens)] {
                var (scheduler, plan) = try Self.company(prompt)
                #expect(plan.assignments.map(\.numTokens).sorted() == [1, 1, 2_048])
                #expect(scheduler.decodeOnlyStepsOwed == 0)
                scheduler.joinLastPromptPiece(
                    &plan, reach: .init(images: true, lastTokensBesideWriters: limit))
                #expect(
                    plan.assignments.map(\.numTokens).sorted() == [1, 1, joins ? tokens : 2_048])
                #expect(plan.firstPromptPieceTokens == (joins ? 2_048 : nil))
                // As after the last piece's own step.
                #expect(scheduler.decodeOnlyStepsOwed == (joins ? 2 : 0))
                scheduler.rollback(plan)
                #expect(scheduler.decodeOnlyStepsOwed == 0)
                #expect(scheduler.record(for: .init(1))?.numComputedTokens == 0)
            }
        }

        @Test func besideWritersOnlyOnePromptJoinsAndOnlyWithinTheStep() throws {
            let reach = CBv2PromptPiecesReach(images: true, lastTokensBesideWriters: 1_024)
            // The step has no room for both pieces and the answers.
            var (scheduler, plan) = try Self.company(Self.request(1, 2_400), budget: 2_401)
            scheduler.joinLastPromptPiece(&plan, reach: reach)
            #expect(plan.firstPromptPieceTokens == nil)
            // A second prompt, running or waiting, keeps the pieces apart.
            for writers in [1, 2] {
                (scheduler, plan) = try Self.company(Self.request(1, 2_400), writers: writers)
                scheduler.rollback(plan)
                try scheduler.enqueue(Self.request(2, 2_400))
                plan = scheduler.plan()
                let before = plan.assignments.map(\.numTokens)
                scheduler.joinLastPromptPiece(&plan, reach: reach)
                #expect(plan.assignments.map(\.numTokens) == before)
                #expect(plan.firstPromptPieceTokens == nil)
            }
        }

        static func stepsOnly(_ scheduler: SchedulerV2, _ tokens: Int) throws -> [Int] {
            try scheduler.enqueue(request(1, tokens))
            let row = try #require(scheduler.record(for: .init(1)))
            var result: [Int] = []
            while row.numComputedTokens < tokens {
                var plan = scheduler.plan()
                scheduler.joinLastPromptPiece(&plan)
                result.append(try #require(plan.assignments.first).numTokens)
            }
            return result
        }
    }
}
