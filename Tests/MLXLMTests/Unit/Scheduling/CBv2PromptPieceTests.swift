// Copyright © 2026 Eigen Labs.
//
// The last two pieces of a lone prompt in one step
// (`SchedulerV2.joinLastPromptPiece`). Pure scheduler bookkeeping.

import Foundation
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
