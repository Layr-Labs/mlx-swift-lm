// Copyright © 2026 Eigen Labs.
//
// Arrival-order prefill against the real KV ledger (`AdmissionV2`) with
// Qwen4-35B-A3B's sequence state, whose first allocation is hundreds of
// megabytes: whether a short prompt has room is asked at the price `reserve`
// charges, not at the largest growth step per token (`hasHeadroom`).

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2ArrivalOrderAdmissionTests {
        typealias Order = CBv2ArrivalOrderTests
        /// KV budgets of a 512 GB M5 Ultra: beside another model, and alone.
        static let budgets = [217_656_233_814, 453_600_000_000]
        static let shapes = [
            Order.Shape(grid: 4_096, budget: 4_096, partials: 3),
            Order.Shape(grid: 2_048, budget: 2_112, partials: 3),
            Order.Shape(grid: 2_048, budget: 6_208, partials: 3),
        ]

        /// Ten full-attention layers of 2,048 bytes a token, and per layer the
        /// index's three buffers in four states of at least 24,576 rows.
        static func ledger(_ budget: Int) throws -> AdmissionV2 {
            let policy = try #require(Memory.allocationFootprintPolicy())
            let rates = [256, 12, 64]
            let buffers = (0 ..< 10).flatMap { _ in
                rates.map {
                    CBv2AuxiliaryAllocationSpec(
                        bytesPerToken: $0, allocationCount: 4, tokenGranularity: 8_192,
                        tokenPadding: 16_384)
                }
            }
            var config = AdmissionV2.Config(
                watermarkFraction: 0.05, elementBytes: 2, layerElementBytes: nil,
                fixedBytesPerRequest: 0, auxiliaryBytesPerToken: 10 * 4 * rates.reduce(0, +))
            config.auxiliaryAllocationProjection = try #require(
                CBv2AuxiliaryAllocationProjection(policy: policy, buffers: buffers))
            let layer = CBv2LayerKind(attention: .full, headDim: 128, kvHeads: 4, queryHeads: 32)
            return AdmissionV2(
                layerKinds: Array(repeating: layer, count: 10), bytesCapacity: budget,
                config: config)
        }

        static func run(_ shape: Order.Shape, _ budget: Int) throws -> Order.Run {
            run(shape, try ledger(budget))
        }

        static func run(
            _ shape: Order.Shape, _ ledger: AdmissionV2, asksLedger: Bool = true
        ) -> Order.Run {
            let scheduler = Order.scheduler(
                shape, spacing: 1, capacity: ledger, asksLedger: asksLedger)
            // As EngineV2 sets it for a pool that grows by segments.
            scheduler.reserveFullSequenceTokens = true
            return Order.Run(scheduler)
        }

        @Test(arguments: budgets)
        func theLedgerHasRoomWhereTheTokenProbeSaysNo(_ budget: Int) throws {
            let ledger = try Self.ledger(budget)
            for tokens in [1_500, 3_414, 4_630] {
                #expect(!ledger.hasHeadroom(additionalTokens: tokens))
                let id = CBv2RequestID(UInt64(tokens))
                #expect(ledger.canReserve(id: id, additionalTokens: tokens))
                #expect(ledger.bytesReserved == 0, "asking books nothing")
                try ledger.reserve(id: id, additionalTokens: tokens)
                ledger.releaseAll(id: id)
            }
        }

        /// The answer is always `reserve`'s, for new requests and growing ones.
        @Test func askingAgreesWithReserving() throws {
            let ledger = try Self.ledger(6_000_000_000)
            var random = CBv2SchedSplitMix64(seed: 11)
            var refused = 0
            for _ in 0 ..< 4_000 {
                let id = CBv2RequestID(random.next() % 12)
                let tokens = Int(random.next() % 60_000)
                let before = ledger.bytesReserved
                let fits = ledger.canReserve(id: id, additionalTokens: tokens)
                #expect(ledger.bytesReserved == before)
                do {
                    try ledger.reserve(id: id, additionalTokens: tokens)
                    #expect(fits)
                } catch {
                    #expect(!fits)
                    refused += 1
                }
                if random.next() % 3 == 0 {
                    ledger.releaseAll(id: CBv2RequestID(random.next() % 12))
                }
            }
            #expect((100 ..< 3_900).contains(refused))
        }

        /// Measured in the app, beside another model, with the token probe:
        /// 381 tokens and a limit of 100 went ahead, 968 and 100 waited.
        @Test(arguments: [(381, 100), (968, 100)])
        func theTwoMeasuredTextsBothGoAhead(_ prompt: Int, _ output: Int) throws {
            let ledger = try Self.ledger(Self.budgets[0])
            #expect(ledger.hasHeadroom(additionalTokens: prompt + output) == (prompt == 381))
            let run = try Self.run(Self.shapes[0], Self.budgets[0])
            _ = try run.add(40_000, output: 24)
            for _ in 0 ..< 2 { run.plan() }
            let short = try run.add(prompt, output: output)
            let next = run.step
            run.plan()
            #expect(run.steps(short) == [next])
            #expect(run.first[short] == next)
        }

        /// `DARKBLOOM_CBV2_ARRIVAL_ORDER_LEDGER_ROOM=0` brings the token probe
        /// back: the second text waits until the long prompt is read.
        @Test(arguments: [(381, true), (968, false)])
        func theSwitchBringsTheTokenProbeBack(_ prompt: Int, _ goesAhead: Bool) throws {
            let run = Self.run(
                Self.shapes[0], try Self.ledger(Self.budgets[0]), asksLedger: false)
            let long = try run.add(40_000, output: 24)
            for _ in 0 ..< 2 { run.plan() }
            let short = try run.add(prompt, output: 100)
            while run.first[long] == nil { run.plan() }
            #expect((run.first[short] != nil) == goesAhead)
            #expect(run.problems.isEmpty)
        }

        @Test func theSwitchParses() {
            let parse = { CBv2SchedulerConfig.arrivalOrderAsksLedger(environment: $0) }
            let key = "DARKBLOOM_CBV2_ARRIVAL_ORDER_LEDGER_ROOM"
            #expect(parse([:]))
            for on in ["", "1", "on", "x"] { #expect(parse([key: on]), "\(on)") }
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!parse([key: off]), "\(off)")
            }
        }

        /// Without room for it, the short prompt waits and the long one is read
        /// without a pause.
        @Test(arguments: shapes)
        func aShortPromptWithoutRoomStillWaits(_ shape: Order.Shape) throws {
            let sizes = try Self.ledger(Self.budgets[0])
            let needed = sizes.allocatedBytes(forTokens: 40_024)
            let more = sizes.allocatedBytes(forTokens: 1_068)
            let ledger = try Self.ledger(Int(Double(needed + more / 2) / 0.95))
            let run = Self.run(shape, ledger)
            let long = try run.add(40_000, output: 24)
            for _ in 0 ..< 2 { run.plan() }
            let short = try run.add(968, output: 100)
            while run.first[long] == nil { run.plan() }
            let steps = run.steps(long)
            #expect(steps == Array(steps[0] ..< steps[0] + steps.count))
            #expect(run.first[short] == nil)
            // The engine frees a finished request's reservation.
            while run.left(long) > 0 { run.plan() }
            ledger.releaseAll(id: CBv2RequestID(long))
            run.drain()
            #expect(run.first[short] != nil)
            #expect(run.problems.isEmpty)
        }

        /// A 1,000-token text behind a lone 40,000-token prompt.
        @Test(arguments: shapes, budgets)
        func aShortPromptGoesAheadOfALoneLongOne(_ shape: Order.Shape, _ budget: Int) throws {
            let run = try Self.run(shape, budget)
            let long = try run.add(40_000, output: 24)
            for _ in 0 ..< 2 { run.plan() }
            let short = try run.add(1_000, output: 100)
            let next = run.step
            while run.first[long] == nil { run.plan() }
            #expect(run.steps(short) == [next])
            #expect(!run.steps(long).contains(next))
            #expect(run.sizes(long) == Order.cuts(40_000, grid: shape.grid))
            #expect(run.problems.isEmpty)
        }

        /// A 3,000-token text behind three 131K prompts, beside a request that
        /// writes.
        @Test(arguments: shapes, budgets)
        func aShortPromptGoesAheadOfThreeLongOnes(_ shape: Order.Shape, _ budget: Int) throws {
            let run = try Self.run(shape, budget)
            let writer = try run.add(300, output: 100_000)
            while run.first[writer] == nil { run.plan() }
            let longs = try (0 ..< 3).map { _ in try run.add(Order.long, output: 24) }
            for _ in 0 ..< 6 { run.plan() }
            let short = try run.add(3_014, output: 400)
            let start = run.step
            while run.first[longs[2]] == nil { run.plan() }
            #expect(try run.firstToken(short) - start <= 4)
            for (one, two) in zip(longs, longs.dropFirst()) {
                #expect(try run.lastCell(one) < run.firstCell(two))
            }
            #expect(run.problems.isEmpty)
        }
    }
}
