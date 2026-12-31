import Foundation
import Testing

@testable import MLXLMCommon

/// The adaptive controller's request-probe mode (`CBv2MTPConfig.requestProbeDepth`): each request opens with one probe
/// window, the depth then follows the request's own acceptance against this engine's measured round cost by depth
/// (kept across requests), and ordinary decode re-probes on a backed-off interval. Pure controller arithmetic.
@Suite("CBv2MTP request probe")
struct CBv2MTPRequestProbeTests {
    static let plainNanos: UInt64 = 10_000_000
    /// One round's cost by depth, in plain steps: a depth-d round costs about 1 + 0.5 d steps.
    static func roundNanos(_ depth: Int) -> UInt64 { plainNanos + UInt64(depth) * plainNanos / 2 }

    static func controller(maxDepth: Int = 4, probe: Int? = 2) -> CBv2MTPDepthController {
        CBv2MTPDepthController(
            maxDepth: maxDepth, fixedDepth: nil, useCommittedDecodeBaseline: true,
            requestProbeDepth: probe)
    }

    /// The isolated warmup and three chained intervals: the depth-zero baselines.
    static func calibrate(_ controller: CBv2MTPDepthController) {
        let warmup = controller.select(plannedDecodeRows: 1, canSpeculate: true)
        #expect(warmup.reason == "warmup_baseline")
        _ = controller.recordFinalizedStep(
            decision: warmup, actualDepth: 0, wallTimeNanos: plainNanos,
            costEligible: true, chained: false, finalizedPlainWork: true,
            finalizedVerification: false)
        for _ in 0 ..< 3 {
            #expect(
                controller.select(plannedDecodeRows: 1, canSpeculate: true).reason
                    == "warmup_chained_baseline")
            controller.observeCommittedDecodeInterval(decodeRowBucket: 1, wallTimeNanos: plainNanos)
        }
    }

    /// Takes `rounds` decisions: depth zero runs one ordinary step, a positive depth one round that keeps
    /// `accepted(depth)` drafts. Returns every decision taken.
    @discardableResult
    static func run(_ controller: CBv2MTPDepthController, rounds: Int, accepted: (Int) -> Int)
        -> [CBv2MTPDepthDecision]
    {
        var decisions: [CBv2MTPDepthDecision] = []
        for _ in 0 ..< rounds {
            let decision = controller.select(plannedDecodeRows: 1, canSpeculate: true)
            decisions.append(decision)
            if decision.depth == 0 {
                _ = controller.recordFinalizedStep(
                    decision: decision, actualDepth: 0, wallTimeNanos: plainNanos,
                    costEligible: true, chained: true, finalizedPlainWork: true,
                    finalizedVerification: false)
                controller.observeCommittedDecodeInterval(
                    decodeRowBucket: 1, wallTimeNanos: plainNanos)
            } else {
                let kept = min(accepted(decision.depth), decision.depth)
                controller.observeAcceptance(
                    decodeRowBucket: 1, drafted: decision.depth, accepted: kept)
                controller.recordCommittedVerification(
                    decision: decision, wallTimeNanos: roundNanos(decision.depth),
                    committedTokens: kept + 1, rowCount: 1)
            }
        }
        return decisions
    }

    /// A depth table: company drafts at its ceiling from the first plan on; a lone row's probe is as without it,
    /// before and after. A width whose ceiling is zero decodes ordinarily.
    @Test func companyTakesItsCeilingAndALoneRowKeepsItsProbe() {
        func lone(company: Bool) -> [CBv2MTPDepthDecision] {
            let controller = CBv2MTPDepthController(
                maxDepth: 4, fixedDepth: nil, useCommittedDecodeBaseline: true,
                requestProbeDepth: 2,
                probesLoneRowOnly: company)
            controller.beginWorkload(rowIDs: [CBv2RequestID(1)])
            Self.calibrate(controller)
            let decisions = Self.run(controller, rounds: 40, accepted: { _ in 1 })
            if company {
                for (rows, ceiling) in [(2, 2), (3, 1), (4, 1)] {
                    controller.beginWorkload(
                        rowIDs: (0 ..< rows).map { CBv2RequestID(UInt64($0 + 1)) })
                    for _ in 0 ..< 12 {
                        let decision = controller.select(
                            plannedDecodeRows: rows, canSpeculate: true, depthCeiling: ceiling)
                        #expect(decision.depth == ceiling && decision.reason == "probed_by_rows")
                        #expect(!decision.isExploration)
                        controller.recordCommittedVerification(
                            decision: decision, wallTimeNanos: Self.roundNanos(ceiling),
                            committedTokens: rows, rowCount: rows)
                    }
                }
                let wide = controller.select(
                    plannedDecodeRows: 5, canSpeculate: true, depthCeiling: 0)
                #expect(wide.depth == 0 && wide.reason == "warmup_baseline")
            }
            controller.beginWorkload(rowIDs: [CBv2RequestID(9)])
            for _ in 0 ..< 3 {
                #expect(
                    controller.select(plannedDecodeRows: 1, canSpeculate: true).reason
                        == "warmup_chained_baseline")
                controller.observeCommittedDecodeInterval(
                    decodeRowBucket: 1, wallTimeNanos: Self.plainNanos)
            }
            return decisions + Self.run(controller, rounds: 200, accepted: { $0 })
        }
        let (without, with) = (lone(company: false), lone(company: true))
        #expect(without.map(\.depth) == with.map(\.depth))
        #expect(without.map(\.reason) == with.map(\.reason))
    }

    /// What a request in the middle does to the next lone one.
    enum Between { case nothing, plainStepRounds, sharedRounds, undrafted }

    /// The decisions of a close request: five of eight first drafts right, two of
    /// them with the second. At 1.6 plain steps a round with one draft does not pay
    /// (1.625 words, 5% to spare), at under 1.547 it does.
    private func closeRequest(after between: Between, learned: Bool) -> [CBv2MTPDepthDecision] {
        let controller = Self.controller(maxDepth: 2)
        let text = [1, 1.6, 1.88]
        var compiled: Set<Int> = []
        func cost(_ depth: Int, _ steps: [Double]) -> UInt64 {
            UInt64(Double(Self.plainNanos) * steps[depth])
        }
        func serve(
            _ id: UInt64, steps: [Double], rounds: Int, kept: [Int], plain: Bool = false,
            drafts: Bool = true
        ) -> [CBv2MTPDepthDecision] {
            controller.beginWorkload(rowIDs: [CBv2RequestID(id)], plainStepRounds: plain)
            defer { controller.invalidateWorkload() }
            var verified = 0
            return (0 ..< rounds).map { _ in
                let decision = controller.select(plannedDecodeRows: 1, canSpeculate: drafts)
                if decision.depth == 0 {
                    let isolated = controller.requiresNonChainedDepthZeroProbe(decision)
                    _ = controller.recordFinalizedStep(
                        decision: decision, actualDepth: 0, wallTimeNanos: Self.plainNanos,
                        costEligible: true, chained: !isolated, finalizedPlainWork: true,
                        finalizedVerification: false)
                    if !isolated, drafts {
                        controller.observeCommittedDecodeInterval(
                            decodeRowBucket: 1, wallTimeNanos: Self.plainNanos)
                    }
                } else {
                    let right = min(kept[verified % kept.count], decision.depth)
                    // A text's first round of a depth compiles; it is slow and not charged.
                    let slow: UInt64 =
                        steps == text && compiled.insert(decision.depth).inserted ? 60 : 1
                    verified += 1
                    controller.observeAcceptance(
                        decodeRowBucket: 1, drafted: decision.depth, accepted: right)
                    controller.recordCommittedVerification(
                        decision: decision, wallTimeNanos: cost(decision.depth, steps) * slow,
                        committedTokens: right + 1, rowCount: 1)
                }
                return decision
            }
        }
        if learned { _ = serve(1, steps: text, rounds: 60, kept: [2]) }
        let json = [1, 1.2, 1.3]
        switch between {
        case .nothing: break
        case .plainStepRounds: _ = serve(2, steps: json, rounds: 60, kept: [2], plain: true)
        case .sharedRounds: _ = serve(2, steps: json, rounds: 60, kept: [2])
        case .undrafted: _ = serve(2, steps: json, rounds: 60, kept: [2], drafts: false)
        }
        return serve(3, steps: text, rounds: 60, kept: [2, 1, 1, 0, 0, 0, 2, 1])
    }

    /// Plain-step rounds learn apart: the request after them drafts at the places it
    /// has without them. With one memory for both it drafts elsewhere.
    @Test func plainStepRoundsLeaveTheNextRequestsDraftPlaces() {
        let alone = closeRequest(after: .nothing, learned: true)
        #expect(alone.contains { $0.depth == 2 } && alone.last?.depth == 0)
        #expect(closeRequest(after: .plainStepRounds, learned: true) == alone)
        #expect(closeRequest(after: .undrafted, learned: true) == alone)
        #expect(closeRequest(after: .sharedRounds, learned: true) != alone)
    }

    /// The first request of an engine leaves its one isolated plain step to the next,
    /// drafted or not, and its warm rounds to nobody.
    @Test func theFirstRequestLeavesOnlyItsIsolatedStep() {
        let undrafted = closeRequest(after: .undrafted, learned: false)
        #expect(undrafted.first?.reason == "warmup_chained_baseline")
        #expect(closeRequest(after: .plainStepRounds, learned: false) == undrafted)
        #expect(closeRequest(after: .nothing, learned: false).first?.reason == "warmup_baseline")
    }

    /// Changing sides within one request keeps what each side learned about it, but
    /// no open window.
    @Test func aRequestThatChangesSidesKeepsBoth() {
        let controller = Self.controller()
        controller.beginWorkload(rowIDs: [CBv2RequestID(1)])
        Self.calibrate(controller)
        Self.run(controller, rounds: 3, accepted: { $0 })
        #expect(
            controller.select(plannedDecodeRows: 1, canSpeculate: true).reason == "explore_window")
        controller.beginWorkload(rowIDs: [CBv2RequestID(1)], plainStepRounds: true)
        #expect(controller.learnsPlainStepRounds)
        #expect(
            controller.select(plannedDecodeRows: 1, canSpeculate: true).reason
                == "warmup_chained_baseline")
        // No row, no change of sides.
        controller.beginWorkload(rowIDs: [])
        #expect(controller.learnsPlainStepRounds)
        controller.beginWorkload(rowIDs: [CBv2RequestID(2)])
        #expect(!controller.learnsPlainStepRounds)
    }

    @Test func theDepthTableNeedsTheProbeAndBoundsEveryWidth() {
        let table = [2, 2, 1, 1, 0]
        let config = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 4, maxSpeculativeBatch: 4, requestProbeDepth: 2,
            probedDraftTokensByDecodeRows: table)
        #expect(config.probedDraftTokensByDecodeRows == table)
        // Four rows with one draft each are the widest round: 2 * 4 * 2; a lone row's is 2 * 3.
        #expect(CBv2MTPAllocationLimits.capturedWindowGenerations(config, perRequest: 0) == 16)
        for (fixed, probe) in [(1, 2), (nil, nil)] as [(Int?, Int?)] {
            #expect(
                CBv2MTPConfig(
                    enabled: true, maxDraftTokens: 4, fixedDraftTokens: fixed,
                    requestProbeDepth: probe,
                    probedDraftTokensByDecodeRows: table
                ).probedDraftTokensByDecodeRows == nil)
        }
    }

    /// The depths of one request's steps on an engine whose rounds cost `round` plain steps (`second` times that with a
    /// second draft) under a clock that scatters by 3%, after `earlier` other requests. Five of eight first drafts
    /// are kept, never a second one: 1.625 words a round, so one draft pays below 1.548 plain steps. `draws` says of
    /// a request (the last one is 100) whether it draws its tokens, `slower` how much longer a round of this engine
    /// takes by depth and kind. With `seeds` a round after a plain step is charged one more plain step, as in the engine.
    private static func places(
        constants: [Double]?, earlier: Int, round: Double, second: Double = 1.25,
        factors: [CBv2MTPRoundCostFactor]? = nil, plainStepRounds: Bool = false,
        draws: (Int) -> Bool = { _ in false }, slower: [CBv2MTPRoundCostFactor] = [.init(1)],
        seeds: Bool = false
    ) -> [Int] {
        let controller = CBv2MTPDepthController(
            maxDepth: 2, fixedDepth: nil, useCommittedDecodeBaseline: true, requestProbeDepth: 2,
            loneRoundCosts: constants, loneRoundCostFactors: factors)
        var state = UInt64(earlier + 1) &* 7_919
        func nanos(_ steps: Double) -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return UInt64(
                Double(plainNanos) * steps * (0.97 + 0.06 * Double(state >> 40) / Double(1 << 24)))
        }
        func request(_ id: Int, kept: [Int]) -> [Int] {
            let drawn = draws(id)
            controller.beginWorkload(
                rowIDs: [CBv2RequestID(UInt64(id))], plainStepRounds: plainStepRounds, draws: drawn)
            var (depths, rounds) = ([Int](), 0)
            for _ in 0 ..< 400 {
                let decision = controller.select(plannedDecodeRows: 1, canSpeculate: true)
                depths.append(decision.depth)
                if decision.depth == 0 {
                    let isolated = controller.requiresNonChainedDepthZeroProbe(decision)
                    let wall = nanos(1)
                    _ = controller.recordFinalizedStep(
                        decision: decision, actualDepth: 0, wallTimeNanos: wall, costEligible: true,
                        chained: !isolated, finalizedPlainWork: true, finalizedVerification: false)
                    if !isolated {
                        controller.observeCommittedDecodeInterval(
                            decodeRowBucket: 1, wallTimeNanos: wall)
                    }
                } else {
                    let accepted = min(kept[rounds % kept.count], decision.depth)
                    rounds += 1
                    controller.observeAcceptance(
                        decodeRowBucket: 1, drafted: decision.depth, accepted: accepted)
                    let entry = slower[min(decision.depth, slower.count) - 1]
                    let seed = seeds && depths.dropLast().last == 0 ? nanos(1) : 0
                    let steps =
                        round * (decision.depth == 1 ? 1 : second)
                        * (drawn ? entry.drawn : entry.greedy)
                    controller.recordCommittedVerification(
                        decision: decision, wallTimeNanos: seed + nanos(steps),
                        committedTokens: accepted + 1, rowCount: 1, seedNanos: seed)
                }
            }
            return depths
        }
        for id in 0 ..< earlier { _ = request(id + 1, kept: id % 2 == 0 ? [2, 2, 1] : [0]) }
        return request(100, kept: [1, 0, 1, 1, 0, 1, 0, 1])
    }

    /// With constant costs a lone request drafts at the same places on a fresh engine, after other requests, and on a
    /// slower or faster Mac; the constants decide where. With measured costs all three move them.
    @Test func constantCostsKeepALoneRequestsPlaces() {
        for (constants, drafts) in [([1.5, 1.9], true), ([1.6, 1.9], false)] {
            let fresh = Self.places(constants: constants, earlier: 0, round: 1.4)
            #expect(Array(fresh.prefix(11)) == [0, 0, 0] + Array(repeating: 2, count: 8))
            #expect(fresh.contains(1) == drafts)
            for (earlier, round) in [(1, 1.4), (4, 1.4), (4, 1.7), (7, 2.5)] {
                #expect(
                    Self.places(constants: constants, earlier: earlier, round: round) == fresh,
                    "\(constants), \(earlier) requests before, \(round) steps a round")
            }
        }
        let measured = Self.places(constants: nil, earlier: 4, round: 1.4)
        #expect(measured != Self.places(constants: nil, earlier: 4, round: 1.7))
        #expect(measured != Self.places(constants: nil, earlier: 0, round: 1.4))
    }

    /// The log's `constant-round-costs(drafts)` counts every choice made from constants: a run in which it stays away
    /// did not use them.
    @Test func choicesFromConstantCostsAreCounted() {
        func counted() -> UInt64 { CBv2WayCounts.bySize(.constantRoundCosts).values.reduce(0, +) }
        let before = counted()
        _ = Self.places(constants: [1.6, 1.94], earlier: 0, round: 1.4)
        #expect(counted() > before)
    }

    private static func both(_ factors: Double...) -> [CBv2MTPRoundCostFactor] {
        factors.map { CBv2MTPRoundCostFactor($0) }
    }

    /// An engine whose rounds gained 5% and 4% on its plain steps drafts, with these factors, exactly where the slower
    /// one does: on a fresh engine, after other requests, and with every scatter of the clock. Not without them.
    @Test func factorsGiveBackThePlacesOfASlowerRound() {
        var moved = 0
        for earlier in 0 ..< 24 {
            for round in [1.46, 1.5, 1.54] {
                let before = Self.places(
                    constants: nil, earlier: earlier, round: round * 1.05,
                    second: 1.25 * 1.04 / 1.05)
                #expect(
                    Self.places(
                        constants: nil, earlier: earlier, round: round,
                        factors: Self.both(1.05, 1.04)) == before,
                    "\(earlier) requests before, \(round) steps a round")
                if Self.places(constants: nil, earlier: earlier, round: round) != before {
                    moved += 1
                }
            }
        }
        #expect(moved > 0)
    }

    /// Factors of one change nothing, the last entry stands for deeper rounds, and constant costs win over factors.
    @Test func factorsLeaveEverythingElseAlone() {
        for earlier in [0, 1, 4, 7] {
            let measured = Self.places(constants: nil, earlier: earlier, round: 1.4)
            #expect(
                Self.places(constants: nil, earlier: earlier, round: 1.4, factors: Self.both(1, 1))
                    == measured)
            #expect(
                Self.places(constants: nil, earlier: earlier, round: 1.4, factors: Self.both(1.3))
                    == Self.places(
                        constants: nil, earlier: earlier, round: 1.4, factors: Self.both(1.3, 1.3)))
            #expect(
                Self.places(
                    constants: [1.5, 1.9], earlier: earlier, round: 1.4, factors: Self.both(2, 2))
                    == Self.places(constants: [1.5, 1.9], earlier: earlier, round: 1.4))
        }
        func company(_ factors: [CBv2MTPRoundCostFactor]?) -> [Int] {
            let controller = CBv2MTPDepthController(
                maxDepth: 2, fixedDepth: nil, useCommittedDecodeBaseline: true,
                requestProbeDepth: 2,
                loneRoundCostFactors: factors)
            controller.beginWorkload(rowIDs: [CBv2RequestID(1), CBv2RequestID(2)])
            for _ in 0 ..< 3 {
                controller.observeCommittedDecodeInterval(
                    decodeRowBucket: 2, wallTimeNanos: Self.plainNanos)
            }
            controller.observeCost(decodeRowBucket: 2, depth: 0, wallTimeNanos: Self.plainNanos)
            return (0 ..< 60).map { _ in
                let decision = controller.select(plannedDecodeRows: 2, canSpeculate: true)
                guard decision.depth > 0 else { return 0 }
                controller.observeAcceptance(
                    decodeRowBucket: 2, drafted: decision.depth, accepted: decision.depth)
                controller.recordCommittedVerification(
                    decision: decision, wallTimeNanos: Self.roundNanos(decision.depth),
                    committedTokens: 2 * (decision.depth + 1), rowCount: 2)
                return decision.depth
            }
        }
        #expect(company(Self.both(2, 2)) == company(nil))
        #expect(company(nil).contains { $0 > 0 })
    }

    /// Plain-step rounds are compared as measured, by neither constants nor factors: no draft place changes their
    /// words. The same request without them follows both.
    @Test func exactRoundsKeepTheirMeasuredCosts() {
        for earlier in [0, 1, 4, 7] {
            func drafted(
                _ constants: [Double]?, _ factors: [CBv2MTPRoundCostFactor]?, plain: Bool
            ) -> [Int] {
                Self.places(
                    constants: constants, earlier: earlier, round: 1.4, factors: factors,
                    plainStepRounds: plain)
            }
            let exact = drafted(nil, nil, plain: true)
            #expect(exact.contains(1))
            #expect(drafted(nil, Self.both(1.3, 1.3), plain: true) == exact)
            #expect(drafted([1.9, 2.4], nil, plain: true) == exact)
            #expect(!drafted(nil, Self.both(1.3, 1.3), plain: false).contains(1) || earlier == 0)
            #expect(
                drafted(nil, Self.both(1.3, 1.3), plain: false) != drafted(nil, nil, plain: false))
        }
    }

    /// The factors enter the remembered cost of a round only: what is run, and every other stored time, stays what it is
    /// without them.
    @Test func factorsScaleOnlyTheRememberedRounds() {
        func measured(_ factors: [CBv2MTPRoundCostFactor]?) -> (
            depths: [Int], rounds: [Int: Double], inputs: [CBv2MTPCostInput]
        ) {
            let controller = CBv2MTPDepthController(
                maxDepth: 2, fixedDepth: nil, useCommittedDecodeBaseline: true,
                requestProbeDepth: 2,
                loneRoundCostFactors: factors)
            Self.calibrate(controller)
            let decisions = Self.run(controller, rounds: 40, accepted: { $0 })
            return (
                decisions.map(\.depth), controller.roundCostsForTesting(decodeRowBucket: 1),
                controller.snapshot().costInputs
            )
        }
        let (plain, scaled) = (measured(nil), measured(Self.both(1.5, 1.25)))
        #expect(plain.rounds == [1: 15_000_000, 2: 20_000_000])
        #expect(scaled.rounds == [1: 22_500_000, 2: 25_000_000])
        #expect(scaled.depths == plain.depths)
        #expect(scaled.inputs == plain.inputs)
    }

    /// Two windows of one draft on a warm engine, by hand. At temperature 0: eight rounds of 10 ms and one plain step of
    /// 6.4 ms before them, (80 * 1.25 + 6.4) / 8 = 13.3 ms. Drawn: eight of 11 ms and the same step, (88 * 1.5 + 6.4) / 8
    /// = 17.3 ms. The second window moves the memory by 0.3 of the difference: 14.5 ms, or 16.1 ms the other way round.
    @Test func aWindowIsScaledByTheKindOfItsRequestWithoutItsPlainStep() {
        func remembered(_ order: [Bool], factors: [CBv2MTPRoundCostFactor]?) -> [Double] {
            let controller = CBv2MTPDepthController(
                maxDepth: 2, fixedDepth: nil, useCommittedDecodeBaseline: true,
                requestProbeDepth: 2,
                loneRoundCostFactors: factors)
            func window(_ id: UInt64, drawn: Bool) {
                controller.beginWorkload(rowIDs: [CBv2RequestID(id)], draws: drawn)
                for index in 0 ..< 8 {
                    let seed: UInt64 = index == 0 ? 6_400_000 : 0
                    controller.recordCommittedVerification(
                        decision: .init(
                            depth: 1, decodeRowBucket: 1, reason: "goodput", isExploration: false),
                        wallTimeNanos: seed + (drawn ? 11_000_000 : 10_000_000), committedTokens: 2,
                        rowCount: 1,
                        seedNanos: seed)
                }
                controller.invalidateWorkload()
            }
            window(1, drawn: false)
            // The first window holds the round that compiles; its learning goes, the known shape stays.
            controller.resetLearning()
            return order.enumerated().map { index, drawn in
                window(UInt64(index + 2), drawn: drawn)
                return (controller.roundCostsForTesting(decodeRowBucket: 1)[1] ?? 0).rounded()
            }
        }
        let kinds = [CBv2MTPRoundCostFactor(greedy: 1.25, drawn: 1.5)]
        #expect(remembered([false, true], factors: kinds) == [13_300_000, 14_500_000])
        #expect(remembered([true, false], factors: kinds) == [17_300_000, 16_100_000])
        #expect(remembered([false, true], factors: nil) == [10_800_000, 11_100_000])
        #expect(remembered([true, false], factors: nil) == [11_800_000, 11_500_000])
    }

    /// Requests of both kinds after one another: with a factor per kind the faster engine drafts exactly where the slower
    /// one does, whichever kind came before. Not with the kinds exchanged, nor with one number for both.
    @Test(arguments: [false, true])
    func bothKindsDraftWhereTheSlowerEngineDrafts(lastDraws: Bool) {
        let kinds = [CBv2MTPRoundCostFactor(greedy: 1.03, drawn: 1.09), .init(1.04)]
        let exchanged = [CBv2MTPRoundCostFactor(greedy: 1.09, drawn: 1.03), .init(1.04)]
        var (moved, mixed, one) = (0, 0, 0)
        for earlier in 0 ..< 24 {
            for round in [1.42, 1.46, 1.5] {
                func places(_ factors: [CBv2MTPRoundCostFactor]?, slower: [CBv2MTPRoundCostFactor])
                    -> [Int]
                {
                    Self.places(
                        constants: nil, earlier: earlier, round: round, factors: factors,
                        draws: { $0 == 100 ? lastDraws : $0 % 3 != 0 }, slower: slower, seeds: true)
                }
                let before = places(nil, slower: kinds)
                #expect(
                    places(kinds, slower: [.init(1)]) == before,
                    "\(earlier) requests before, \(round) steps a round")
                if places(nil, slower: [.init(1)]) != before { moved += 1 }
                if places(exchanged, slower: [.init(1)]) != before { mixed += 1 }
                if places(Self.both(1.06, 1.04), slower: [.init(1)]) != before { one += 1 }
            }
        }
        #expect(moved > 0 && mixed > 0 && one > 0, "\(moved) \(mixed) \(one)")
    }

    /// The temperature alone decides the kind, as in the sampler: top-p, top-k and min-p draw nothing at temperature 0.
    /// A provider passes 0 for a request that names none.
    @Test func theTemperatureDecidesTheKind() {
        for sampling in [
            CBv2SamplingParams(temperature: 0), .init(temperature: 0, topP: 0.95, topK: 64),
            .init(temperature: 0, minP: 0.1, seed: 7), .init(temperature: 0.000_001),
        ] { #expect(!EngineLoopV2.drawsTokens(sampling), "\(sampling.temperature)") }
        for sampling in [
            CBv2SamplingParams(temperature: 1), .init(temperature: 0.01),
            .init(temperature: 0.75, topP: 0.95, topK: 64),
            .init(temperature: 1, topK: 1),
        ] { #expect(EngineLoopV2.drawsTokens(sampling), "\(sampling.temperature)") }
    }

    /// Without request-probe mode the factors are dropped when the controller is made.
    @Test func factorsNeedTheRequestProbe() {
        for (probe, kept) in [(nil, false), (2, true)] as [(Int?, Bool)] {
            let controller = CBv2MTPDepthController(
                maxDepth: 2, fixedDepth: nil, useCommittedDecodeBaseline: true,
                requestProbeDepth: probe,
                loneRoundCostFactors: Self.both(1.5, 1.25))
            #expect((controller.loneRoundCostFactors != nil) == kept)
        }
    }

    /// The log's `scaled-round-costs(drafts)` counts every choice between multiplied costs.
    @Test func choicesFromScaledCostsAreCounted() {
        func counted() -> UInt64 { CBv2WayCounts.bySize(.scaledRoundCosts).values.reduce(0, +) }
        let before = counted()
        _ = Self.places(constants: nil, earlier: 0, round: 1.4, factors: Self.both(1.05, 1.04))
        #expect(counted() > before)
    }

    /// Requests that decode together keep the measured costs, and one entry keeps a lone row at one draft.
    @Test func constantCostsAreForALoneRowUpToTheirLastEntry() {
        func company(_ constants: [Double]?) -> [CBv2MTPDepthDecision] {
            let controller = CBv2MTPDepthController(
                maxDepth: 2, fixedDepth: nil, useCommittedDecodeBaseline: true,
                requestProbeDepth: 2,
                loneRoundCosts: constants)
            controller.beginWorkload(rowIDs: [CBv2RequestID(1), CBv2RequestID(2)])
            return (0 ..< 80).map { _ in
                let decision = controller.select(plannedDecodeRows: 2, canSpeculate: true)
                if decision.depth == 0 {
                    let isolated = controller.requiresNonChainedDepthZeroProbe(decision)
                    _ = controller.recordFinalizedStep(
                        decision: decision, actualDepth: 0, wallTimeNanos: Self.plainNanos,
                        costEligible: true, chained: !isolated, finalizedPlainWork: true,
                        finalizedVerification: false)
                    controller.observeCommittedDecodeInterval(
                        decodeRowBucket: 2, wallTimeNanos: Self.plainNanos)
                } else {
                    controller.observeAcceptance(
                        decodeRowBucket: 2, drafted: decision.depth, accepted: decision.depth)
                    controller.recordCommittedVerification(
                        decision: decision, wallTimeNanos: Self.roundNanos(decision.depth),
                        committedTokens: 2 * (decision.depth + 1), rowCount: 2)
                }
                return decision
            }
        }
        #expect(company([9, 9]) == company(nil))
        let one = CBv2MTPDepthController(
            maxDepth: 4, fixedDepth: nil, useCommittedDecodeBaseline: true, requestProbeDepth: 2,
            loneRoundCosts: [1.1])
        for _ in 0 ..< 3 {
            one.observeCommittedDecodeInterval(decodeRowBucket: 1, wallTimeNanos: Self.plainNanos)
        }
        let decisions = Self.run(one, rounds: 40, accepted: { $0 })
        #expect(decisions.prefix(8).allSatisfy { $0.depth == 2 })
        #expect(decisions.dropFirst(8).allSatisfy { $0.depth == 1 })
    }

    @Test func eachRequestOpensWithItsProbeWindow() {
        let controller = Self.controller()
        Self.calibrate(controller)
        let probe = controller.select(plannedDecodeRows: 1, canSpeculate: true)
        #expect(probe.depth == 2 && probe.reason == "probe" && probe.isExploration)
        // The whole window runs at the probe depth.
        let window = Self.run(controller, rounds: 8, accepted: { $0 })
        #expect(window.allSatisfy { $0.depth == 2 })
    }

    /// Every draft kept: the request goes as deep as the cap once each depth's round cost is measured, and stays.
    @Test func aRequestThatAcceptsGoesDeepAndStays() {
        let controller = Self.controller()
        Self.calibrate(controller)
        let decisions = Self.run(controller, rounds: 8 * 8, accepted: { $0 })
        // Depths 1, 3 and 4 are each measured once (one window), then the deepest wins.
        #expect(Set(decisions.map(\.depth)).isSuperset(of: [1, 2, 3, 4]))
        #expect(decisions.suffix(16).allSatisfy { $0.depth == 4 && !$0.isExploration })
    }

    /// Nothing kept: ordinary decode after the probe; re-probes after 128, then 256, then every 512 tokens.
    @Test func aLosingRequestBacksItsProbesOff() {
        let controller = Self.controller()
        controller.beginWorkload(rowIDs: [CBv2RequestID(1)])
        Self.calibrate(controller)
        // An earlier request measured every depth's round cost (it survives requests).
        Self.run(controller, rounds: 8 * 4, accepted: { _ in 0 })
        controller.beginWorkload(rowIDs: [CBv2RequestID(2)])
        var gaps: [Int] = []
        var plain = 0
        for decision in Self.run(controller, rounds: 2_500, accepted: { _ in 0 }) {
            if decision.reason == "unprofitable" {
                plain += 1
            } else if plain > 0 {
                gaps.append(plain)
                plain = 0
            }
        }
        #expect(gaps.count >= 4)
        #expect(Array(gaps.prefix(4)) == [128, 256, 512, 512])
    }

    /// A winning probe resets the back-off: after losses, a request whose drafts start to be kept gets its next
    /// probe after the base interval again once it leaves the speculative depth.
    @Test func aWinningProbeResetsTheBackOff() {
        let controller = Self.controller()
        controller.beginWorkload(rowIDs: [CBv2RequestID(1)])
        Self.calibrate(controller)
        Self.run(controller, rounds: 8 * 4, accepted: { _ in 0 })
        controller.beginWorkload(rowIDs: [CBv2RequestID(2)])
        // The opening probe and two re-probes lose: the next gap would be 512.
        Self.run(controller, rounds: 3 + 8 + 128 + 8 + 256 + 8 + 16, accepted: { _ in 0 })
        // Drafts now kept: the next probe wins and the request speculates.
        let winning = Self.run(controller, rounds: 600, accepted: { $0 })
        #expect(winning.suffix(8).allSatisfy { $0.depth > 0 })
        // Drafts rejected again: it returns to ordinary decode, and the next probe comes after the base interval.
        var plain = 0
        var gap: Int?
        for decision in Self.run(controller, rounds: 400, accepted: { _ in 0 }) {
            if decision.reason == "unprofitable" {
                plain += 1
            } else if plain > 0 {
                gap = plain
                break
            }
        }
        #expect(gap == CBv2MTPDepthController.probeBaseIntervalTokens)
    }

    /// Round costs are the engine's own and survive a request; acceptance does not, and the next request probes again.
    @Test func roundCostsSurviveRequestsAndAcceptanceDoesNot() throws {
        let controller = Self.controller()
        controller.beginWorkload(rowIDs: [CBv2RequestID(1)])
        Self.calibrate(controller)
        Self.run(controller, rounds: 8 * 5, accepted: { $0 })
        let measured = controller.snapshot().costInputs.filter { $0.depth > 0 }.map(\.depth)
        #expect(Set(measured) == [1, 2, 3, 4])
        controller.beginWorkload(rowIDs: [CBv2RequestID(2)])
        #expect(
            Set(controller.snapshot().costInputs.filter { $0.depth > 0 }.map(\.depth)) == [
                1, 2, 3, 4,
            ])
        #expect(controller.snapshot().conditionalAcceptance.isEmpty)
        for _ in 0 ..< 3 {
            #expect(
                controller.select(plannedDecodeRows: 1, canSpeculate: true).reason
                    == "warmup_chained_baseline")
            controller.observeCommittedDecodeInterval(
                decodeRowBucket: 1, wallTimeNanos: Self.plainNanos)
        }
        let probe = controller.select(plannedDecodeRows: 1, canSpeculate: true)
        #expect(probe.reason == "probe" && probe.depth == 2)
        // Costs are known: a winning request goes straight to the best depth after its probe.
        let next = Self.run(controller, rounds: 8 + 1, accepted: { $0 })
        #expect(next.last?.depth == 4)
    }

    /// Without the setting, the incremental controller is unchanged: no probe, and positive-depth costs reset.
    @Test func withoutTheSettingTheIncrementalControllerIsUnchanged() {
        let controller = Self.controller(probe: nil)
        Self.calibrate(controller)
        let first = controller.select(plannedDecodeRows: 1, canSpeculate: true)
        #expect(first.depth == 1 && first.reason == "explore_cost")
        #expect(
            CBv2MTPConfig(
                enabled: true, maxDraftTokens: 4, fixedDraftTokens: 1, requestProbeDepth: 2
            )
            .requestProbeDepth == nil)
        #expect(
            CBv2MTPConfig(enabled: true, maxDraftTokens: 4, requestProbeDepth: 9).requestProbeDepth
                == 4)
        #expect(
            CBv2MTPConfig(enabled: true, maxDraftTokens: 0, requestProbeDepth: 2).requestProbeDepth
                == nil)
    }

    /// Every draft rejected under a plan ceiling (the driver's automatic envelope: rows x (1 + depth) <= 8 on M3-M5,
    /// <= 4 on M1/M2). Returns ordinary steps, the deepest depth asked for, and the decisions' reasons.
    static func rejectedUnderCeiling(rows: Int, ceiling: Int, steps: Int)
        -> (plain: Int, deepest: Int, reasons: Set<String>)
    {
        let controller = Self.controller()
        let bucket = CBv2MTPDepthController.decodeRowBucket(rows)
        let warmup = controller.select(
            plannedDecodeRows: rows, canSpeculate: true, depthCeiling: ceiling)
        _ = controller.recordFinalizedStep(
            decision: warmup, actualDepth: 0, wallTimeNanos: plainNanos, costEligible: true,
            chained: false, finalizedPlainWork: true, finalizedVerification: false)
        for _ in 0 ..< 3 {
            _ = controller.select(
                plannedDecodeRows: rows, canSpeculate: true, depthCeiling: ceiling)
            controller.observeCommittedDecodeInterval(
                decodeRowBucket: bucket, wallTimeNanos: plainNanos)
        }
        var plain = 0
        var deepest = 0
        var reasons: Set<String> = []
        for _ in 0 ..< steps {
            let decision = controller.select(
                plannedDecodeRows: rows, canSpeculate: true, depthCeiling: ceiling)
            deepest = max(deepest, decision.depth)
            reasons.insert(decision.reason)
            if decision.depth == 0 {
                plain += 1
                _ = controller.recordFinalizedStep(
                    decision: decision, actualDepth: 0, wallTimeNanos: plainNanos,
                    costEligible: true, chained: true, finalizedPlainWork: true,
                    finalizedVerification: false)
                controller.observeCommittedDecodeInterval(
                    decodeRowBucket: bucket, wallTimeNanos: plainNanos)
            } else {
                controller.observeAcceptance(
                    decodeRowBucket: bucket, drafted: decision.depth, accepted: 0)
                controller.recordCommittedVerification(
                    decision: decision, wallTimeNanos: roundNanos(decision.depth),
                    committedTokens: rows, rowCount: rows)
            }
        }
        return (plain, deepest, reasons)
    }

    /// The envelope's ceilings: M3-M5 with 1 (none), 2 (depth 3) and 3-4 rows (depth 1); M1/M2 with 1 (depth 3) and
    /// 2 rows (depth 1). The request probes and measures within the ceiling, then decodes ordinarily.
    @Test(arguments: [(1, 4), (2, 3), (3, 1), (4, 1), (1, 3), (2, 1)])
    func aRejectedRequestReturnsToOrdinaryDecodeUnderTheCeiling(rows: Int, ceiling: Int) {
        let result = Self.rejectedUnderCeiling(rows: rows, ceiling: ceiling, steps: 2_000)
        #expect(result.deepest == ceiling)
        #expect(result.plain >= 1_850, "ordinary steps \(result.plain)")
    }

    /// A plan that cannot speculate (5+ rows on M3-M5, 3+ on M1/M2) decodes ordinarily and leaves the request's
    /// opening probe due.
    @Test func aCeilingOfZeroDecodesOrdinarilyAndKeepsTheProbeDue() {
        let result = Self.rejectedUnderCeiling(rows: 6, ceiling: 0, steps: 200)
        #expect(result.plain == 200 && result.reasons == ["automatic_envelope_plain"])
        let controller = Self.controller()
        Self.calibrate(controller)
        let blocked = controller.select(plannedDecodeRows: 1, canSpeculate: true, depthCeiling: 0)
        #expect(blocked.depth == 0 && blocked.reason == "automatic_envelope_plain")
        _ = controller.recordFinalizedStep(
            decision: blocked, actualDepth: 0, wallTimeNanos: Self.plainNanos, costEligible: true,
            chained: true, finalizedPlainWork: true, finalizedVerification: false)
        let opened = controller.select(plannedDecodeRows: 1, canSpeculate: true, depthCeiling: 4)
        #expect(opened.reason == "probe" && opened.depth == 2)
    }

    /// Probe outcomes are counted by completed probe window: a probe followed by a depth with no measured round cost
    /// is `measuring` (neither a win nor a loss), one followed by a speculative depth is `won`, one followed by
    /// ordinary decode is `lost`.
    /// A later request's three chained intervals (the isolated warmup survives requests).
    static func rebaseline(_ controller: CBv2MTPDepthController) {
        for _ in 0 ..< 3 {
            #expect(
                controller.select(plannedDecodeRows: 1, canSpeculate: true).reason
                    == "warmup_chained_baseline")
            controller.observeCommittedDecodeInterval(decodeRowBucket: 1, wallTimeNanos: plainNanos)
        }
    }

    @Test func probeOutcomesAreCountedByWindow() {
        let controller = Self.controller()
        controller.beginWorkload(rowIDs: [CBv2RequestID(1)])
        Self.calibrate(controller)
        Self.run(controller, rounds: 8, accepted: { $0 })
        #expect(controller.probeOutcomes == ["measuring": 1])
        Self.run(controller, rounds: 8 * 3, accepted: { $0 })  // depths 1, 3 and 4 measured
        controller.beginWorkload(rowIDs: [CBv2RequestID(2)])
        Self.rebaseline(controller)
        Self.run(controller, rounds: 8, accepted: { $0 })
        #expect(controller.probeOutcomes == ["measuring": 1, "won": 1])
        controller.beginWorkload(rowIDs: [CBv2RequestID(3)])
        Self.rebaseline(controller)
        Self.run(controller, rounds: 8, accepted: { _ in 0 })
        #expect(controller.probeOutcomes == ["measuring": 1, "won": 1, "lost": 1])
    }
}
