// CBv2MTPDepthController.swift
//
// Step-global adaptive depth selection for rectangular MTP verification.
// One controller belongs to one EngineV2, so model build, assistant revision,
// chip class, and target/assistant quantization are naturally isolated by the
// loaded engine. Within that engine, learned state is keyed by the planned
// decode-row bucket. Adaptive stateless workload estimates reset across
// request generations; exact verification-shape warmup persists.

import Foundation

struct CBv2MTPDepthDecision: Equatable {
    let depth: Int
    let decodeRowBucket: Int
    let reason: String
    let isExploration: Bool
}

struct CBv2MTPControllerSnapshot {
    let selectedDepth: Int
    let decodeRowBucket: Int
    let conditionalAcceptance: [Double]
    let costInputs: [CBv2MTPCostInput]
}

/// Cost attribution attached to one launched engine step. The timestamp is
/// host-only; observing it at finalize adds no MLX synchronization.
struct CBv2MTPStepMeasurement {
    let decision: CBv2MTPDepthDecision
    let actualDepth: Int
    let costEligible: Bool
    /// True when this interval overlaps either predecessor finalization or
    /// successor construction because the step participated in a chain.
    var chained: Bool
    let seedOnly: Bool
    /// Captured at launch so finalizing an older chained step cannot train a reused ID.
    var workloadGeneration: UInt64? = nil
    /// Physical target decode columns of the plan (`draftRows * (depth + 1) +
    /// fixedRows`), only filled when the verify-width planner is enabled.
    var plannedVerifyWidth: Int = 0

    func excludingAssistantPrefill(_ includesPrefill: Bool) -> Self {
        .init(
            decision: decision, actualDepth: actualDepth,
            costEligible: costEligible && !includesPrefill,
            chained: chained, seedOnly: seedOnly,
            workloadGeneration: workloadGeneration,
            plannedVerifyWidth: plannedVerifyWidth)
    }
}

final class CBv2MTPDepthController {
    private static let costAlpha = 0.3
    private static let costClampFraction = 0.25
    private static let acceptanceAlpha = 0.1
    private static let acceptanceMinSamples = 10
    private static let hysteresisFraction = 0.05
    private static let baseProbeInterval = 8
    private static let maxProbeInterval = 256
    private static let committedBaselineMinSamples = 3
    /// Request-probe mode (`requestProbeDepth`): ordinary decode re-probes
    /// after this many tokens, doubling after each losing probe up to the
    /// maximum and back to the base after a winning one.
    static let probeBaseIntervalTokens = 128
    static let probeMaxIntervalTokens = 512
    /// Request-probe mode: a position's acceptance is trusted after this many
    /// observations (one probe window gives eight).
    private static let probeTrustedSamples = 4

    private struct CostState {
        var samples = 0
        var ewmaNanos = 0.0
        var totalNanos: UInt64 = 0

        mutating func observe(_ nanos: UInt64, clampInnovation: Bool = true) {
            guard nanos > 0 else { return }
            let sample = Double(nanos)
            if samples == 0 {
                ewmaNanos = sample
            } else {
                let limit = SelfLimit.fraction * ewmaNanos
                let innovation =
                    clampInnovation
                    ? min(max(sample - ewmaNanos, -limit), limit) : sample - ewmaNanos
                ewmaNanos += CBv2MTPDepthController.costAlpha * innovation
            }
            samples += 1
            totalNanos &+= nanos
        }

        private enum SelfLimit {
            static let fraction = CBv2MTPDepthController.costClampFraction
        }
    }

    private struct AcceptanceState {
        /// Index zero is unused so the draft-position math is 1-based.
        var rates: [Double] = [0]
        var seen: [Int] = [0]
        /// Observations before a position is trusted.
        var minimumSamples = CBv2MTPDepthController.acceptanceMinSamples
        /// Average the first observations (weight 1/n until the EWMA's own
        /// weight is larger) instead of starting from the first outcome.
        var averagesFirstSamples = false

        mutating func observe(drafted: Int, accepted: Int) {
            guard drafted > 0 else { return }
            for position in 1 ... drafted {
                if accepted < position - 1 { break }
                grow(to: position)
                let outcome = accepted >= position ? 1.0 : 0.0
                if seen[position] == 0 {
                    rates[position] = outcome
                } else {
                    let weight =
                        averagesFirstSamples
                        ? max(
                            CBv2MTPDepthController.acceptanceAlpha, 1 / Double(seen[position] + 1))
                        : CBv2MTPDepthController.acceptanceAlpha
                    rates[position] += weight * (outcome - rates[position])
                }
                seen[position] += 1
            }
        }

        func rate(at position: Int) -> Double {
            if position > 0, position < seen.count,
                seen[position] >= minimumSamples
            {
                return rates[position]
            }
            guard position > 1 else { return 1 }
            for prior in stride(from: position - 1, through: 1, by: -1) {
                if prior < seen.count,
                    seen[prior] >= minimumSamples
                {
                    return rates[prior]
                }
            }
            return 1
        }

        func expectedCommitted(depth: Int) -> Double {
            guard depth > 0 else { return 1 }
            var total = 1.0
            var prefixProbability = 1.0
            for position in 1 ... depth {
                prefixProbability *= rate(at: position)
                total += prefixProbability
            }
            return total
        }

        var frontier: Int {
            var result = 0
            guard seen.count > 1 else { return result }
            for position in 1 ..< seen.count {
                guard seen[position] >= minimumSamples else {
                    break
                }
                result = position
            }
            return result
        }

        var trustedRates: [Double] {
            guard frontier > 0 else { return [] }
            return (1 ... frontier).map { rates[$0] }
        }

        private mutating func grow(to position: Int) {
            while seen.count <= position {
                seen.append(0)
                rates.append(0)
            }
        }
    }

    private struct BucketState {
        var costs: [Int: CostState] = [:]
        var committedBaseline = CostState()
        var committedTokensPerRow: [Int: Double] = [:]
        var committedWindow: CBv2MTPCommittedWindow?
        var acceptance = AcceptanceState()
        var activeDepth = 0
        var probeInterval = CBv2MTPDepthController.baseProbeInterval
        var roundsSinceProbe = 0
        /// Planned depths a narrowed round executed below (recorded only with
        /// `recordsExecutedDraftDepth`): exploration does not pick them again.
        var narrowedDepths: Set<Int> = []
        /// Request-probe mode: one round's measured cost by depth (a window's
        /// charged time over its charged rounds, `roundNanos`), kept across requests.
        var roundCosts: [Int: CostState] = [:]
        /// Request-probe mode: this request's opening probe is still due.
        var probeDue = true
        /// Request-probe mode: ordinary decode re-probes after `plainGapTokens`
        /// tokens; each return to ordinary decode takes that gap from the
        /// back-off, `nextPlainGapTokens`.
        var plainTokensSinceProbe = 0
        var plainGapTokens = CBv2MTPDepthController.probeBaseIntervalTokens
        var nextPlainGapTokens = CBv2MTPDepthController.probeBaseIntervalTokens
        /// Request-probe mode: the deepest depth the last selection's plan
        /// could run (the driver's automatic verification envelope).
        var depthCeiling: Int?
    }

    let maxDepth: Int
    /// Key controller state by exact planned decode rows instead of the
    /// power-of-two bucket (`exactWidthKeys`). Off preserves bucket sharing.
    let exactWidthKeys: Bool
    let fixedDepth: Int?
    /// Fixed depth by planned decode rows (`CBv2MTPConfig.fixedDraftTokensByDecodeRows`).
    let fixedDepthByDecodeRows: [Int]?
    /// Most depth by planned decode rows (entry `rows - 1`; wider plans take
    /// the last entry), from the drafter's
    /// `CBv2MTPRequestStatefulDrafter.cohortMaximumDraftDepth(decodeRows:)`.
    /// Every decision for that width, fixed, offered, explored or probed,
    /// stays at or below it. Nil: no cap.
    private(set) var maxDepthByDecodeRows: [Int]?
    let usesCommittedDecodeBaseline: Bool
    /// Whether narrowed rounds record executed depth (`recordsExecutedDraftDepth`).
    let recordsExecutedDraftDepth: Bool
    /// `CBv2MTPConfig.requestProbeDepth`, in committed-baseline adaptive mode only.
    let requestProbeDepth: Int?
    /// `CBv2MTPConfig.probedDraftTokensByDecodeRows` is set: two or more rows
    /// draft at the plan's ceiling, without probes.
    let probesLoneRowOnly: Bool
    /// Request-probe mode, a row that decodes alone: what a round costs by
    /// depth in plain steps (entry 0: one draft), instead of this engine's
    /// measured times (`CBv2MTPDrafter.loneRoundCosts`). Its depths then follow
    /// from its own drafts alone, not from the clock, earlier requests or a
    /// fresh engine. Depths past the last entry are not chosen. nil: measured.
    let loneRoundCosts: [Double]?
    /// Request-probe mode, a row that decodes alone: what the measured time of its
    /// rounds is multiplied by (entry 0: one draft; a depth past the last entry
    /// takes the last one), by whether the row draws its tokens. It enters
    /// `roundCosts` when a window is measured, because that memory outlives the
    /// request and the next one may be of the other kind. Plain steps, also one a
    /// window charges before its first round, and all other stored values stay as
    /// measured. `loneRoundCosts` leaves nothing measured, so it wins. nil: as measured.
    let loneRoundCostFactors: [CBv2MTPRoundCostFactor]?
    private var buckets: [Int: BucketState] = [:]
    /// Request-probe mode: completed probe windows by outcome since the
    /// engine started: `won` (a depth beat ordinary decode), `lost` (ordinary
    /// decode followed) and `measuring` (an unmeasured depth runs next).
    private(set) var probeOutcomes: [String: Int] = [:]
    private struct VerificationShape: Hashable {
        let rowCount: Int
        let depth: Int
    }

    private var warmedVerificationShapes: Set<VerificationShape> = []

    /// What plain-step rounds (`CBv2MTPPlainStepWindow`) learn, apart from what
    /// all other rows learn: their rounds cost more, and one shared price would
    /// move the draft places of the next request, whose words depend on them.
    /// Holds the other side's state while one side decodes.
    private var otherRounds: (buckets: [Int: BucketState], warmed: Set<VerificationShape>) = (
        [:], []
    )
    private(set) var learnsPlainStepRounds = false
    /// Per-bucket acceptance gates of a fixed depth (`CBv2MTPFixedDepthGate`).
    private var fixedGates: [Int: CBv2MTPFixedDepthGate] = [:]
    private var fixedGateRows: [CBv2RequestID] = []
    private var workloadRows: [CBv2RequestID] = []
    /// Whether the row that decodes alone draws its tokens (`loneRoundCostFactors`).
    private var workloadDraws = false
    private var lastDecision = CBv2MTPDepthDecision(
        depth: 0, decodeRowBucket: 0, reason: "inactive", isExploration: false)

    init(
        maxDepth: Int, fixedDepth: Int?, fixedDepthByDecodeRows: [Int]? = nil,
        maxDepthByDecodeRows: [Int]? = nil, useCommittedDecodeBaseline: Bool = false,
        exactWidthKeys: Bool = false, recordsExecutedDraftDepth: Bool = false,
        requestProbeDepth: Int? = nil,
        probesLoneRowOnly: Bool = false, loneRoundCosts: [Double]? = nil,
        loneRoundCostFactors: [CBv2MTPRoundCostFactor]? = nil
    ) {
        let resolvedMax = min(max(maxDepth, 0), CBv2MTPConfig.testedMaxDraftTokens)
        self.maxDepth = resolvedMax
        self.exactWidthKeys = exactWidthKeys
        self.fixedDepth = fixedDepth.map { min(max($0, 0), resolvedMax) }
        // Only a fixed depth takes a width table; an empty table is none.
        let table =
            fixedDepth == nil || fixedDepthByDecodeRows?.isEmpty != false
            ? nil : fixedDepthByDecodeRows
        self.fixedDepthByDecodeRows = table.map { $0.map { min(max($0, 0), resolvedMax) } }
        self.maxDepthByDecodeRows = Self.resolvedCaps(maxDepthByDecodeRows, maximum: resolvedMax)
        self.usesCommittedDecodeBaseline = useCommittedDecodeBaseline && fixedDepth == nil
        self.recordsExecutedDraftDepth = recordsExecutedDraftDepth
        self.requestProbeDepth =
            self.usesCommittedDecodeBaseline && resolvedMax > 0
            ? requestProbeDepth.map { min(max($0, 1), resolvedMax) } : nil
        self.probesLoneRowOnly = probesLoneRowOnly && self.requestProbeDepth != nil
        self.loneRoundCosts =
            self.requestProbeDepth != nil && loneRoundCosts?.isEmpty == false ? loneRoundCosts : nil
        self.loneRoundCostFactors =
            self.requestProbeDepth != nil && self.loneRoundCosts == nil
                && loneRoundCostFactors?.isEmpty == false ? loneRoundCostFactors : nil
    }

    /// The constant round costs of this bucket; nil where it measures them. Plain-step
    /// rounds measure theirs: no draft place can change their words.
    private func constantCosts(bucket: Int) -> [Double]? {
        bucket == 1 && !learnsPlainStepRounds ? loneRoundCosts : nil
    }

    /// The factors on this bucket's measured round costs; nil where they count as measured,
    /// as plain-step rounds do.
    private func costFactors(bucket: Int) -> [CBv2MTPRoundCostFactor]? {
        bucket == 1 && !learnsPlainStepRounds ? loneRoundCostFactors : nil
    }

    /// One round's time in a measured window, its rounds on the scale of `loneRoundCostFactors`.
    private func roundNanos(_ window: CBv2MTPCommittedWindow) -> UInt64 {
        let rounds = UInt64(window.timedRounds)
        let depth = window.decision.depth
        guard let factors = costFactors(bucket: window.decision.decodeRowBucket) else {
            return window.wallTimeNanos / rounds
        }
        CBv2WayCounts.took(workloadDraws ? .scaledDrawnWindows : .scaledGreedyWindows, depth)
        let entry = factors[min(depth, factors.count) - 1]
        let factor = workloadDraws ? entry.drawn : entry.greedy
        guard factor != 1 else { return window.wallTimeNanos / rounds }
        let scaled = Double(window.wallTimeNanos - window.seedNanos) * factor
        return UInt64((scaled + Double(window.seedNanos)) / Double(rounds))
    }

    /// A bucket's empty state; request-probe mode trusts acceptance sooner
    /// and averages its first observations.
    private func freshBucket() -> BucketState {
        var state = BucketState()
        if requestProbeDepth != nil {
            state.acceptance.minimumSamples = Self.probeTrustedSamples
            state.acceptance.averagesFirstSamples = true
        }
        return state
    }

    /// What survives a request generation: the isolated depth-zero warmup,
    /// and in request-probe mode every depth's measured cost (a property of
    /// this engine, not of the request).
    private func survivingState(_ previous: BucketState) -> BucketState {
        var fresh = freshBucket()
        fresh.costs[0] = previous.costs[0]
        if requestProbeDepth != nil {
            fresh.costs = previous.costs
            fresh.roundCosts = previous.roundCosts
        }
        return fresh

    }

    /// A round planned at `plannedDepth` verified only `actualDepth` columns
    /// (a width gate narrowed it). With executed-depth recording on, remember
    /// the planned depth as unexecutable for this bucket so the adaptive
    /// controller's unsampled search and probe do not pick it again.
    func noteNarrowedExecution(
        decodeRowBucket: Int, plannedDepth: Int, actualDepth: Int
    ) {
        guard recordsExecutedDraftDepth, decodeRowBucket > 0,
            plannedDepth > 0, plannedDepth > actualDepth
        else { return }
        var state = buckets[decodeRowBucket] ?? BucketState()
        state.narrowedDepths.insert(plannedDepth)
        buckets[decodeRowBucket] = state
    }

    /// Entries clamped to `0 ... maximum`; an empty table is none.
    private static func resolvedCaps(_ caps: [Int]?, maximum: Int) -> [Int]? {
        guard let caps, !caps.isEmpty else { return nil }
        return caps.map { min(max($0, 0), maximum) }
    }

    /// Replaces the width caps (`CBv2MTPRoundDriver`'s test hook).
    func setMaxDepthByDecodeRows(_ caps: [Int]?) {
        maxDepthByDecodeRows = Self.resolvedCaps(caps, maximum: maxDepth)
    }

    /// The width cap for a plan of `plannedDecodeRows` decode rows; nil when
    /// there is no table.
    func depthCap(plannedDecodeRows: Int) -> Int? {
        guard let caps = maxDepthByDecodeRows, plannedDecodeRows > 0 else { return nil }
        return caps[min(plannedDecodeRows, caps.count) - 1]
    }

    static func decodeRowBucket(_ rows: Int) -> Int {
        guard rows > 0 else { return 0 }
        var bucket = 1
        while bucket < rows { bucket *= 2 }
        return bucket
    }

    /// The state key for a plan of `plannedDecodeRows` decode rows: its exact
    /// row count when `exactWidthKeys` is on, else the power-of-two bucket.
    /// Widths sharing a bucket otherwise share cost and acceptance estimates.
    func rowKey(_ plannedDecodeRows: Int) -> Int {
        guard plannedDecodeRows > 0 else { return 0 }
        return exactWidthKeys ? plannedDecodeRows : Self.decodeRowBucket(plannedDecodeRows)
    }

    /// `depthCeiling` is the deepest depth the plan can run (the driver's
    /// automatic verification envelope). Request-probe mode probes, measures
    /// and chooses only depths within it; the incremental mode ignores it.
    func preview(
        plannedDecodeRows: Int, canSpeculate: Bool, depthCeiling: Int? = nil
    ) -> CBv2MTPDepthDecision {
        decide(
            plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate,
            depthCeiling: depthCeiling, mutate: false)
    }

    func select(
        plannedDecodeRows: Int, canSpeculate: Bool, depthCeiling: Int? = nil
    ) -> CBv2MTPDepthDecision {
        decide(
            plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate,
            depthCeiling: depthCeiling, mutate: true)
    }

    /// Request membership changes require a fresh ordinary baseline and fresh
    /// workload profitability. Keep only shape warmup knowledge across requests.
    func beginWorkload(
        rowIDs: [CBv2RequestID], plainStepRounds: Bool = false, draws: Bool = false
    ) {
        guard usesCommittedDecodeBaseline else { return }
        let sameRows = Set(rowIDs) == Set(workloadRows)
        guard !sameRows || plainStepRounds != learnsPlainStepRounds else { return }
        if !rowIDs.isEmpty, plainStepRounds != learnsPlainStepRounds { changeSides() }
        guard !sameRows else { return }
        workloadRows = rowIDs
        workloadDraws = draws
        renewBothSides(rowKey(rowIDs.count))
    }

    private func changeSides() {
        learnsPlainStepRounds.toggle()
        for bucket in buckets.keys { buckets[bucket]?.committedWindow = nil }
        let left = (buckets: buckets, warmed: warmedVerificationShapes)
        (buckets, warmedVerificationShapes) = otherRounds
        otherRounds = left
        // The isolated plain step belongs to both: it is the same step on either
        // side, and the first request after it does not take another one.
        for (bucket, state) in left.buckets where buckets[bucket]?.costs[0] == nil {
            guard let plain = state.costs[0] else { continue }
            buckets[bucket, default: freshBucket()].costs[0] = plain
        }
    }

    private func renewBothSides(_ bucket: Int) {
        guard bucket > 0 else { return }
        buckets[bucket] = survivingState(buckets[bucket] ?? freshBucket())
        if let other = otherRounds.buckets[bucket] {
            otherRounds.buckets[bucket] = survivingState(other)
        }
    }

    /// Back to a fresh controller's learning: every bucket's costs, baseline,
    /// acceptance and probe cadence, and the workload. Compiled verification
    /// shapes stay known. Idle engine only (engine queue).
    func resetLearning() {
        buckets.removeAll(keepingCapacity: false)
        otherRounds.buckets.removeAll(keepingCapacity: false)
        workloadRows.removeAll(keepingCapacity: false)
    }

    /// Finishing a request ends this workload generation even if the caller
    /// later reuses its numeric ID. Old in-flight observations must be dropped
    /// by the driver; only shape knowledge and isolated depth-zero warmup survive.
    func invalidateWorkload() {
        guard usesCommittedDecodeBaseline else { return }
        let bucket = rowKey(workloadRows.count)
        workloadRows.removeAll(keepingCapacity: true)
        renewBothSides(bucket)
    }

    /// Invalid/cohort-changing work cannot extend a contiguous observation.
    /// Discard incomplete learning windows; all executed work remains in the
    /// driver's cumulative telemetry, and ordinary request limits still win.
    func cancelCommittedWindow(decodeRowBucket: Int) {
        guard usesCommittedDecodeBaseline else { return }
        buckets[decodeRowBucket]?.committedWindow = nil
    }

    /// Update profitability only after a bounded contiguous window. Both
    /// seed and verify outputs accompany their time, and a lone rejected
    /// token cannot replace an otherwise profitable active-mode estimate.
    @discardableResult
    func recordCommittedVerification(
        decision: CBv2MTPDepthDecision, wallTimeNanos: UInt64,
        committedTokens: Int, rowCount: Int, seedNanos: UInt64 = 0
    ) -> Bool {
        guard usesCommittedDecodeBaseline, decision.depth > 0,
            decision.depth <= maxDepth, wallTimeNanos > 0,
            committedTokens > 0, rowCount > 0,
            rowKey(rowCount) == decision.decodeRowBucket
        else {
            cancelCommittedWindow(decodeRowBucket: decision.decodeRowBucket)
            return false
        }
        var state = buckets[decision.decodeRowBucket] ?? freshBucket()
        var window =
            state.committedWindow
            ?? CBv2MTPCommittedWindow(decision: decision, rowCount: rowCount)
        guard window.decision.depth == decision.depth, window.rowCount == rowCount else {
            state.committedWindow = nil
            buckets[decision.decodeRowBucket] = state
            return false
        }
        // Buckets group costs, but Metal verifies the exact physical row count.
        // Three and four rows share a bucket without sharing their first compile.
        let warmup = warmedVerificationShapes.insert(
            VerificationShape(rowCount: rowCount, depth: decision.depth)
        ).inserted
        window.observe(
            wallTimeNanos: wallTimeNanos, committedTokens: committedTokens, warmup: warmup,
            seedNanos: seedNanos)
        guard window.isComplete else {
            state.committedWindow = window
            buckets[decision.decodeRowBucket] = state
            return false
        }
        state.committedWindow = nil
        if requestProbeDepth != nil, window.timedRounds > 0 {
            var round = state.roundCosts[decision.depth] ?? CostState()
            round.observe(roundNanos(window), clampInnovation: false)
            state.roundCosts[decision.depth] = round
        }
        var wall = state.costs[decision.depth] ?? CostState()
        // Use identical EWMA weights for whole-window time and outputs.
        // Clamping time alone would undercharge seed transitions while
        // crediting every extra output, manufacturing apparent profit.
        wall.observe(window.wallTimeNanos, clampInnovation: false)
        state.costs[decision.depth] = wall
        let tokensPerRow = Double(window.committedTokens) / Double(rowCount)
        let previous = state.committedTokensPerRow[decision.depth] ?? tokensPerRow
        state.committedTokensPerRow[decision.depth] =
            previous + Self.costAlpha * (tokensPerRow - previous)
        complete(window.decision, state: &state)
        buckets[decision.decodeRowBucket] = state
        return true
    }

    func observeAcceptance(decodeRowBucket: Int, drafted: Int, accepted: Int) {
        guard decodeRowBucket > 0, drafted > 0 else { return }
        var state = buckets[decodeRowBucket] ?? freshBucket()
        state.acceptance.observe(drafted: drafted, accepted: accepted)
        buckets[decodeRowBucket] = state
        if fixedDepth != nil, CBv2MTPFixedDepthGate.enabled {
            fixedGates[decodeRowBucket, default: CBv2MTPFixedDepthGate()].observe(
                drafted: drafted, accepted: accepted)
        }
    }

    /// A different set of rows is a different text: its gate starts fresh.
    func beginFixedGateRows(_ rowIDs: [CBv2RequestID]) {
        guard fixedDepth != nil, rowIDs != fixedGateRows else { return }
        fixedGateRows = rowIDs
        fixedGates.removeAll(keepingCapacity: true)
    }

    func observeCost(decodeRowBucket: Int, depth: Int, wallTimeNanos: UInt64) {
        guard decodeRowBucket > 0, depth >= 0, depth <= maxDepth, wallTimeNanos > 0 else {
            return
        }
        var state = buckets[decodeRowBucket] ?? freshBucket()
        var cost = state.costs[depth] ?? CostState()
        cost.observe(wallTimeNanos)
        state.costs[depth] = cost
        buckets[decodeRowBucket] = state
    }

    /// Record one non-overlapping steady ordinary-decode interval. The
    /// engine supplies commit-to-commit time for an unchanged row cohort,
    /// never a chained step's overlapping launch-to-finalize latency.
    func observeCommittedDecodeInterval(decodeRowBucket: Int, wallTimeNanos: UInt64) {
        guard usesCommittedDecodeBaseline, decodeRowBucket > 0, wallTimeNanos > 0 else { return }
        var state = buckets[decodeRowBucket] ?? freshBucket()
        state.committedBaseline.observe(wallTimeNanos)
        buckets[decodeRowBucket] = state
    }

    /// Retain one isolated warmup per bucket. Adaptive stateless target-prefix
    /// serving then calibrates its actual chained alternative separately;
    /// stateful/legacy policies continue using the isolated baseline.
    func requiresNonChainedDepthZeroProbe(_ decision: CBv2MTPDepthDecision) -> Bool {
        guard decision.depth == 0, decision.decodeRowBucket > 0,
            constantCosts(bucket: decision.decodeRowBucket) == nil
        else { return false }
        return buckets[decision.decodeRowBucket]?.costs[0] == nil
    }

    /// Commit one completed controller sample. Positive depths require a
    /// finalized verification at exactly the requested depth. Chained
    /// depth-zero work advances normal-round cadence but never contributes a
    /// wall-cost sample because its elapsed interval overlaps neighboring
    /// graph construction/finalization.
    @discardableResult
    func recordFinalizedStep(
        decision: CBv2MTPDepthDecision,
        actualDepth: Int,
        wallTimeNanos: UInt64,
        costEligible: Bool,
        chained: Bool,
        finalizedPlainWork: Bool,
        finalizedVerification: Bool
    ) -> Bool {
        guard decision.decodeRowBucket > 0,
            actualDepth == decision.depth,
            actualDepth >= 0,
            actualDepth <= maxDepth
        else { return false }

        if actualDepth > 0 {
            guard finalizedVerification, costEligible, !chained, wallTimeNanos > 0 else {
                return false
            }
        } else {
            guard finalizedPlainWork else { return false }
            if chained {
                var state = buckets[decision.decodeRowBucket] ?? freshBucket()
                // A warmup baseline must be measured non-chained. Once it
                // exists, completed chained target work may drive the bounded
                // exploration cadence without polluting the cost curve.
                guard
                    state.costs[0] != nil || constantCosts(bucket: decision.decodeRowBucket) != nil,
                    !decision.isExploration
                else { return false }
                complete(decision, state: &state)
                buckets[decision.decodeRowBucket] = state
                return true
            }
            guard costEligible, wallTimeNanos > 0 else { return false }
        }

        var state = buckets[decision.decodeRowBucket] ?? freshBucket()
        var cost = state.costs[actualDepth] ?? CostState()
        cost.observe(wallTimeNanos)
        state.costs[actualDepth] = cost
        complete(decision, state: &state)
        buckets[decision.decodeRowBucket] = state
        return true
    }

    func activeDepthForTesting(decodeRowBucket: Int) -> Int {
        buckets[decodeRowBucket]?.activeDepth ?? 0
    }

    /// The remembered cost of a round by depth, on the scale of the factors (`roundCosts`).
    func roundCostsForTesting(decodeRowBucket: Int) -> [Int: Double] {
        buckets[decodeRowBucket]?.roundCosts.mapValues(\.ewmaNanos) ?? [:]
    }

    func probeIntervalForTesting(decodeRowBucket: Int) -> Int {
        buckets[decodeRowBucket]?.probeInterval ?? Self.baseProbeInterval
    }

    func snapshot() -> CBv2MTPControllerSnapshot {
        var inputs: [CBv2MTPCostInput] = []
        for bucket in buckets.keys.sorted() {
            guard let state = buckets[bucket] else { continue }
            for depth in state.costs.keys.sorted() {
                guard let cost = effectiveCost(depth: depth, state: state) else { continue }
                inputs.append(
                    CBv2MTPCostInput(
                        decodeRowBucket: bucket,
                        depth: depth,
                        samples: cost.samples,
                        ewmaWallTimeNanos: UInt64(max(0, cost.ewmaNanos.rounded())),
                        totalWallTimeNanos: cost.totalNanos,
                        ewmaNanosPerCommittedToken: state.committedTokensPerRow[depth].map {
                            UInt64(max(0, (cost.ewmaNanos / $0).rounded()))
                        }))
            }
        }
        let state = buckets[lastDecision.decodeRowBucket]
        return CBv2MTPControllerSnapshot(
            selectedDepth: lastDecision.depth,
            decodeRowBucket: lastDecision.decodeRowBucket,
            conditionalAcceptance: state?.acceptance.trustedRates ?? [],
            costInputs: inputs)
    }

    private func decide(
        plannedDecodeRows: Int, canSpeculate: Bool, depthCeiling: Int?, mutate: Bool
    ) -> CBv2MTPDepthDecision {
        let bucket = rowKey(plannedDecodeRows)
        guard bucket > 0 else {
            return finish(
                CBv2MTPDepthDecision(
                    depth: 0, decodeRowBucket: 0, reason: "no_decode_rows",
                    isExploration: false),
                mutate: mutate)
        }
        guard canSpeculate, maxDepth > 0 else {
            if mutate { cancelCommittedWindow(decodeRowBucket: bucket) }
            return finish(
                CBv2MTPDepthDecision(
                    depth: 0, decodeRowBucket: bucket,
                    reason: maxDepth == 0 ? "max_depth_zero" : "ineligible",
                    isExploration: false),
                mutate: mutate)
        }
        let widthCap = depthCap(plannedDecodeRows: plannedDecodeRows)
        if let fixedDepth {
            let depth = fixedDepthByDecodeRows.map { table in
                min(fixedDepth, table[min(plannedDecodeRows, table.count) - 1])
            }
            let wanted = depth ?? fixedDepth
            let held = widthCap.map { min(wanted, $0) } ?? wanted
            // One-row plans: the fixed depth is a cap; the gate picks 1...cap.
            let gated =
                CBv2MTPFixedDepthGate.enabled && plannedDecodeRows == 1 && held > 1
                ? (fixedGates[bucket] ?? CBv2MTPFixedDepthGate()).depth(cap: held) : held
            return finish(
                CBv2MTPDepthDecision(
                    depth: gated, decodeRowBucket: bucket,
                    reason: gated < held
                        ? "fixed_acceptance_gate"
                        : held < wanted
                            ? "cohort_depth_cap" : depth == nil ? "fixed" : "fixed_by_rows",
                    isExploration: false),
                mutate: mutate)
        }

        let state = buckets[bucket] ?? freshBucket()
        let ceiling = min(maxDepth, widthCap ?? maxDepth, max(0, depthCeiling ?? maxDepth))
        if requestProbeDepth != nil, mutate {
            buckets[bucket, default: freshBucket()].depthCeiling = ceiling
        }
        if probesLoneRowOnly, plannedDecodeRows > 1, ceiling > 0 {
            return finish(
                CBv2MTPDepthDecision(
                    depth: ceiling, decodeRowBucket: bucket, reason: "probed_by_rows",
                    isExploration: false),
                mutate: mutate)
        }
        // Request-probe mode runs depths past the acceptance frontier; clamping
        // its open window to the frontier would change the depth and discard it.
        let limit =
            requestProbeDepth != nil
            ? ceiling : min(maxDepth, state.acceptance.frontier + 1, widthCap ?? maxDepth)
        let decision: CBv2MTPDepthDecision

        if state.costs[0] == nil, constantCosts(bucket: bucket) == nil {
            decision = CBv2MTPDepthDecision(
                depth: 0, decodeRowBucket: bucket, reason: "warmup_baseline",
                isExploration: true)
        } else if usesCommittedDecodeBaseline,
            state.committedBaseline.samples < Self.committedBaselineMinSamples
        {
            // Short requests simply remain ordinary decode. Calibration
            // cannot manufacture samples from seeds, prefill, or idle time.
            decision = CBv2MTPDepthDecision(
                depth: 0, decodeRowBucket: bucket, reason: "warmup_chained_baseline",
                isExploration: false)
        } else if let window = state.committedWindow {
            decision = CBv2MTPDepthDecision(
                depth: min(window.decision.depth, limit), decodeRowBucket: bucket,
                reason: window.decision.isExploration ? "explore_window" : "goodput_window",
                isExploration: window.decision.isExploration)
        } else if let probe = requestProbeDepth {
            decision = probeDecision(probe: probe, bucket: bucket, state: state, ceiling: ceiling)
        } else if let unsampled = (0 ... limit).first(where: {
            state.costs[$0] == nil && !state.narrowedDepths.contains($0)
        }) {
            decision = CBv2MTPDepthDecision(
                depth: unsampled, decodeRowBucket: bucket, reason: "explore_cost",
                isExploration: true)
        } else {
            let current = min(state.activeDepth, limit)
            let currentGoodput = goodput(depth: current, state: state)
            var best = current
            var bestGoodput = currentGoodput
            for depth in 0 ... limit {
                let candidate = goodput(depth: depth, state: state)
                if candidate > bestGoodput {
                    best = depth
                    bestGoodput = candidate
                }
            }

            var selected = current
            var reason = current == 0 ? "unprofitable" : "goodput"
            if best != current {
                if (usesCommittedDecodeBaseline && best == 0)
                    || currentGoodput <= 0
                    || bestGoodput >= currentGoodput * (1 + Self.hysteresisFraction)
                {
                    selected = best
                    reason = best == 0 ? "unprofitable" : "goodput"
                } else {
                    reason = "hysteresis"
                }
            }

            var explore = false
            let nextRounds = state.roundsSinceProbe + 1
            if nextRounds >= state.probeInterval {
                var probe = min(selected + 1, limit)
                while probe > selected, state.narrowedDepths.contains(probe) {
                    probe -= 1
                }
                if probe > selected {
                    selected = probe
                    reason = "explore_deeper"
                    explore = true
                }
            }
            decision = CBv2MTPDepthDecision(
                depth: selected, decodeRowBucket: bucket, reason: reason,
                isExploration: explore)
        }

        return finish(decision, mutate: mutate)
    }

    /// Request-probe mode, once the depth-zero baselines exist and no window
    /// is open: the request's opening probe, a backed-off re-probe from
    /// ordinary decode, or the depth the last completed window chose, all
    /// within the plan's ceiling. A plan the envelope keeps at depth zero
    /// decodes ordinarily (`automatic_envelope_plain`, distinct from the
    /// driver's `automatic_rectangular_limit` clamp) without touching the
    /// probe schedule.
    private func probeDecision(
        probe: Int, bucket: Int, state: BucketState, ceiling: Int
    ) -> CBv2MTPDepthDecision {
        guard ceiling > 0 else {
            return CBv2MTPDepthDecision(
                depth: 0, decodeRowBucket: bucket, reason: "automatic_envelope_plain",
                isExploration: false)
        }
        if state.probeDue
            || (state.activeDepth == 0 && state.plainTokensSinceProbe >= state.plainGapTokens)
        {
            return CBv2MTPDepthDecision(
                depth: min(probe, ceiling), decodeRowBucket: bucket, reason: "probe",
                isExploration: true)
        }
        return CBv2MTPDepthDecision(
            depth: min(state.activeDepth, ceiling), decodeRowBucket: bucket,
            reason: state.activeDepth == 0 ? "unprofitable" : "goodput", isExploration: false)
    }

    /// Request-probe mode, after a completed window: the depth with the highest
    /// expected goodput, the request's expected committed tokens per round
    /// (positions beyond the trusted ones take the last trusted rate) over this
    /// engine's measured round cost. Another depth must beat the current one
    /// (ordinary decode after a probe) by the hysteresis. A depth whose round
    /// cost was never measured comes first, for one window (`measuring`).
    /// Only depths within the plan's ceiling are measured or chosen.
    /// With `constants`, those are the costs and nothing is measured.
    private func depthAfterWindow(
        state: BucketState, constants: [Double]?
    ) -> (depth: Int, measuring: Bool) {
        let ceiling = min(
            maxDepth, state.depthCeiling ?? maxDepth, constants?.count ?? maxDepth)
        let plain = constants == nil ? effectiveCost(depth: 0, state: state)?.ewmaNanos ?? 0 : 1
        guard ceiling > 0, state.acceptance.frontier > 0, plain > 0 else { return (0, false) }
        func goodput(_ depth: Int) -> Double? {
            if depth == 0 { return 1 / plain }
            guard let round = constants?[depth - 1] ?? state.roundCosts[depth]?.ewmaNanos,
                round > 0
            else { return nil }
            return state.acceptance.expectedCommitted(depth: depth) / round
        }
        if let unmeasured = (1 ... ceiling).first(where: { goodput($0) == nil }) {
            return (unmeasured, true)
        }
        let current = min(state.activeDepth, ceiling)
        let currentGoodput = goodput(current) ?? 0
        var best = current
        var bestGoodput = currentGoodput
        for depth in 0 ... ceiling {
            if let candidate = goodput(depth), candidate > bestGoodput {
                best = depth
                bestGoodput = candidate
            }
        }
        if best != current, bestGoodput < currentGoodput * (1 + Self.hysteresisFraction) {
            return (current, false)
        }
        return (best, false)
    }

    /// Request-probe mode, for a decision `probeDecision` made: an ordinary
    /// step counts toward the next probe, and a completed window moves to the
    /// depth `depthAfterWindow` picks and updates the back-off.
    private func completeProbeDecision(
        _ decision: CBv2MTPDepthDecision, state: inout BucketState
    ) {
        guard decision.depth > 0 else {
            state.plainTokensSinceProbe += 1
            return
        }
        let wasProbe = decision.reason == "probe"
        let constants = constantCosts(bucket: decision.decodeRowBucket)
        let (next, measuring) = depthAfterWindow(state: state, constants: constants)
        if constants != nil { CBv2WayCounts.took(.constantRoundCosts, next) }
        if costFactors(bucket: decision.decodeRowBucket) != nil, !measuring {
            CBv2WayCounts.took(.scaledRoundCosts, next)
        }
        if wasProbe {
            let outcome = next == 0 ? "lost" : measuring ? "measuring" : "won"
            probeOutcomes[outcome, default: 0] += 1
        }
        state.activeDepth = next
        if wasProbe { state.probeDue = false }
        if next == 0 {
            // Ordinary decode for the current gap; a losing probe doubles the next one.
            state.plainTokensSinceProbe = 0
            state.plainGapTokens = state.nextPlainGapTokens
            if wasProbe {
                state.nextPlainGapTokens = min(
                    state.nextPlainGapTokens * 2, Self.probeMaxIntervalTokens)
            }
        } else if wasProbe, !measuring {
            // A winning probe resets the back-off; one that only measures a depth does not.
            state.nextPlainGapTokens = Self.probeBaseIntervalTokens
        }
    }

    private func complete(
        _ decision: CBv2MTPDepthDecision,
        state: inout BucketState
    ) {
        if requestProbeDepth != nil {
            // Only `probeDecision`'s decisions move the probe schedule; warmup,
            // driver clamps and tail clamps leave it as it was.
            if decision.reason == "probe" || decision.reason == "goodput"
                || decision.reason == "unprofitable"
            {
                completeProbeDecision(decision, state: &state)
            }
            return
        }
        if decision.isExploration {
            state.roundsSinceProbe = 0
            if decision.reason == "explore_deeper" {
                state.probeInterval = min(
                    state.probeInterval * 2, Self.maxProbeInterval)
            }
            return
        }
        if decision.depth != state.activeDepth {
            state.activeDepth = decision.depth
            state.probeInterval = Self.baseProbeInterval
            state.roundsSinceProbe = 0
        } else {
            state.roundsSinceProbe += 1
        }
    }

    private func effectiveCost(depth: Int, state: BucketState) -> CostState? {
        if depth == 0, usesCommittedDecodeBaseline,
            state.committedBaseline.samples >= Self.committedBaselineMinSamples
        {
            return state.committedBaseline
        }
        return state.costs[depth]
    }

    private func goodput(depth: Int, state: BucketState) -> Double {
        if usesCommittedDecodeBaseline, depth > 0,
            let tokens = state.committedTokensPerRow[depth],
            let cost = state.costs[depth], cost.ewmaNanos > 0
        {
            return tokens / cost.ewmaNanos
        }
        guard let cost = effectiveCost(depth: depth, state: state), cost.ewmaNanos > 0 else {
            return 0
        }
        return state.acceptance.expectedCommitted(depth: depth) / cost.ewmaNanos
    }

    private func finish(
        _ decision: CBv2MTPDepthDecision, mutate: Bool
    ) -> CBv2MTPDepthDecision {
        if mutate { lastDecision = decision }
        return decision
    }
}

/// Request-owned conditional acceptance estimates for the stateful MTP marginal
/// depth policy. Hardware cost observations deliberately do not live here.
struct CBv2MTPRequestAcceptanceState: Equatable {
    /// Bounded by each drafter's qualified captured-window contract.
    static let maximumDepth = 7
    private static let alpha = 0.15
    /// Share of the gap to the prior closed per target-only decode step.
    static let relaxationPerStep = 1.0 / 64

    static let prior: [Double] = (0 ..< maximumDepth).map { 0.85 * pow(0.98, Double($0)) }

    private(set) var probabilities: [Double] = CBv2MTPRequestAcceptanceState.prior

    /// One target-only decode step of a row whose depth policy chose no
    /// draft: every estimate moves `relaxationPerStep` of the way back to the
    /// prior. Rounds are the only other source of evidence, so without this
    /// a row that once chose depth zero would never draft again.
    mutating func relaxTowardPrior(steps: Int = 1) {
        guard steps > 0 else { return }
        let keep = pow(1 - Self.relaxationPerStep, Double(steps))
        for position in probabilities.indices {
            probabilities[position] =
                Self.prior[position] + (probabilities[position] - Self.prior[position]) * keep
        }
    }

    /// Records positions whose target outcome was actually observed and, after
    /// a fully accepted round, transfers bounded optimism to the next position.
    /// A truncation (stop, token budget, or common-width clamp) passes
    /// `rejectionObserved: false` and `endedByTruncation: true`, so it never
    /// manufactures either a failure or next-position optimism.
    mutating func observe(
        draftedDepth: Int,
        acceptedDepth: Int,
        rejectionObserved: Bool,
        endedByTruncation: Bool = false,
        optimismLimit: Int? = nil
    ) {
        let drafted = min(max(draftedDepth, 0), Self.maximumDepth)
        let accepted = min(max(acceptedDepth, 0), drafted)

        for position in 0 ..< accepted {
            probabilities[position] += Self.alpha * (1.0 - probabilities[position])
        }
        if rejectionObserved, accepted < drafted {
            probabilities[accepted] += Self.alpha * (0.0 - probabilities[accepted])
        } else if !rejectionObserved, !endedByTruncation,
            drafted > 0, accepted == drafted, drafted < Self.maximumDepth,
            drafted < (optimismLimit ?? Self.maximumDepth),
            probabilities[drafted] < 0.95
        {
            // A fully accepted round is bounded evidence that the hot chain
            // may profitably extend one position farther.
            probabilities[drafted] += Self.alpha * (0.95 - probabilities[drafted])
        }
    }
}

/// Engine-shared raw, nonchained wall-cost estimates for the marginal policy.
/// Callers record the isolated interval itself: seed-attributed cost has no
/// input in this API and therefore cannot contaminate the inferred slope.
struct CBv2MTPRawCostEstimator {
    static let bootstrapHeadStepCostRatio = 0.18
    private static let maximumDepth = CBv2MTPRequestAcceptanceState.maximumDepth
    private static let alpha = 0.3
    private static let clampFraction = 0.25

    private struct Cost {
        var samples = 0
        var ewmaNanos = 0.0

        mutating func observe(
            _ sample: Double, snapsDown: Bool = false, replacesIfLower: Bool = false
        ) {
            if samples == 0 {
                ewmaNanos = sample
            } else if snapsDown, sample < CBv2MTPRawCostEstimator.snapDownFraction * ewmaNanos {
                // Wall time only inflates (cold kernels, stalls); a sample
                // under half the estimate means the estimate itself is stale.
                ewmaNanos = sample
            } else if replacesIfLower, sample < ewmaNanos {
                // A cold outlier's re-measurement (`isColdOutlier`).
                ewmaNanos = sample
            } else {
                let limit = CBv2MTPRawCostEstimator.clampFraction * ewmaNanos
                let innovation = min(max(sample - ewmaNanos, -limit), limit)
                ewmaNanos += CBv2MTPRawCostEstimator.alpha * innovation
            }
            samples += 1
        }
    }

    /// Below this fraction of a refreshing estimate a sample replaces it.
    static let snapDownFraction = 0.5
    /// Isolated samples after which a refreshing estimator asks the policy to
    /// re-measure the measured positive depth it has gone longest without.
    static let staleProbeInterval = 64

    private var costs: [Int: Cost] = [:]
    private var warmedDepths: Set<Int> = []
    /// Isolated samples observed since each depth's own last sample.
    private var ages: [Int: Int] = [:]
    /// `CBv2MTPDrafter.refreshesColdCostEstimates`: the first isolated
    /// depth-zero sample is a warm-up too, a sample under half an estimate
    /// replaces it, and `staleProbeDepth` names depths due for re-measurement.
    let refreshesColdEstimates: Bool
    /// `CBv2MTPRoundDriver.coldRefreshEnabled` (every drafter): only a cold
    /// or outlying estimate changes (`isColdOutlier`). A sample under half an
    /// estimate replaces it, a sample under an outlier's estimate replaces
    /// it, and `coldProbeDepth` names an outlier depth due for
    /// re-measurement on a clock of plans (`notePlan`), which chained
    /// depth-zero plans advance too. Warm costs never form an outlier, so
    /// warm depth decisions are the same as without it.
    let refreshesColdOutliers: Bool

    init(refreshesColdEstimates: Bool = false, refreshesColdOutliers: Bool = false) {
        self.refreshesColdEstimates = refreshesColdEstimates
        self.refreshesColdOutliers = refreshesColdOutliers
    }

    /// An outlier is at least this factor off the warm cost relations.
    static let coldOutlierFactor = 1.5
    /// Plans an outlier depth waits for its first re-measurement; each one
    /// that leaves it an outlier doubles the wait up to the maximum.
    static let coldProbeBaseInterval = 8
    static let coldProbeMaximumInterval = 256

    /// Plans of this bucket, chained or not (`notePlan`).
    private var plans = 0
    private var lastSampledPlan: [Int: Int] = [:]
    private var coldProbeIntervals: [Int: Int] = [:]

    /// Advance the plan clock of `coldProbeDepth`: once per finalized step
    /// of the bucket, before that step's own sample.
    mutating func notePlan() {
        guard refreshesColdOutliers else { return }
        plans &+= 1
    }

    /// Whether the estimate at positive `depth` breaks a relation every warm
    /// round cost keeps, by `coldOutlierFactor`:
    /// - a round costs less than its depth + 1 plain steps (otherwise it
    ///   cannot pay at any acceptance);
    /// - a deeper round costs less per verified position than a shallower
    ///   one (the plain step's cost is shared by more positions);
    /// - a shallower round costs less than a deeper one.
    /// Measured warm rounds keep these with a wide margin (Qwen 3.6 35B on an
    /// M5 Ultra: depth 1 at 0.64 of two plain steps, depth 4 at 0.6 of depth
    /// 1's per-position cost); a window width's first kernel compiles (four
    /// to six times a warm round) break them.
    func isColdOutlier(depth: Int) -> Bool {
        guard depth > 0, depth <= Self.maximumDepth, let cost = costs[depth],
            cost.ewmaNanos.isFinite, cost.ewmaNanos > 0
        else { return false }
        let nanos = cost.ewmaNanos
        let factor = Self.coldOutlierFactor
        if let baseline, baseline.ewmaNanos.isFinite, baseline.ewmaNanos > 0,
            nanos >= factor * Double(depth + 1) * baseline.ewmaNanos
        {
            return true
        }
        for other in 1 ... Self.maximumDepth where other != depth {
            guard let peer = costs[other], peer.ewmaNanos.isFinite, peer.ewmaNanos > 0 else {
                continue
            }
            if other < depth,
                nanos * Double(other + 1) >= factor * Double(depth + 1) * peer.ewmaNanos
            {
                return true
            }
            if other > depth, nanos >= factor * peer.ewmaNanos { return true }
        }
        return false
    }

    /// For a cold-refreshing estimator: the outlier depth in 1...cap
    /// (`isColdOutlier`) that has gone longest without a sample, once that is
    /// at least its interval in plans; nil otherwise. A policy parked below
    /// that depth runs it once, so a cold estimate cannot hold the depth
    /// choice for the rest of the engine's life.
    func coldProbeDepth(upTo cap: Int) -> Int? {
        guard refreshesColdOutliers, cap > 0 else { return nil }
        var stalest: (depth: Int, age: Int)?
        for depth in 1 ... min(cap, Self.maximumDepth) where isColdOutlier(depth: depth) {
            let age = plans &- (lastSampledPlan[depth] ?? 0)
            let interval = coldProbeIntervals[depth] ?? Self.coldProbeBaseInterval
            if age >= interval, age > (stalest?.age ?? -1) {
                stalest = (depth, age)
            }
        }
        return stalest?.depth
    }

    /// The steady estimate at `depth` (diagnostics and tests).
    func estimateNanos(depth: Int) -> Double? {
        costs[depth]?.ewmaNanos
    }

    /// Commit-to-commit interval of chained target-only decode for this
    /// bucket's cohort (`observeChainedBaseline`), the plain step a round
    /// actually displaces when depth-zero plans chain.
    private var chainedBaseline = Cost()
    static let chainedBaselineMinimumSamples = 3

    /// Record one steady chained depth-zero commit interval. Once it has
    /// `chainedBaselineMinimumSamples` samples it replaces the isolated
    /// depth-zero probe as the plain-step cost of `headStepCostRatio` and
    /// `costRatios` (round costs stay isolated round intervals).
    mutating func observeChainedBaseline(nanos: Double) {
        guard nanos.isFinite, nanos > 0 else { return }
        chainedBaseline.observe(nanos)
    }

    var chainedBaselineSamples: Int { chainedBaseline.samples }

    /// The plain step's cost: the chained interval once it is established,
    /// else the isolated depth-zero probe.
    private var baseline: Cost? {
        chainedBaseline.samples >= Self.chainedBaselineMinimumSamples
            ? chainedBaseline : costs[0]
    }

    /// Returns whether the raw sample entered the steady-state estimate.
    /// The first isolated sample at each positive depth is a compile/JIT
    /// warm-up: remember that it occurred, but never anchor the clamped EWMA
    /// to it. Depth zero uses its first sample because the target is already
    /// compiled before the nonchained baseline probe — unless
    /// `refreshesColdEstimates`: then the first depth-zero sample is a warm-up
    /// as well. On a fresh engine the first isolated plain step is the
    /// engine's first decode (first kernel use); clamped innovations then keep
    /// that cold plain-step cost for the engine's life and every round looks
    /// cheap. A later cold sample at a positive depth (a window width's first
    /// kernel compiles) is likewise only corrected by re-measuring it.
    @discardableResult
    mutating func observe(
        depth: Int,
        rawWallTimeNanos: Double,
        chained: Bool = false
    ) -> Bool {
        guard depth >= 0, depth <= Self.maximumDepth,
            !chained, rawWallTimeNanos.isFinite, rawWallTimeNanos > 0
        else { return false }

        if refreshesColdEstimates {
            for key in ages.keys { ages[key, default: 0] += 1 }
            ages[depth] = 0
        }
        if refreshesColdOutliers { lastSampledPlan[depth] = plans }
        if depth > 0 || refreshesColdEstimates, warmedDepths.insert(depth).inserted {
            return false
        }
        let outlier = refreshesColdOutliers && isColdOutlier(depth: depth)
        var cost = costs[depth] ?? Cost()
        cost.observe(
            rawWallTimeNanos, snapsDown: refreshesColdEstimates || refreshesColdOutliers,
            replacesIfLower: outlier)
        costs[depth] = cost
        if outlier {
            coldProbeIntervals[depth] =
                isColdOutlier(depth: depth)
                ? min(
                    2 * (coldProbeIntervals[depth] ?? Self.coldProbeBaseInterval),
                    Self.coldProbeMaximumInterval)
                : nil
        }
        return true
    }

    /// For a refreshing estimator: the measured depth in 1...cap that has gone
    /// longest without a sample, once that is at least `interval` isolated
    /// samples; nil otherwise. A policy parked below that depth probes it once,
    /// so a cold or outdated estimate cannot hold the depth choice forever.
    func staleProbeDepth(upTo cap: Int, interval: Int = staleProbeInterval) -> Int? {
        guard refreshesColdEstimates, cap > 0 else { return nil }
        var stalest: (depth: Int, age: Int)?
        for depth in 1 ... min(cap, Self.maximumDepth) where costs[depth] != nil {
            let age = ages[depth] ?? 0
            if age >= interval, age > (stalest?.age ?? -1) {
                stalest = (depth, age)
            }
        }
        return stalest?.depth
    }

    /// Sample-count-weighted h_k = max(0, (Ck/C0 - 1)/k). Until both C0 and
    /// at least one positive-depth Ck exist, use the measured bootstrap.
    var headStepCostRatio: Double {
        guard let baseline, baseline.ewmaNanos.isFinite,
            baseline.ewmaNanos > 0
        else { return Self.bootstrapHeadStepCostRatio }

        var weightedSlope = 0.0
        var weight = 0
        for depth in 1 ... Self.maximumDepth {
            guard let cost = costs[depth],
                cost.samples > 0, cost.ewmaNanos.isFinite, cost.ewmaNanos > 0
            else {
                continue
            }
            let normalizedIncrement =
                cost.ewmaNanos <= baseline.ewmaNanos
                ? 0
                : (cost.ewmaNanos - baseline.ewmaNanos) / baseline.ewmaNanos
            let rawSlope = normalizedIncrement / Double(depth)
            let slope = rawSlope.isFinite ? rawSlope : Double.greatestFiniteMagnitude
            let newWeight = weight + cost.samples
            let fraction = Double(cost.samples) / Double(newWeight)
            // Incremental weighting cannot overflow for nonnegative finite
            // slopes, unlike accumulating `slope * samples`.
            weightedSlope += (slope - weightedSlope) * fraction
            weight = newWeight
        }
        guard weight > 0 else { return Self.bootstrapHeadStepCostRatio }
        return weightedSlope.isFinite ? weightedSlope : Double.greatestFiniteMagnitude
    }

    /// True until a post-warm-up isolated sample exists at `depth`. The engine
    /// may satisfy this with a bounded one-token probe even when confidence
    /// or the provisional cost estimate would otherwise select zero.
    func needsSteadyStateProbe(depth: Int) -> Bool {
        guard depth > 0, depth <= Self.maximumDepth, costs[0] != nil else {
            return false
        }
        return costs[depth] == nil
    }
    func sampleCount(depth: Int) -> Int {
        costs[depth]?.samples ?? 0
    }

    /// Cost of a depth-d round relative to a plain step, for d in 0 ... cap
    /// (index 0 is 1). Measured depths use their estimates; a depth between
    /// two measured ones is interpolated, one past the deepest measured depth
    /// follows the last measured slope, and with no measured depth the linear
    /// `headStepCostRatio` model stands. Round costs flatten with depth (the
    /// first draft costs the most), which a single linear ratio misjudges. The
    /// plain step is capped at the cheapest round measured at least twice: a
    /// plain step cannot cost more than a round, and the depth-zero estimate
    /// rests on one isolated sample.
    func costRatios(upTo cap: Int) -> [Double] {
        let cap = max(0, min(cap, Self.maximumDepth))
        let linear = { (h: Double) in (0 ... cap).map { 1.0 + Double($0) * h } }
        guard let baseline, baseline.ewmaNanos.isFinite, baseline.ewmaNanos > 0
        else { return linear(Self.bootstrapHeadStepCostRatio) }
        var measured: [(depth: Int, nanos: Double)] = []
        var plain = baseline.ewmaNanos
        for depth in 1 ... Self.maximumDepth {
            guard let cost = costs[depth], cost.samples > 0, cost.ewmaNanos.isFinite,
                cost.ewmaNanos > 0
            else { continue }
            measured.append((depth, cost.ewmaNanos))
            if cost.samples >= 2 { plain = min(plain, cost.ewmaNanos) }
        }
        guard !measured.isEmpty else { return linear(headStepCostRatio) }
        let points = [(depth: 0, nanos: plain)] + measured
        return (0 ... cap).map { depth in
            if depth == 0 { return 1.0 }
            let nanos: Double
            if let exact = points.first(where: { $0.depth == depth }) {
                nanos = exact.nanos
            } else if let upper = points.firstIndex(where: { $0.depth > depth }) {
                let (a, b) = (points[upper - 1], points[upper])
                nanos =
                    a.nanos + (b.nanos - a.nanos) * Double(depth - a.depth)
                    / Double(b.depth - a.depth)
            } else {
                let last = points[points.count - 1]
                let previous = points[points.count - 2]
                let slope = max(
                    0, (last.nanos - previous.nanos) / Double(last.depth - previous.depth))
                nanos = last.nanos + slope * Double(depth - last.depth)
            }
            let ratio = nanos / plain
            return ratio.isFinite ? max(1.0, ratio) : Double.greatestFiniteMagnitude
        }
    }
}

/// Pure marginal-cost selector. One request supplies its own acceptance
/// probabilities; a caller may share only `headStepCostRatio` across requests.
enum CBv2MTPMarginalDepthPolicy {
    static let maximumDepth = CBv2MTPRequestAcceptanceState.maximumDepth

    static func selectDepth(
        offeredDepth: Int,
        remainingTokens: Int,
        verificationLimit: Int,
        acceptanceProbabilities: [Double],
        previousTargetTopTwoMargin: Double?,
        headStepCostRatio: Double
    ) -> Int {
        guard offeredDepth > 0, remainingTokens > 1, verificationLimit > 0 else {
            return 0
        }
        let cap = min(
            maximumDepth,
            min(offeredDepth, min(remainingTokens - 1, verificationLimit)))
        guard cap > 0 else { return 0 }

        let h =
            headStepCostRatio.isFinite && headStepCostRatio >= 0
            ? headStepCostRatio
            : CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio
        var reach = 1.0
        var expected = 0.0
        var depth = 0
        while depth < cap {
            let rawProbability =
                depth < acceptanceProbabilities.count
                ? acceptanceProbabilities[depth]
                : 0
            let probability = cappedAcceptanceProbability(
                position: depth,
                acceptanceProbability: rawProbability,
                previousMargin: previousTargetTopTwoMargin)
            reach *= probability
            let threshold = h * (1.0 + expected) / (1.0 + Double(depth) * h)
            guard reach > threshold else { break }
            expected += reach
            depth += 1
        }
        return depth
    }

    /// The depth with the most expected committed tokens per unit of round
    /// cost: argmax over d of (1 + E(d)) / costRatios[d], where E(d) sums the
    /// capped acceptance reach of the first d drafts and costRatios comes from
    /// `CBv2MTPRawCostEstimator.costRatios(upTo:)` (index 0 is a plain step).
    static func selectDepthByCost(
        offeredDepth: Int,
        remainingTokens: Int,
        verificationLimit: Int,
        acceptanceProbabilities: [Double],
        previousTargetTopTwoMargin: Double?,
        costRatios: [Double]
    ) -> Int {
        guard offeredDepth > 0, remainingTokens > 1, verificationLimit > 0 else {
            return 0
        }
        let cap = min(
            maximumDepth,
            min(
                offeredDepth, min(remainingTokens - 1, min(verificationLimit, costRatios.count - 1))
            ))
        guard cap > 0 else { return 0 }
        var reach = 1.0
        var expected = 0.0
        var best = 0
        var bestValue = 1.0 / max(costRatios[0], 1.0)
        for depth in 0 ..< cap {
            let rawProbability =
                depth < acceptanceProbabilities.count
                ? acceptanceProbabilities[depth]
                : 0
            reach *= cappedAcceptanceProbability(
                position: depth,
                acceptanceProbability: rawProbability,
                previousMargin: previousTargetTopTwoMargin)
            expected += reach
            let ratio = costRatios[depth + 1]
            guard ratio.isFinite, ratio > 0 else { break }
            let value = (1.0 + expected) / ratio
            if value > bestValue {
                best = depth + 1
                bestValue = value
            }
        }
        return best
    }

    /// One drafting row of a rectangular plan (`selectBatchDepthByCost`).
    struct BatchRow: Equatable {
        let remainingTokens: Int
        let acceptanceProbabilities: [Double]
        let previousTargetTopTwoMargin: Double?
    }

    /// The common depth of a rectangular round whose rows each commit their
    /// own accepted prefix: argmax over d of
    /// (fixedTokenRows + sum over rows of (1 + E_r(d))) / costRatios[d].
    /// `fixedTokenRows` are the plan's other decode rows, one token each at
    /// any depth. With one row and none fixed this is `selectDepthByCost`.
    /// The minimum of the rows' own choices instead lets one weak row stop
    /// every row from drafting, although a weak row still commits its target
    /// token. Every ordinary limit bounds d for the whole rectangle.
    static func selectBatchDepthByCost(
        offeredDepth: Int,
        verificationLimit: Int,
        rows: [BatchRow],
        fixedTokenRows: Int,
        costRatios: [Double]
    ) -> Int {
        guard offeredDepth > 0, verificationLimit > 0,
            let shortest = rows.map(\.remainingTokens).min(), shortest > 1
        else { return 0 }
        let cap = min(
            maximumDepth,
            min(offeredDepth, min(shortest - 1, min(verificationLimit, costRatios.count - 1))))
        guard cap > 0 else { return 0 }
        let base = Double(rows.count + max(0, fixedTokenRows))
        var reach = [Double](repeating: 1, count: rows.count)
        var expected = 0.0
        var best = 0
        var bestValue = base / max(costRatios[0], 1.0)
        for depth in 0 ..< cap {
            for (index, row) in rows.enumerated() {
                let rawProbability =
                    depth < row.acceptanceProbabilities.count
                    ? row.acceptanceProbabilities[depth]
                    : 0
                reach[index] *= cappedAcceptanceProbability(
                    position: depth,
                    acceptanceProbability: rawProbability,
                    previousMargin: row.previousTargetTopTwoMargin)
                expected += reach[index]
            }
            let ratio = costRatios[depth + 1]
            guard ratio.isFinite, ratio > 0 else { break }
            let value = (base + expected) / ratio
            if value > bestValue {
                best = depth + 1
                bestValue = value
            }
        }
        return best
    }

    /// A cost-confirmation probe is always at most one draft and obeys every
    /// ordinary capacity limit. Whether a probe is due remains engine cadence
    /// state; this helper keeps its depth choice pure and deterministic.
    static func boundedProbeDepth(
        offeredDepth: Int,
        remainingTokens: Int,
        verificationLimit: Int
    ) -> Int {
        guard offeredDepth > 0, remainingTokens > 1, verificationLimit > 0 else {
            return 0
        }
        return min(1, min(offeredDepth, min(remainingTokens - 1, verificationLimit)))
    }

    private static func cappedAcceptanceProbability(
        position: Int,
        acceptanceProbability: Double,
        previousMargin: Double?
    ) -> Double {
        guard acceptanceProbability.isFinite else { return 0 }
        var probability = min(max(acceptanceProbability, 0), 1)
        guard position == 0 || position == 1,
            let margin = previousMargin, margin.isFinite
        else { return probability }

        let divisor = position == 0 ? 2.0 : 3.0
        probability = min(probability, sigmoid(margin / divisor))
        return probability
    }

    private static func sigmoid(_ value: Double) -> Double {
        if value >= 0 {
            return 1.0 / (1.0 + exp(-value))
        }
        let exponential = exp(value)
        return exponential / (1.0 + exponential)
    }
}

/// Acceptance gate of a fixed draft depth: picks 1...cap by expected committed tokens per unit round cost.
/// Drafts are only proposals; the target verifies each one, so committed tokens do not depend on the depth.
struct CBv2MTPFixedDepthGate {
    /// Opt-in only: `DARKBLOOM_CBV2_MTP_FIXED_DEPTH_GATE=1`; unset keeps the
    /// requested fixed depth unchanged.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_FIXED_DEPTH_GATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()
    /// Conditional acceptance each position starts from and drifts back to.
    static let prior = 0.9
    static let alpha = 0.25
    /// Share of the gap to the prior an unobserved position closes per round.
    static let relaxation = 1.0 / 16
    /// Cost of one more draft step and verify row, relative to a depth-1 round.
    static let stepCost = 0.19
    static let maximumDepth = 7

    private(set) var probabilities = [Double](repeating: prior, count: maximumDepth)

    /// `drafted` positions have a known outcome; the first `accepted` matched.
    mutating func observe(drafted: Int, accepted: Int) {
        let observed = min(max(drafted, 0), Self.maximumDepth)
        for position in 0 ..< Self.maximumDepth {
            if position < observed, accepted >= position {
                let outcome = accepted > position ? 1.0 : 0.0
                probabilities[position] += Self.alpha * (outcome - probabilities[position])
            } else {
                probabilities[position] += Self.relaxation * (Self.prior - probabilities[position])
            }
        }
    }

    func depth(cap: Int) -> Int {
        let limit = min(cap, Self.maximumDepth)
        guard limit > 1 else { return max(limit, 0) }
        var reach = 1.0
        var expected = 1.0
        var best = 1
        var bestValue = 0.0
        for depth in 1 ... limit {
            reach *= probabilities[depth - 1]
            expected += reach
            let value = expected / (1.0 + Self.stepCost * Double(depth - 1))
            if value >= bestValue {
                best = depth
                bestValue = value
            }
        }
        return best
    }
}

/// Configuration for the zero-sync fast-adapting cost-curve depth selector.
///
/// Unlike `CBv2MTPMarginalDepthPolicy`, this policy requires ZERO extra host
/// syncs (no `cbv2TopTwoRows` top-two margin extraction), so it preserves the
/// certified greedy verification head (`CBv2CertifiedTokenRequest`) and works
/// cleanly even when a runner supplies `fixedDraftTokens != nil` as its
/// declared maximum depth.
enum CBv2MTPFastAdaptiveConfig {
    static let maximumDepth = CBv2MTPRequestAcceptanceState.maximumDepth

    /// Compile-time default switch. Kept `false` so fixed-depth A/B sweeps
    /// (`k = 2...7`) remain bit-identical unless `DARKBLOOM_INKLING2_ADAPTIVE_DEPTH=1`
    /// is set or this constant is flipped to `true`.
    static let defaultAdaptiveDepth = false

    /// `DARKBLOOM_INKLING2_ADAPTIVE_DEPTH` environment override (`1/true/yes/on` enables,
    /// `0/false/no/off` disables, unset uses `defaultAdaptiveDepth`). Read once.
    static let envAdaptiveDepth: Bool? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ADAPTIVE_DEPTH"]
        else { return nil }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["1", "true", "yes", "on"].contains(normalized) { return true }
        if ["0", "false", "no", "off"].contains(normalized) { return false }
        return nil
    }()

    static func effectiveEnabled(
        maxDraftTokens: Int, drafter: any CBv2MTPDrafter,
        enabled: Bool = envAdaptiveDepth ?? defaultAdaptiveDepth
    ) -> Bool {
        enabled && maxDraftTokens >= 2 && drafter.followsInklingAdaptiveDepth
    }

    /// Lower bound on selected draft depth when output budget allows
    /// (`DARKBLOOM_INKLING2_ADAPTIVE_MIN_DEPTH`, default `2`, clamped to `1...maximumDepth`).
    static let minDepth: Int = {
        guard let value = CBv2MTPEnv.int("DARKBLOOM_INKLING2_ADAPTIVE_MIN_DEPTH") else { return 2 }
        return min(max(value, 1), maximumDepth)
    }()

    /// Prior pseudocount strength for the per-position Beta-EWMA estimator
    /// (`DARKBLOOM_INKLING2_ADAPTIVE_PRIOR_STRENGTH`, default `2.0`).
    static let priorStrength: Double = {
        guard let value = CBv2MTPEnv.double("DARKBLOOM_INKLING2_ADAPTIVE_PRIOR_STRENGTH"),
            value > 0
        else { return 2.0 }
        return value
    }()

    /// Calibrated relative per-round wall cost `cost(k)` for `k = 1...7`
    /// (index `k - 1`), overridable via `DARKBLOOM_INKLING2_ADAPTIVE_COST_CURVE`.
    static let defaultCostCurve: [Double] = {
        let curve = [1.00, 1.10, 1.21, 1.33, 1.46, 1.60, 1.75]
        precondition(
            curve.count == maximumDepth,
            "CBv2MTPFastAdaptiveConfig.defaultCostCurve must have maximumDepth (\(maximumDepth)) entries"
        )
        return curve
    }()

    static let costCurve: [Double] = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ADAPTIVE_COST_CURVE"]
        else {
            return defaultCostCurve
        }
        let parsed = raw.split(separator: ",").compactMap {
            Double($0.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        guard parsed.count == maximumDepth, parsed.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            return defaultCostCurve
        }
        return parsed
    }()
}

/// Request-owned zero-sync fast-adapting Beta-EWMA estimator for conditional
/// draft acceptance probabilities `p_j = P(accept pos j | accepted 1..<j)`.
struct CBv2MTPFastAdaptiveRequestState: Equatable {
    var burstRun = 0
    var burstPlan = 2

    static let maximumDepth = CBv2MTPFastAdaptiveConfig.maximumDepth
    static let decay = 0.80
    static let priorMeans: [Double] = [0.80, 0.72, 0.64, 0.56, 0.50, 0.45, 0.40]

    private var alpha: [Double] = [Double](repeating: 0, count: maximumDepth)
    private var beta: [Double] = [Double](repeating: 0, count: maximumDepth)

    mutating func observe(drafted: Int, accepted: Int, endedByTruncation: Bool) {
        let k = min(max(drafted, 0), Self.maximumDepth)
        let a = min(max(accepted, 0), k)
        guard k > 0 else { return }

        for position in 0 ..< a {
            alpha[position] = Self.decay * alpha[position] + 1.0
            beta[position] = Self.decay * beta[position]
        }

        if !endedByTruncation, a < k {
            alpha[a] = Self.decay * alpha[a]
            beta[a] = Self.decay * beta[a] + 1.0
            if a + 1 < Self.maximumDepth {
                for tail in (a + 1) ..< Self.maximumDepth {
                    alpha[tail] *= Self.decay
                    beta[tail] *= Self.decay
                }
            }
        }
    }

    @inline(__always)
    func probability(at position: Int, priorStrength: Double) -> Double {
        guard position >= 0 && position < Self.maximumDepth else { return 0 }
        let priorA = Self.priorMeans[position] * priorStrength
        let total = priorStrength + alpha[position] + beta[position]
        guard total > 0 else { return Self.priorMeans[position] }
        return (priorA + alpha[position]) / total
    }

    static func selectDepth(
        states: [CBv2MTPFastAdaptiveRequestState],
        offeredDepth: Int,
        minDepth: Int = CBv2MTPFastAdaptiveConfig.minDepth,
        remainingTokens: [Int],
        verificationLimit: Int,
        costCurve: [Double] = CBv2MTPFastAdaptiveConfig.costCurve,
        priorStrength: Double = CBv2MTPFastAdaptiveConfig.priorStrength
    ) -> Int {
        guard offeredDepth > 0, verificationLimit > 0, !states.isEmpty,
            states.count == remainingTokens.count,
            let shortestRemaining = remainingTokens.min(), shortestRemaining > 1
        else { return 0 }

        let upper = min(
            maximumDepth,
            min(offeredDepth, min(verificationLimit, min(shortestRemaining - 1, costCurve.count))))
        guard upper >= 1 else { return 0 }
        let lower = min(max(1, minDepth), upper)
        if lower == upper { return lower }

        let rowCount = states.count
        var reach = [Double](repeating: 1.0, count: rowCount)
        var expected = Double(rowCount)
        var bestDepth = lower
        var bestScore = -1.0

        for k in 1 ... upper {
            let pos = k - 1
            for row in 0 ..< rowCount {
                reach[row] *= states[row].probability(at: pos, priorStrength: priorStrength)
                expected += reach[row]
            }
            if k >= lower {
                let cost = costCurve[pos]
                guard cost.isFinite, cost > 0 else { break }
                let score = expected / cost
                if score > bestScore {
                    bestScore = score
                    bestDepth = k
                }
            }
        }
        return bestDepth
    }

    func selectDepthSingleRow(
        offeredDepth: Int,
        minDepth: Int = CBv2MTPFastAdaptiveConfig.minDepth,
        remainingTokens: Int,
        verificationLimit: Int,
        costCurve: [Double] = CBv2MTPFastAdaptiveConfig.costCurve,
        priorStrength: Double = CBv2MTPFastAdaptiveConfig.priorStrength
    ) -> Int {
        guard offeredDepth > 0, verificationLimit > 0, remainingTokens > 1 else { return 0 }
        let upper = min(
            Self.maximumDepth,
            min(offeredDepth, min(verificationLimit, min(remainingTokens - 1, costCurve.count))))
        guard upper >= 1 else { return 0 }
        let lower = min(max(1, minDepth), upper)
        if lower == upper { return lower }

        var reach = 1.0
        var expected = 1.0
        var bestDepth = lower
        var bestScore = -1.0

        for k in 1 ... upper {
            let pos = k - 1
            reach *= probability(at: pos, priorStrength: priorStrength)
            expected += reach
            if k >= lower {
                let cost = costCurve[pos]
                guard cost.isFinite, cost > 0 else { break }
                let score = expected / cost
                if score > bestScore {
                    bestScore = score
                    bestDepth = k
                }
            }
        }
        return bestDepth
    }
}
