// CBv2MTPVerifyWidthPlanner.swift
//
// Default-off verify-width rearchitecture for the marginal MTP depth policy.
// A rectangular round's target work is its physical verify width:
// `draftRows * (depth + 1) + fixedRows` decode columns. Costs are keyed by
// that exact width instead of a power-of-two decode-row bucket, so a plan's
// expected committed tokens are scored against its measured round cost and
// plans of different batch shapes share width measurements. Policy only:
// every depth verifies target-authoritatively, so emitted tokens never change.

import Foundation

struct CBv2MTPVerifyWidthDecision: Equatable {
    let depth: Int
    let verifyWidth: Int
    let expectedTokens: Double
    let estimatedCostNanos: Double?
    let reason: String
}

/// Measured round costs keyed by exact physical verify width.
struct CBv2MTPVerifyWidthCostLedger {
    private struct WidthState {
        var samples = 0
        var ewmaNanos = 0.0
        var warmupObserved = false
    }

    private static let alpha = 0.3
    private static let clampFraction = 0.25
    private static let snapDownFraction = 0.5

    private var widths: [Int: WidthState] = [:]

    /// Records one isolated, cost-eligible step at its physical verify width.
    /// The first positive-depth sample at a width is kernel warm-up and is
    /// not anchored; depth zero uses its first sample because the target is
    /// already compiled before an isolated plain probe.
    @discardableResult
    mutating func observe(verifyWidth: Int, depth: Int, wallTimeNanos: UInt64) -> Bool {
        guard verifyWidth > 0, depth >= 0, wallTimeNanos > 0 else { return false }
        let sample = Double(wallTimeNanos)
        guard sample.isFinite else { return false }
        var state = widths[verifyWidth] ?? WidthState()
        if depth > 0, !state.warmupObserved {
            state.warmupObserved = true
            widths[verifyWidth] = state
            return false
        }
        if state.samples == 0 {
            state.ewmaNanos = sample
        } else if sample < Self.snapDownFraction * state.ewmaNanos {
            state.ewmaNanos = sample
        } else {
            let limit = Self.clampFraction * state.ewmaNanos
            let innovation = min(max(sample - state.ewmaNanos, -limit), limit)
            state.ewmaNanos += Self.alpha * innovation
        }
        state.samples += 1
        widths[verifyWidth] = state
        return true
    }

    func sampleCount(verifyWidth: Int) -> Int {
        widths[verifyWidth]?.samples ?? 0
    }

    func exactEstimateNanos(verifyWidth: Int) -> Double? {
        guard let state = widths[verifyWidth], state.samples > 0,
            state.ewmaNanos.isFinite, state.ewmaNanos > 0
        else { return nil }
        return state.ewmaNanos
    }

    var measuredWidths: [Int] {
        widths.keys.filter { widths[$0]?.samples ?? 0 > 0 }.sorted()
    }

    /// Exact measured width uses its EWMA; a width between measured widths is
    /// linearly interpolated; outside the measured range an affine fit through
    /// the two closest measured widths extrapolates (slope and intercept both
    /// non-negative), or one measured width scales proportionally.
    func estimateNanos(verifyWidth: Int) -> Double? {
        guard verifyWidth > 0 else { return nil }
        if let exact = exactEstimateNanos(verifyWidth: verifyWidth) { return exact }
        let keys = measuredWidths
        guard !keys.isEmpty else { return nil }
        func cost(_ key: Int) -> Double { widths[key]?.ewmaNanos ?? 0 }
        if keys.count == 1 {
            let only = keys[0]
            return Self.positive(cost(only) * Double(verifyWidth) / Double(only))
        }
        if verifyWidth < keys[0] {
            let low = keys[0]
            let high = keys[1]
            return Self.affineCost(
                width: verifyWidth, width0: low, cost0: cost(low),
                width1: high, cost1: cost(high))
        }
        if let upperIndex = keys.firstIndex(where: { $0 > verifyWidth }) {
            let low = keys[upperIndex - 1]
            let high = keys[upperIndex]
            let fraction = Double(verifyWidth - low) / Double(high - low)
            return Self.positive(cost(low) + (cost(high) - cost(low)) * fraction)
        }
        let low = keys[keys.count - 2]
        let high = keys[keys.count - 1]
        return Self.affineCost(
            width: verifyWidth, width0: low, cost0: cost(low),
            width1: high, cost1: cost(high))
    }

    private static func affineCost(
        width: Int, width0: Int, cost0: Double, width1: Int, cost1: Double
    ) -> Double? {
        guard width0 > 0, width1 > width0, cost0.isFinite, cost1.isFinite,
            cost0 > 0, cost1 > 0
        else { return nil }
        let slope = max(0, (cost1 - cost0) / Double(width1 - width0))
        let intercept = max(0, cost0 - slope * Double(width0))
        return positive(intercept + slope * Double(width))
    }

    private static func positive(_ value: Double) -> Double? {
        value.isFinite && value > 0 ? value : nil
    }

    mutating func reset() {
        widths.removeAll(keepingCapacity: false)
    }
}

enum CBv2MTPVerifyWidthPlanner {
    static let maximumDepth = CBv2MTPMarginalDepthPolicy.maximumDepth
    /// An unmeasured frontier width is probed when its modelled goodput is
    /// within this share of the best measured choice, so cold widths learn
    /// without probing when the model says drafting is clearly unprofitable.
    static let frontierProbeThreshold = 0.9

    static func verifyWidth(draftRows: Int, fixedRows: Int, depth: Int) -> Int {
        max(0, draftRows) * (max(0, depth) + 1) + max(0, fixedRows)
    }

    /// Expected committed tokens of a depth-`depth` rectangular round.
    /// Per-row commits sum each row's own accepted prefix; a common committed
    /// width advances only when every row accepts the same draft position.
    static func expectedCommittedTokens(
        depth: Int,
        rows: [CBv2MTPMarginalDepthPolicy.BatchRow],
        fixedTokenRows: Int,
        commitsPerRow: Bool
    ) -> Double {
        let fixed = Double(max(0, fixedTokenRows))
        let base = fixed + Double(rows.count)
        guard depth > 0 else { return base }
        if commitsPerRow {
            var expected = base
            for row in rows {
                var reach = 1.0
                for position in 0 ..< depth {
                    reach *= cappedProbability(for: row, position: position)
                    expected += reach
                }
            }
            return expected
        }
        var reaches = [Double](repeating: 1.0, count: rows.count)
        var extra = 0.0
        for position in 0 ..< depth {
            var all = 1.0
            for index in rows.indices {
                reaches[index] *= cappedProbability(for: rows[index], position: position)
                all *= reaches[index]
            }
            extra += all
        }
        return base + Double(rows.count) * extra
    }

    private static func cappedProbability(
        for row: CBv2MTPMarginalDepthPolicy.BatchRow, position: Int
    ) -> Double {
        let raw =
            position < row.acceptanceProbabilities.count
            ? row.acceptanceProbabilities[position] : 0
        guard raw.isFinite else { return 0 }
        var probability = min(max(raw, 0), 1)
        guard position == 0 || position == 1,
            let margin = row.previousTargetTopTwoMargin, margin.isFinite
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

    /// Selects a plan's common depth from the exact verify-width cost ledger.
    /// Only measured or interpolated widths inside the measured range compete
    /// normally; the closest unmeasured width below and above that range is a
    /// bounded probe candidate.
    static func decide(
        offeredDepth: Int,
        verificationLimit: Int,
        rows: [CBv2MTPMarginalDepthPolicy.BatchRow],
        fixedTokenRows: Int,
        commitsPerRow: Bool,
        ledger: CBv2MTPVerifyWidthCostLedger
    ) -> CBv2MTPVerifyWidthDecision {
        let plainWidth = verifyWidth(draftRows: rows.count, fixedRows: fixedTokenRows, depth: 0)
        guard !rows.isEmpty else {
            return CBv2MTPVerifyWidthDecision(
                depth: 0, verifyWidth: plainWidth,
                expectedTokens: Double(max(0, fixedTokenRows)),
                estimatedCostNanos: nil, reason: "no_draft_rows")
        }
        let shortest = rows.map(\.remainingTokens).min() ?? 0
        let cap = min(maximumDepth, min(offeredDepth, min(verificationLimit, shortest - 1)))
        let plainTokens = expectedCommittedTokens(
            depth: 0, rows: rows, fixedTokenRows: fixedTokenRows, commitsPerRow: commitsPerRow)
        let plain = CBv2MTPVerifyWidthDecision(
            depth: 0, verifyWidth: plainWidth, expectedTokens: plainTokens,
            estimatedCostNanos: ledger.estimateNanos(verifyWidth: plainWidth), reason: "plain")
        let keys = ledger.measuredWidths
        guard cap > 0, !keys.isEmpty else { return plain }
        let minimumMeasured = keys[0]
        let maximumMeasured = keys[keys.count - 1]

        func width(_ depth: Int) -> Int {
            verifyWidth(draftRows: rows.count, fixedRows: fixedTokenRows, depth: depth)
        }
        func isUnmeasured(_ depth: Int) -> Bool {
            ledger.exactEstimateNanos(verifyWidth: width(depth)) == nil
        }

        var coveredDepths: [Int] = []
        var frontierDepths: [Int] = []
        for depth in 1 ... cap {
            let candidateWidth = width(depth)
            let exact = ledger.exactEstimateNanos(verifyWidth: candidateWidth) != nil
            if exact || (candidateWidth > minimumMeasured && candidateWidth < maximumMeasured) {
                coveredDepths.append(depth)
            }
        }
        if let closestBelow = (1 ... cap).last(where: { width($0) < minimumMeasured }),
            isUnmeasured(closestBelow)
        {
            frontierDepths.append(closestBelow)
        }
        if let closestAbove = (1 ... cap).first(where: { width($0) > maximumMeasured }),
            isUnmeasured(closestAbove), !frontierDepths.contains(closestAbove)
        {
            frontierDepths.append(closestAbove)
        }

        var best = plain
        var bestScore =
            plain.estimatedCostNanos.map {
                plain.expectedTokens / max($0, Double.leastNonzeroMagnitude)
            }
            ?? 0
        for depth in coveredDepths {
            let candidateWidth = width(depth)
            guard let cost = ledger.estimateNanos(verifyWidth: candidateWidth), cost > 0 else {
                continue
            }
            let tokens = expectedCommittedTokens(
                depth: depth, rows: rows, fixedTokenRows: fixedTokenRows,
                commitsPerRow: commitsPerRow)
            let score = tokens / cost
            guard score > bestScore else { continue }
            let exact = ledger.exactEstimateNanos(verifyWidth: candidateWidth) != nil
            best = CBv2MTPVerifyWidthDecision(
                depth: depth, verifyWidth: candidateWidth, expectedTokens: tokens,
                estimatedCostNanos: cost, reason: exact ? "measured" : "interpolated")
            bestScore = score
        }

        var frontierBest: (decision: CBv2MTPVerifyWidthDecision, score: Double)?
        for depth in frontierDepths {
            let candidateWidth = width(depth)
            guard let cost = ledger.estimateNanos(verifyWidth: candidateWidth), cost > 0 else {
                continue
            }
            let tokens = expectedCommittedTokens(
                depth: depth, rows: rows, fixedTokenRows: fixedTokenRows,
                commitsPerRow: commitsPerRow)
            let score = tokens / cost
            guard score >= bestScore * frontierProbeThreshold else { continue }
            if frontierBest == nil || score > frontierBest!.score {
                frontierBest = (
                    CBv2MTPVerifyWidthDecision(
                        depth: depth, verifyWidth: candidateWidth, expectedTokens: tokens,
                        estimatedCostNanos: cost, reason: "frontier_probe"),
                    score
                )
            }
        }
        if let frontierBest { return frontierBest.decision }
        return best
    }
}

final class CBv2MTPVerifyWidthController {
    private var ledger = CBv2MTPVerifyWidthCostLedger()

    func decide(
        offeredDepth: Int,
        verificationLimit: Int,
        rows: [CBv2MTPMarginalDepthPolicy.BatchRow],
        fixedTokenRows: Int,
        commitsPerRow: Bool
    ) -> CBv2MTPVerifyWidthDecision {
        CBv2MTPVerifyWidthPlanner.decide(
            offeredDepth: offeredDepth, verificationLimit: verificationLimit, rows: rows,
            fixedTokenRows: fixedTokenRows, commitsPerRow: commitsPerRow, ledger: ledger)
    }

    func selectDepth(
        offeredDepth: Int,
        verificationLimit: Int,
        rows: [CBv2MTPMarginalDepthPolicy.BatchRow],
        fixedTokenRows: Int,
        commitsPerRow: Bool
    ) -> Int {
        decide(
            offeredDepth: offeredDepth, verificationLimit: verificationLimit, rows: rows,
            fixedTokenRows: fixedTokenRows, commitsPerRow: commitsPerRow
        ).depth
    }

    @discardableResult
    func observeStepCost(verifyWidth: Int, depth: Int, wallTimeNanos: UInt64) -> Bool {
        ledger.observe(verifyWidth: verifyWidth, depth: depth, wallTimeNanos: wallTimeNanos)
    }

    @discardableResult
    func observeChainedPlain(verifyWidth: Int, wallTimeNanos: UInt64) -> Bool {
        ledger.observe(verifyWidth: verifyWidth, depth: 0, wallTimeNanos: wallTimeNanos)
    }

    func sampleCount(verifyWidth: Int) -> Int {
        ledger.sampleCount(verifyWidth: verifyWidth)
    }

    func estimateNanos(verifyWidth: Int) -> Double? {
        ledger.estimateNanos(verifyWidth: verifyWidth)
    }

    var measuredWidths: [Int] { ledger.measuredWidths }

    func reset() {
        ledger.reset()
    }
}
