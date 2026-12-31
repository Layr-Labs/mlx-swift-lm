// Copyright © 2026 Eigen Labs.
//
// Arrival-order prefill for a company-invariant fixed prompt grid
// (`CBv2SchedulerConfig.arrivalOrderShortPromptTokens`, Qwen4-35B-A3B). Which
// prompt a step reads changes; where a prompt is cut does not.

import Foundation

extension CBv2SchedulerConfig {
    /// The short-prompt limit `DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL=1` selects.
    public static let defaultArrivalOrderShortPromptTokens = 16_384

    /// `DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL`: `1`, `true`, `yes` or `on`
    /// (trimmed, any case) turns arrival order on at the default limit; an
    /// integer 1,024...131,072 turns it on at that limit; unset or any other
    /// value leaves it off. Read once per process.
    public static let envArrivalOrderShortPromptTokens = arrivalOrderShortPromptTokens(
        environment: ProcessInfo.processInfo.environment)

    public static func arrivalOrderShortPromptTokens(environment: [String: String]) -> Int? {
        guard
            let raw = environment["DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return nil }
        if ["1", "true", "yes", "on"].contains(raw) { return defaultArrivalOrderShortPromptTokens }
        guard let value = Int(raw), (1_024 ... 131_072).contains(value) else { return nil }
        return value
    }

    /// `DARKBLOOM_CBV2_ARRIVAL_ORDER_LEDGER_ROOM`: on by default; `0`, `false`,
    /// `no` or `off` (trimmed, any case) turns `arrivalOrderAsksLedger` off.
    /// Read once per process.
    public static let envArrivalOrderAsksLedger = arrivalOrderAsksLedger(
        environment: ProcessInfo.processInfo.environment)

    static func arrivalOrderAsksLedger(environment: [String: String]) -> Bool {
        guard let raw = environment["DARKBLOOM_CBV2_ARRIVAL_ORDER_LEDGER_ROOM"] else { return true }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(normalized)
    }
}

/// What one plan reads while a long prompt shares the queue with others.
struct CBv2ArrivalOrderTurn {
    /// The oldest long prompt. No other long prompt is read in this plan.
    let long: CBv2ScheduledRequest
    /// The long prompt goes first and short ones take what is left. Otherwise
    /// the plan reads short prompts only.
    let longFirst: Bool
    let shortLimit: Int

    func reads(_ row: CBv2ScheduledRequest) -> Bool {
        row === long ? longFirst : row.remainingTokens <= shortLimit
    }
}

extension SchedulerV2 {
    /// Tokens left to read up to which a prompt counts as short, or nil when
    /// arrival order does not apply. It needs the company-invariant grid, where
    /// a cell's arithmetic depends on its own cuts alone, and stays off beside
    /// the opt-in policies that choose prompt rows themselves.
    var arrivalOrderShortLimit: Int? {
        guard let limit = config.arrivalOrderShortPromptTokens, limit > 0,
            disarmsSoloStripe, prefillChunkAlignment == nil,
            let grid = fixedPrefillChunkGrid, grid > 0,
            config.schedulerPolicy == .current, config.fairShareDecodePolicy == nil,
            config.prefillDecodeBudget == nil, !config.decodePriorityEnabled,
            !config.alignThreePromptFinishes, config.canonicalPrefillGridTokens == nil,
            !layerSlicedPrefillEnabled, mixedPrefillLayers == 0
        else { return nil }
        return max(limit, grid)
    }

    /// Nil when no long prompt competes with another prompt: the plan is then
    /// the one made with arrival order off.
    func arrivalOrderTurn() -> CBv2ArrivalOrderTurn? {
        guard let limit = arrivalOrderShortLimit else { return nil }
        let reading = running.filter {
            !$0.isPaused && !$0.cancelRequested && $0.remainingTokens > 1
        }
        let queued = waiting.filter {
            !$0.isPaused && !$0.cancelRequested && $0.pendingSamples == 0 && $0.remainingTokens > 0
        }
        // A long prompt already being read finishes before another one starts.
        guard reading.count + queued.count > 1,
            let long = (reading + queued).first(where: { $0.remainingTokens > limit })
        else { return nil }
        let shortReadable =
            reading.contains { $0.remainingTokens <= limit }
            || arrivalOrderAdmitsShort(limit: limit)
        return CBv2ArrivalOrderTurn(
            long: long, longFirst: !shortReadable || arrivalOrderPassedTokens >= limit,
            shortLimit: limit)
    }

    /// Whether the admission pass would reach a short prompt and could take it.
    private func arrivalOrderAdmitsShort(limit: Int) -> Bool {
        guard !admissionHoldActive else { return false }
        var passing = false
        for row in waiting where !row.isPaused {
            guard !row.cancelRequested, row.pendingSamples == 0 else { return false }
            if row.remainingTokens > limit {
                passing = true
                continue
            }
            return arrivalOrderHasSlot(passing: passing) && arrivalOrderHasRoom(row)
        }
        return false
    }

    /// The last request slot goes in arrival order, so a stream of short
    /// prompts cannot keep a waiting long one out of the running set.
    func arrivalOrderHasSlot(passing: Bool) -> Bool {
        running.count + (passing ? 1 : 0) < config.maxConcurrentRequests
    }

    private func arrivalOrderHasRoom(_ row: CBv2ScheduledRequest) -> Bool {
        guard let capacity, let grid = fixedPrefillChunkGrid else { return true }
        let start = row.numComputedTokens
        let cell = min(row.remainingTokens, grid - start % grid)
        let tokens = row.capacityTokensForChunk(start: start, count: cell)
        return config.arrivalOrderAsksLedger
            ? capacity.canReserve(id: row.id, additionalTokens: tokens)
            : capacity.hasHeadroom(additionalTokens: tokens)
    }

    /// Puts a waiting long prompt at the head for one admission pass. Returns
    /// the order `restoreWaitingOrder` brings back.
    func bringArrivalOrderLongForward(_ turn: CBv2ArrivalOrderTurn) -> [ObjectIdentifier: Int]? {
        guard turn.longFirst, let index = waiting.firstIndex(where: { $0 === turn.long }), index > 0
        else { return nil }
        let order = Dictionary(
            uniqueKeysWithValues: waiting.enumerated().map { (ObjectIdentifier($1), $0) })
        waiting.insert(waiting.remove(at: index), at: 0)
        return order
    }

    /// Puts the rows still waiting back in `order`; none may have joined since.
    func restoreWaitingOrder(_ order: [ObjectIdentifier: Int]) {
        waiting.sort {
            (order[ObjectIdentifier($0)] ?? .max) < (order[ObjectIdentifier($1)] ?? .max)
        }
    }

    /// `arrivalOrderPassedTokens` after a plan that read `long` tokens of the
    /// long prompt and `short` of the others. A plan that read nothing, because
    /// the backend refused a short prompt the ledger had room for, leaves the
    /// long prompt first (`.max`) until a short one is read again.
    static func arrivalOrderPassed(_ passed: Int, long: Int, short: Int, limit: Int) -> Int {
        guard short > 0 else { return long == 0 || passed == .max ? .max : 0 }
        return long > 0 ? short : min(passed, limit) + short
    }

    /// Whether `row` would be read by itself however many prompts are about to
    /// be queued, so waiting for them only delays it.
    func arrivalOrderReadsAlone(_ row: CBv2ScheduledRequest) -> Bool {
        arrivalOrderShortLimit.map { row.remainingTokens > $0 } ?? false
    }
}
