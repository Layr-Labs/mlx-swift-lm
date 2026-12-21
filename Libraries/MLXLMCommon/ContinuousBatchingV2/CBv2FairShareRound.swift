// Service accounting is scheduler-local. Arrival numbers distinguish recycled request IDs.
// A plan keeps a value snapshot with no retained request, cache, tensor or slice.
struct CBv2FairShareState: Sendable, Equatable {
    var service: [UInt64] = []
    var balance: [UInt64: Int] = [:]
    var behind: Set<UInt64> = []
    var credit = 0
    var stalls = 0
    var preferRunning = false
}

extension SchedulerV2 {
    // EngineV2 installs mixedPrefillLayers only for persistent MTP on an invariant grid.
    var fairShareConfigured: Bool {
        guard !config.alignThreePromptFinishes, !config.decodePriorityEnabled,
            config.prefillDecodeBudget == nil, config.prefillDecodeMaxRows == nil,
            config.multiDecodeHoldCap == nil, config.prefillHoldWaitersCap == nil,
            !layerSlicedPrefillEnabled, layerSlicedPrefillPending.isEmpty,
            let policy = config.fairShareDecodePolicy, policy.targetRoundUs != nil,
            policy.minDecodeTokens == 1, policy.assumedDraftDepth == 1,
            mixedPrefillLayers == 1, disarmsSoloStripe, prefillChunkAlignment == nil,
            let grid = fixedPrefillChunkGrid, grid == 2048 || grid == 4096,
            config.maxBatchedTokensPerStep >= grid, config.prefillChunkSize <= grid
        else { return false }
        return true
    }

    func fairShareRound(allowWaiter: Bool) -> CBv2FairShareRound? {
        guard fairShareConfigured, let policy = config.fairShareDecodePolicy,
            let target = policy.targetRoundUs, !admissionHoldActive,
            deferredBlockRequestID == nil, fixedGridFinishingClaimID == nil,
            warmShortSuffixClaimID == nil, !config.finishingPromptsClaimUnderFixedGrid,
            (mixedStepPrefillTokenCap ?? 1) > 0,
            running.count + waiting.count <= min(3, config.maxConcurrentRequests),
            !running.isEmpty || !waiting.isEmpty
        else { return nil }

        // Leave replay, checkpoint geometry, partial tails classified as decode,
        // cancellation and backpressure entirely with the original planner.
        for row in running + waiting {
            guard row.request.priority == 0, !row.isPaused, !row.cancelRequested,
                row.remainingTokens > 0,
                row.request.multimodal == nil, row.multimodalBlocks.isEmpty,
                row.request.positionState == nil, row.request.tokenConstraint == nil,
                !row.requiresWholePrefill,
                row.prefixReusePlan == nil, (row.request.prefixCheckpointTargetTokens ?? 0) == 0,
                row.demandedCheckpointContinuation == nil, row.recurrentChunkWaits == 0
            else { return nil }
        }
        guard waiting.allSatisfy({ $0.pendingSamples == 0 && $0.numComputedTokens == 0 }),
            running.allSatisfy({ row in
                row.isDecodeReady
                    ? row.numComputedTokens >= row.request.promptTokens.count
                    : row.pendingSamples == 0
                        && row.numComputedTokens < row.request.promptTokens.count
            })
        else { return nil }

        return CBv2FairShareRound(
            policy: policy, target: target, prior: fairShareState, running: running,
            waiter: allowWaiter ? waiting.first : nil)
    }
}

/// W37's one-cell rotor and decode credit, adapted to scheduler-owned reservations.
/// Decisions precede capacity mutation. Only final assignments spend credit.
struct CBv2FairShareRound {
    let policy: CBv2FairShareDecodePolicy
    let decoders: [CBv2RequestID: UInt64]
    let candidate: CBv2RequestID?
    let arrival: UInt64?
    let displacedRunning: Bool
    let catchUp: Bool
    let state: CBv2FairShareState

    init(
        policy: CBv2FairShareDecodePolicy, target: Int, prior: CBv2FairShareState,
        running: [CBv2ScheduledRequest], waiter: CBv2ScheduledRequest?
    ) {
        self.policy = policy
        let rows = running.filter(\.isDecodeReady)
        decoders = Dictionary(uniqueKeysWithValues: rows.map { ($0.id, $0.arrivalSeq) })
        let live = Set(rows.map(\.arrivalSeq))
        var next = prior
        next.behind.formIntersection(live)
        next.balance = next.balance.filter { live.contains($0.key) }
        catchUp = !next.behind.isEmpty
        if live.isEmpty || next.balance.isEmpty {
            next.credit = 0
            next.stalls = 0
        }
        if !live.isEmpty {
            let cost = policy.decodeCostUs(
                decodeRowCount: live.count,
                maxContextTokens: rows.map(\.numComputedTokens).max() ?? 0)
            next.credit = min(
                policy.creditCapUs(targetRoundUs: target), next.credit + max(0, target - cost))
        }

        let prompts = running.filter { !$0.isDecodeReady }
        let active = Set(prompts.map(\.arrivalSeq))
        next.service.removeAll { !active.contains($0) }
        let order = next.service
        let oldest = prompts.min { lhs, rhs in
            let a = order.firstIndex(of: lhs.arrivalSeq) ?? -1
            let b = order.firstIndex(of: rhs.arrivalSeq) ?? -1
            return (a, lhs.arrivalSeq) < (b, rhs.arrivalSeq)
        }
        // Avoid admitting a new cell in front of a suspended reservation.
        let takeWaiter =
            waiter != nil
            && (oldest == nil
                || (!prior.preferRunning && !prompts.contains { $0.prefillSlice != nil }
                    && prompts.allSatisfy { order.contains($0.arrivalSeq) }))
        let chosen = takeWaiter ? waiter : oldest
        candidate = chosen?.id
        arrival = chosen?.arrivalSeq
        displacedRunning = takeWaiter && oldest != nil
        state = next
    }

    func decodeFirst(_ a: CBv2ScheduledRequest, _ b: CBv2ScheduledRequest) -> Bool {
        if a.isDecodeReady != b.isDecodeReady { return a.isDecodeReady }
        let lhs = state.balance[a.arrivalSeq] ?? 0
        let rhs = state.balance[b.arrivalSeq] ?? 0
        return lhs == rhs ? a.arrivalSeq < b.arrivalSeq : lhs > rhs
    }

    func allows(cost: Int) -> Bool {
        !catchUp
            && (decoders.isEmpty || cost <= policy.shortWorkGraceUs
                || cost <= state.credit || state.stalls >= policy.maxStallRounds)
    }

    func accounted(_ plan: CBv2StepPlan, price: Int?) -> CBv2FairShareState {
        var next = state
        var total = 0
        var given: [UInt64: Int] = [:]
        for item in plan.assignments {
            if let seq = decoders[item.id] {
                total += item.numTokens
                given[seq] = item.numTokens
            }
        }
        next.behind = []
        for seq in decoders.values {
            let assigned = given[seq] ?? 0
            let delta = total - decoders.count * assigned
            next.balance[seq] = max(-1_000_000, min(1_000_000, (state.balance[seq] ?? 0) + delta))
            if assigned == 0 { next.behind.insert(seq) }
        }

        let served = plan.assignments.contains { $0.id == candidate }
        next.preferRunning = displacedRunning && !served && price != nil
        if served, let arrival, let price {
            next.service.removeAll { $0 == arrival }
            next.service.append(arrival)
            next.credit = max(0, state.credit - price)
            next.stalls = 0
        } else if candidate != nil && !decoders.isEmpty && !catchUp {
            next.stalls = min(policy.maxStallRounds, state.stalls + 1)
        } else if candidate == nil {
            next.stalls = 0
        }
        return next
    }
}

/// Choose a whole cell from one lagging prompt, or all three final cells.
/// Empty, malformed or out-of-policy inputs leave the ordinary planner in control.
enum CBv2FinalPromptCells {
    static func select(starts: [Int], ends: [Int], adjacent: Bool) -> [Int]? {
        guard starts.count == 3, ends.count == 3 else { return nil }
        let grid = 2048
        var earliest = Int.max
        var latest = 0
        var missing = 0
        var ready = false
        var lagging: Int?
        for i in starts.indices {
            let start = starts[i]
            let end = ends[i]
            guard start >= grid, start.isMultiple(of: grid), end > start else { return nil }
            let cut = ((end - 1) / grid) * grid
            guard cut >= 2 * grid, start <= cut, end - cut >= 2 else { return nil }
            earliest = min(earliest, cut)
            latest = max(latest, cut)
            missing += (cut - start) / grid
            guard latest - earliest <= (adjacent ? grid : 0), missing <= 4 else { return nil }
            if start == cut {
                ready = true
            } else if lagging == nil {
                lagging = i
            }
        }
        guard ready else { return nil }
        if let lagging { return [lagging] }
        return [0, 1, 2]
    }
}
