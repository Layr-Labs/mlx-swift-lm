// Copyright © 2026 Eigen Labs.
//
// Opt-in fair batch formation for `SchedulerV2` (`DARKBLOOM_CBV2_FAIR_BATCH`).
//
// DEFAULT OFF. When `CBv2SchedulerConfig.fairBatchPolicy` is nil (the default
// with the environment switch unset) `SchedulerV2.plan()` runs the parent
// planning path and never enters this file.
//
// When enabled, the policy changes only the order in which admissible rows are
// visited by the existing single-budget planner. Chunk limits, capacity
// reservation, preemption, optimistic advance and rollback remain the parent
// implementation's:
//
//   1. A running decode row is planned before any prefill chunk, so a resumed
//      prefill or a fresh prompt cannot take a decoding row's step. A deferred
//      block/grid claim keeps its existing first-claim slot ahead of both.
//   2. Mid-prefill running rows are visited by the prompt tokens this policy
//      has already served them (least first, arrival order breaks ties), so a
//      remainder left by decode rows is shared between partial prefills
//      instead of always shortening the same younger prompt.
//   3. Within one priority class, waiting rows may admit the shortest
//      remaining prompt first, bounded: a waiter is passed over at most
//      `maxWaitingBypasses` times, then it is forced to the front and blocks
//      any candidate behind it from passing it again. Preempted rows, paused
//      rows and rows with unconfirmed samples are barriers too and are never
//      bypassed. Priority order between classes is unchanged. Passing is
//      charged when the waiting order moves a shorter row ahead of a waiter,
//      even if the step admits nothing, so persisted reordering cannot carry a
//      waiter past the bound without consuming its budget.
//   4. A single-chunk finishing text prompt may pass a full
//      `maxConcurrentPartialPrefills` complement (the existing finishing-lane
//      eligibility), so short prompts do not wait behind a long prefill's
//      whole remainder.
//
// Scheduling order never changes a request's token values, sampling state,
// position, KV layout or checkpoint identity. Batch composition does change,
// and co-batched rows can move near-ties, so real-model parity remains a
// qualification gate: keep the switch off until an assigned GPU lane proves
// exact tokens for the target model/chip.

import Foundation

/// Policy for the opt-in fair batch formation. Defaults are selected only by
/// an explicit `CBv2SchedulerConfig.fairBatchPolicy` or the on-word of
/// `DARKBLOOM_CBV2_FAIR_BATCH`; no model or chip enables it implicitly.
public struct CBv2FairBatchPolicy: Sendable, Equatable {
    public static let environmentKey = "DARKBLOOM_CBV2_FAIR_BATCH"

    /// Maximum times a waiting row in one priority class may be passed over by
    /// a shorter waiter before it is forced to the front. Zero disables the
    /// waiting-queue bypass and keeps the parent FIFO order within a class.
    /// Negative values are clamped to zero.
    public var maxWaitingBypasses: Int
    /// A text prompt whose whole remaining prompt fits this step's chunk passes
    /// a full partial-prefill cap (same eligibility as
    /// `finishingPromptsPassPartialCap`).
    public var letsFinishingPromptsPassPartialCap: Bool

    public init(
        maxWaitingBypasses: Int = 2,
        letsFinishingPromptsPassPartialCap: Bool = true
    ) {
        self.maxWaitingBypasses = max(0, maxWaitingBypasses)
        self.letsFinishingPromptsPassPartialCap = letsFinishingPromptsPassPartialCap
    }

    /// `DARKBLOOM_CBV2_FAIR_BATCH`: `1`, `true`, `yes` or `on` (trimmed, any
    /// case) selects the default policy; unset or any other value leaves the
    /// parent scheduler unchanged. Read once per process by
    /// `environmentDefault`.
    public static func resolved(environment: [String: String]) -> CBv2FairBatchPolicy? {
        guard let raw = environment[environmentKey] else { return nil }
        let word = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard ["1", "true", "yes", "on"].contains(word) else { return nil }
        return CBv2FairBatchPolicy()
    }

    public static let environmentDefault = resolved(
        environment: ProcessInfo.processInfo.environment)
}

/// Snapshot of the fair policy's mutable state before one `plan()`.
/// Rollback of an unexecuted plan restores the policy state together with the
/// parent optimistic-advance undo. Preemptions are not undone by either.
struct CBv2FairBatchUndo: Sendable {
    let arrivals: [CBv2RequestID: UInt64]
    let prefillServedTokens: [CBv2RequestID: Int]
    let waitingBypasses: [CBv2RequestID: Int]
    let prefillBefore: Set<CBv2RequestID>
    let waitingBefore: [CBv2RequestID]
    let runningBefore: [CBv2RequestID]
}

extension SchedulerV2 {
    /// Reorder running/waiting and charge bounded-pass counters for waiting
    /// rows moved behind a shorter candidate; no assignment, reservation or
    /// optimistic advance.
    func prepareFairBatchPlan(policy: CBv2FairBatchPolicy) -> CBv2FairBatchUndo {
        let servedBefore = fairPrefillServedTokens
        let bypassesBefore = fairWaitingBypasses
        let waitingOrderBefore = waiting.map(\.id)
        let runningBefore = running.map(\.id)
        let prefillBefore = Set(
            (running + waiting).filter { rec in
                rec.remainingTokens > 1 && !rec.isDecodeReady
            }.map(\.id))

        let deferred = deferredBlockRequestID.flatMap { id in
            running.first { $0.id == id }
        }
        let rest = running.filter { rec in deferred.map { rec !== $0 } ?? true }
        let active = rest.filter {
            !$0.isPaused && !$0.cancelRequested && $0.remainingTokens > 0
        }
        let inactive = rest.filter {
            $0.isPaused || $0.cancelRequested || $0.remainingTokens <= 0
        }
        let decodes = active.filter(\.isDecodeReady)
        let prefills = active.filter { !$0.isDecodeReady }.sorted { a, b in
            let servedA = fairPrefillServedTokens[a.id] ?? 0
            let servedB = fairPrefillServedTokens[b.id] ?? 0
            if servedA != servedB { return servedA < servedB }
            return a.arrivalSeq < b.arrivalSeq
        }
        let deferredHead = deferred.map { [$0] } ?? []
        running = deferredHead + decodes + prefills + inactive

        if policy.maxWaitingBypasses > 0, waiting.count > 1 {
            let ordered = Self.fairOrderedWaiting(
                waiting, bypasses: fairWaitingBypasses,
                maxBypasses: policy.maxWaitingBypasses)
            waiting = ordered.rows
            for (id, passed) in ordered.passed {
                let total = (fairWaitingBypasses[id] ?? 0) + passed
                fairWaitingBypasses[id] = min(policy.maxWaitingBypasses, total)
            }
        }
        return CBv2FairBatchUndo(
            arrivals: Dictionary(uniqueKeysWithValues: (running + waiting).map { ($0.id, $0.arrivalSeq) }),
            prefillServedTokens: servedBefore,
            waitingBypasses: bypassesBefore,
            prefillBefore: prefillBefore,
            waitingBefore: waitingOrderBefore,
            runningBefore: runningBefore)
    }

    /// Waiting order within each priority class: shortest remaining prompt
    /// first, but a row is never passed over more than `maxBypasses` times.
    static func fairOrderedWaiting(
        _ rows: [CBv2ScheduledRequest],
        bypasses: [CBv2RequestID: Int],
        maxBypasses: Int
    ) -> (rows: [CBv2ScheduledRequest], passed: [CBv2RequestID: Int]) {
        guard rows.count > 1, maxBypasses > 0 else { return (rows, [:]) }
        var ordered: [CBv2ScheduledRequest] = []
        ordered.reserveCapacity(rows.count)
        var passed: [CBv2RequestID: Int] = [:]
        var start = 0
        while start < rows.count {
            let priority = rows[start].request.priority
            var end = start + 1
            while end < rows.count, rows[end].request.priority == priority { end += 1 }
            let classOrder = fairOrderedWaitingClass(
                Array(rows[start ..< end]), bypasses: bypasses,
                maxBypasses: maxBypasses)
            ordered.append(contentsOf: classOrder.rows)
            for (id, count) in classOrder.passed {
                passed[id, default: 0] += count
            }
            start = end
        }
        return (ordered, passed)
    }

    private static func fairOrderedWaitingClass(
        _ rows: [CBv2ScheduledRequest],
        bypasses: [CBv2RequestID: Int],
        maxBypasses: Int
    ) -> (rows: [CBv2ScheduledRequest], passed: [CBv2RequestID: Int]) {
        guard rows.count > 1, maxBypasses > 0 else { return (rows, [:]) }
        var remaining = rows
        var ordered: [CBv2ScheduledRequest] = []
        ordered.reserveCapacity(rows.count)
        var projected: [CBv2RequestID: Int] = [:]
        while !remaining.isEmpty {
            let head = remaining[0]
            let headBypasses =
                bypasses[head.id, default: 0] + projected[head.id, default: 0]
            if remaining.count == 1 || !fairBypassCandidate(head)
                || headBypasses >= maxBypasses
            {
                ordered.append(head)
                remaining.removeFirst()
                continue
            }
            // A non-bypassable row or a waiter already at its bound is a
            // barrier: no candidate behind it may pass it in this ordering.
            var limit = remaining.count
            if remaining.count > 1 {
                for index in 1 ..< remaining.count {
                    let row = remaining[index]
                    guard fairBypassCandidate(row) else {
                        limit = index
                        break
                    }
                    let count =
                        bypasses[row.id, default: 0] + projected[row.id, default: 0]
                    if count >= maxBypasses {
                        limit = index
                        break
                    }
                }
            }
            var bestIndex = 0
            var bestRemaining = head.remainingTokens
            if limit > 1 {
                for index in 1 ..< limit {
                    let candidate = remaining[index]
                    let tokens = candidate.remainingTokens
                    if tokens < bestRemaining {
                        bestRemaining = tokens
                        bestIndex = index
                    }
                }
            }
            if bestIndex == 0 {
                ordered.append(head)
                remaining.removeFirst()
                continue
            }
            let chosen = remaining.remove(at: bestIndex)
            for index in 0 ..< bestIndex {
                projected[remaining[index].id, default: 0] += 1
            }
            ordered.append(chosen)
        }
        return (ordered, projected)
    }

    private static func fairBypassCandidate(_ rec: CBv2ScheduledRequest) -> Bool {
        guard !rec.isPaused, !rec.cancelRequested, rec.pendingSamples == 0 else {
            return false
        }
        if case .preempted = rec.status { return false }
        return true
    }

    /// Update the policy's accounting after a plan was built. Reorder charges
    /// were already applied by prepareFairBatchPlan; finalize records served
    /// prompt tokens and prunes bypass counters for rows that left waiting.
    func finalizeFairBatchPlan(
        policy: CBv2FairBatchPolicy,
        undo: CBv2FairBatchUndo,
        assignments: [(id: CBv2RequestID, numTokens: Int)]
    ) {
        var served = undo.prefillServedTokens
        for (id, tokens) in assignments where undo.prefillBefore.contains(id) {
            served[id, default: 0] += tokens
        }
        var livePrefill: Set<CBv2RequestID> = []
        for rec in running + waiting {
            guard rec.remainingTokens > 1, !rec.isDecodeReady, !rec.cancelRequested
            else { continue }
            if case .preempted = rec.status { continue }
            livePrefill.insert(rec.id)
        }
        fairPrefillServedTokens = served.filter { livePrefill.contains($0.key) }

        guard policy.maxWaitingBypasses > 0 else {
            fairWaitingBypasses = [:]
            return
        }
        let waitingNow = Set(waiting.map(\.id))
        fairWaitingBypasses = fairWaitingBypasses.filter {
            waitingNow.contains($0.key) && $0.value > 0
        }
    }

    /// Restore the fair policy state captured before a plan that never ran.
    /// Admitted rows stay in `running` (parent rollback invariant); a row
    /// preempted during the plan keeps its front-of-class waiting position.
    func restoreFairBatchUndo(_ undo: CBv2FairBatchUndo) {
        let runningByID = Dictionary(
            uniqueKeysWithValues: running.map { ($0.id, $0) })
        var restoredRunning: [CBv2ScheduledRequest] = []
        restoredRunning.reserveCapacity(running.count)
        var placedRunning: Set<CBv2RequestID> = []
        for id in undo.runningBefore {
            if let rec = runningByID[id], rec.arrivalSeq == undo.arrivals[id] {
                restoredRunning.append(rec)
                placedRunning.insert(id)
            }
        }
        for rec in running where !placedRunning.contains(rec.id) {
            restoredRunning.append(rec)
        }
        running = restoredRunning

        let current = Dictionary(
            uniqueKeysWithValues: waiting.map { ($0.id, $0) })
        var restored: [CBv2ScheduledRequest] = []
        restored.reserveCapacity(waiting.count)
        var placed: Set<CBv2RequestID> = []
        for id in undo.waitingBefore {
            if let rec = current[id], rec.arrivalSeq == undo.arrivals[id] {
                restored.append(rec)
                placed.insert(id)
            }
        }
        for rec in waiting where !placed.contains(rec.id) {
            let priority = rec.request.priority
            let index =
                restored.firstIndex { $0.request.priority <= priority } ?? restored.endIndex
            restored.insert(rec, at: index)
        }
        waiting = restored

        var livePrefill: Set<CBv2RequestID> = []
        for rec in running + waiting {
            guard rec.remainingTokens > 1, !rec.isDecodeReady, !rec.cancelRequested
            else { continue }
            if case .preempted = rec.status { continue }
            livePrefill.insert(rec.id)
        }
        fairPrefillServedTokens = undo.prefillServedTokens.filter {
            livePrefill.contains($0.key) && record(for: $0.key)?.arrivalSeq == undo.arrivals[$0.key]
        }
        let waitingIDs = Set(waiting.map(\.id))
        fairWaitingBypasses = undo.waitingBypasses.filter {
            waitingIDs.contains($0.key) && record(for: $0.key)?.arrivalSeq == undo.arrivals[$0.key]
        }
    }
}
