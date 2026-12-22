// EngineLoopV2+MTPOrdinaryHistory.swift
//
// Ordinary, chainable decode for persistent-history MTP rows that cannot
// speculate this step (decode rows above the drafter's speculative batch).
// The target forward also returns its trusted hidden rows
// (`decodeLogits(returnsHidden:)`); finalize feeds them to assistant history
// and refreshes the carry, so a later round still needs no seed step. No
// policy top-two and no extra readback.

import Foundation
import MLX

/// Trusted target rows of one ordinary decode step, observed at finalize.
struct CBv2MTPOrdinaryDecodeHistory {
    /// [B, 1] int32 decode inputs, in decode-batch order.
    let tokens: MLXArray
    /// [B, 1, H] pre-norm target hidden, in decode-batch order.
    let hidden: MLXArray
    /// History-owning rows, their decode-batch index, and their preemption
    /// count at launch (a later preemption already released their history).
    let rows: [(id: CBv2RequestID, index: Int, preemptions: Int)]
}

extension EngineLoopV2 {

    /// Native completion tracking keeps its established MTP-step schedule.
    var mtpFeedsHistoryFromOrdinaryDecode: Bool {
        nativeShutdownState == nil && mtp?.feedsHistoryFromOrdinaryDecode == true
    }

    var mtpSeedsCarryFromPrefill: Bool {
        nativeShutdownState == nil && mtp?.seedsCarryFromPrefill == true
    }

    /// Ordinary-decode history reads only each step's hidden rows, never its
    /// logits, so such a step takes the model's certified tokens like the
    /// drafter-off step does. `DARKBLOOM_CBV2_MTP_HISTORY_CERTIFIED=0/false/no/off`
    /// (read once) keeps history rows on the full product.
    static let historyAllowsCertifiedTokens: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_HISTORY_CERTIFIED"]
        else { return true }
        return !["0", "false", "no", "off"].contains(raw.lowercased())
    }()

    /// Whether this decode step's history rows keep it off certified tokens.
    func mtpHistoryNeedsFullLogits(_ rows: [(id: CBv2RequestID, index: Int, preemptions: Int)])
        -> Bool
    {
        !rows.isEmpty && !Self.historyAllowsCertifiedTokens
    }

    /// Decode rows whose trusted hidden must reach persistent history when
    /// they run as ordinary decode. Same gates as MTP-step observation.
    func mtpOrdinaryHistoryRows(
        _ ids: [CBv2RequestID]
    ) -> [(id: CBv2RequestID, index: Int, preemptions: Int)] {
        guard mtpFeedsHistoryFromOrdinaryDecode else { return [] }
        return ids.enumerated().compactMap { index, id in
            guard let rec = scheduler.record(for: id), mtpPlanHistoryEligible(rec),
                let state = kvStates[id], Self.mtpStorageEligible(state)
            else { return nil }
            return (id, index, rec.preemptionCount)
        }
    }

    /// Runs after the ordinary finalize loop confirmed this step's tokens and
    /// finished stopped rows. Observations land in step order because steps
    /// finalize in launch order. A row with no successor in flight receives
    /// the carry a seed step would have stored (without a policy margin);
    /// otherwise any older carry is stale and dropped, so a consumed history
    /// transition is never observed twice.
    func finalizeMTPOrdinaryHistory(_ step: CBv2InFlightStep) {
        guard let mtp, let history = step.mtpOrdinaryHistory else { return }
        // History keeps views of these two arrays for many steps; the step
        // has finished, so they need not keep its Metal event.
        releaseMTPHistoryEvents([history.tokens, history.hidden])
        let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
        var maintenance: [MLXArray] = []
        for (id, index, preemptions) in history.rows {
            // A chained plan may preempt a row of this in-flight step; its
            // history was released and restarts with the recompute. So was the
            // history of an image row a later plan holds (`mtpHoldsMediaRow`).
            guard !step.discard.contains(id), let rec = scheduler.record(for: id),
                rec.preemptionCount == preemptions, !mtpHoldsMediaRow(rec)
            else { continue }
            let hidden = history.hidden[index ..< index + 1, 0..., 0...]
            do {
                guard let state = try mtpTakeHistoryState(for: rec) else { continue }
                if let carry = mtp.pendingHistoryCarry(for: id) {
                    mtp.observeCommittedTarget(
                        id: id,
                        observation: CBv2MTPCommittedTargetObservation(
                            tokens: MLXArray([Int32(carry.token)]).reshaped([1, 1]),
                            hidden: carry.hidden),
                        detachedState: state)
                }
                mtp.observeCommittedTarget(
                    id: id,
                    observation: CBv2MTPCommittedTargetObservation(
                        tokens: history.tokens[index ..< index + 1, 0...], hidden: hidden),
                    detachedState: state)
                if let stateful {
                    maintenance.append(
                        contentsOf: stateful.historyMaintenanceTargets(requestState: state))
                }
                mtp.restoreAssistantState(state, for: id)
            } catch {
                finishRequest(id, reason: .error("assistant history: \(error)"))
                continue
            }
            mtp.noteTargetOnlyDecodeStep(id: id)
            if rec.pendingSamples == 0 {
                mtp.storeCarry(
                    id: id, token: rec.tokens.last!, hidden: hidden,
                    tokensCount: rec.tokens.count, kvOffset: rec.numComputedTokens)
            } else {
                mtp.dropCarry(id)
            }
        }
        // Rewritten history (`historyMaintenanceTargets`): its inputs are this
        // and earlier finished steps' arrays, so this submits a copy without
        // waiting and without splitting any step's graph.
        if !maintenance.isEmpty {
            let start = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
            asyncEval(maintenance)
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.history.maintenance", seconds: lmWallTimeNow() - start)
            }
        }
    }
}
