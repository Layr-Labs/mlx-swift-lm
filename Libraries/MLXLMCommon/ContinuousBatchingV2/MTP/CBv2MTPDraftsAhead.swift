// Copyright © 2026 Eigen Labs.
//
// The next round's drafts behind the running one, for drafters without a state
// per request. Such a drafter starts from the round's outcome: how many drafts
// held, the last token, its hidden row and the target's stored K/V. All of that
// is on the GPU as soon as the verify step is, so the drafts can be sent off
// right behind it, and the GPU drafts while the host counts, finalizes and
// builds the next verify step. Without it the GPU waits for the host once a
// round.
//
// Drafts are proposals: the target's tokens are committed whatever they are. A
// round whose requests did not all go on as the GPU assumed drops them and
// drafts as ever.

import MLX

/// A stateless drafter that can prepare a round whose anchors are device arrays.
public protocol CBv2MTPAheadDrafter: CBv2MTPDrafter {
    /// Whether the engine may draft ahead with it.
    var draftsAhead: Bool { get }
    /// `prepare(rows:)` for captures that reach past the anchor by the positions
    /// the running round may still give back. `anchors` is `[rows]` int32, the
    /// first position each row may not read.
    func prepareAhead(rows: [CBv2MTPRowCapture], anchors: MLXArray) -> CBv2MTPPreparedCapture
}

/// Drafts sent off behind a round, and what must hold for the next to take them.
struct CBv2MTPDraftsAhead {
    /// Each row and its anchor in the round they were sent off behind.
    let rows: [(id: CBv2RequestID, anchor: Int)]
    let k: Int
    /// `k` arrays `[rows]` int32, as `draftStep` returns them.
    let drafts: [MLXArray]
    /// The drafts of that round that held, once finalize has counted them.
    var accepted: [CBv2RequestID: Int] = [:]

    /// Whether every row committed its accepted drafts and one more token, no
    /// row joined, left or changed places, and the round has the same depth.
    func fits(_ next: [(id: CBv2RequestID, anchor: Int)], k: Int) -> Bool {
        k == self.k && next.count == rows.count
            && zip(rows, next).allSatisfy { row, next in
                row.id == next.id
                    && accepted[row.id].map { row.anchor + $0 + 1 == next.anchor } == true
            }
    }
}

extension CBv2MTPRoundDriver {
    /// The drafts sent off behind the last round, if they fit this one.
    func takeDraftsAhead(for rows: [CBv2MTPRowWork], k: Int) -> [MLXArray]? {
        guard let ahead = draftsAhead else { return nil }
        draftsAhead = nil
        let fits = ahead.fits(rows.map { ($0.rec.id, $0.carry?.kvOffset ?? -1) }, k: k)
        CBv2WayCounts.took(fits ? .draftsAhead : .draftsAheadDropped, rows.count)
        return fits ? ahead.drafts : nil
    }
}

extension EngineLoopV2 {
    /// Builds and submits the next round's drafts behind `verify`, which has been
    /// submitted. Only where every request here takes part and none can end.
    func mtpDraftAhead(_ verify: CBv2MTPRoundInFlight.Verify, driver mtp: CBv2MTPRoundDriver) {
        mtp.draftsAhead = nil
        let (k, b) = (verify.k, verify.rows.count)
        defer { mtp.lastVerifyDepth = k }
        // Behind a plain-step round always: no draft can change its words.
        let lone = b == 1 ? scheduler.record(for: verify.rows[0].id) : nil
        let asPlainSteps = lone.map { mtpVerifiesAsPlainSteps([$0]) } ?? false
        guard let drafter = mtp.drafter as? any CBv2MTPAheadDrafter,
            drafter.draftsAhead || asPlainSteps,
            let layers = mtp.captureLayers, k > 0, b > 0,
            // An adapting depth: only while it stays.
            mtp.config.fixedDraftTokens != nil || mtp.lastVerifyDepth == k,
            mtp.config.acceptance == .exact, !mtp.config.coupledProposals,
            nativeShutdownState == nil, !verify.skippedDrafter, !verify.hasAcceptMask,
            !verify.hasSiblingFlag, verify.shortlistIDs == nil, verify.constraintLogits == nil,
            scheduler.waiting.isEmpty, scheduler.running.count == b
        else { return }
        var captures: [CBv2MTPRowCapture] = []
        var captured: [(row: CBv2SequenceKV, keys: MLXArray, values: MLXArray)] = []
        var anchors: [Int] = []
        for row in verify.rows {
            guard row.freeSpan == nil, let rec = scheduler.record(for: row.id),
                !rec.isPaused, !rec.cancelRequested,
                rec.request.maxTokens - rec.generatedTokenCount > 2 * k + 1,
                let state = kvStates[row.id], let full = state[layers.full],
                let sliding = state[layers.sliding], full.absoluteOffset > k
            else { return }
            // The round's writes are staged: the views reach to its last token.
            let (fullView, slidingView) = (full.snapshot(), sliding.snapshot())
            anchors.append(full.absoluteOffset - (k + 1))
            captures.append(
                CBv2MTPRowCapture(
                    fullKeys: fullView.keys, fullValues: fullView.values,
                    slidingKeys: slidingView.keys, slidingValues: slidingView.values,
                    slidingStart: sliding.absoluteOffset - sliding.retainedCount,
                    anchor: full.absoluteOffset))
            captured.append((full, fullView.keys, fullView.values))
            captured.append((sliding, slidingView.keys, slidingView.values))
        }
        do {
            // The next round's writes must not overtake these reads.
            try mtpFreezeCaptures(captured)
            let missed = (verify.draftIDs .!= verify.targetTokens[0..., 0 ..< k]).asType(.int32)
            let accepted = (missed.cumsum(axis: 1) .== 0).asType(.int32).sum(axis: 1)
            let at = accepted.reshaped([b, 1])
            let prepared = drafter.prepareAhead(
                rows: captures, anchors: MLXArray(anchors.map { Int32($0) + 1 }) + accepted)
            var token = takeAlong(verify.targetTokens, at, axis: 1).asType(.int32)
            var hidden = takeAlong(
                verify.lastHidden,
                broadcast(at.reshaped([b, 1, 1]), to: [b, 1, verify.lastHidden.dim(2)]), axis: 1)
            var drafts: [MLXArray] = []
            for _ in 0 ..< k {
                let step = drafter.draftStep(tokens: token, hidden: hidden, prepared: prepared)
                drafts.append(step.tokens)
                token = step.tokens.reshaped([b, 1])
                hidden = step.hidden
            }
            try withError { fault in
                asyncEval(drafts)
                try fault.check()
            }
            mtp.draftsAhead = CBv2MTPDraftsAhead(
                rows: Array(zip(verify.rows.map(\.id), anchors)), k: k, drafts: drafts)
        } catch {
            mtp.recordControllerFallback("drafts_ahead_failed")
        }
    }
}
