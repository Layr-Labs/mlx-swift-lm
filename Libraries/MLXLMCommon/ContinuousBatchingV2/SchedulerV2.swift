// Copyright © 2026 Eigen Labs.
//
// ContinuousBatchingV2 — WS-B: unified token-budget scheduler (vLLM-V1 style).
//
// There is no "prefill phase" and no "decode phase". Each request carries a
// token list (prompt + confirmed generated tokens) and `numComputedTokens`
// (tokens fed through the model). At every step `plan()` assigns each request
// `min(remaining, budget)` new tokens so `numComputedTokens` catches up to
// the number of known tokens; decode rows naturally request exactly 1.
// (Reference: vLLM v1 scheduler.py:395-404 — see research report 08 §1.)
//
// This file is PURE, SYNCHRONOUS bookkeeping: no MLX imports, no arrays, no
// I/O. It is fully unit-testable without model weights. All methods must be
// called from a single thread (the engine thread); the engine serializes.

import Foundation

// MARK: - Scheduler errors

/// Submit-side scheduler contract violations (distinct from
/// `CBv2KVError.capacityExhausted`, which is transient back-off).
public enum CBv2SchedulerError: Error, Equatable, Sendable {
    /// A request with this id is already live (waiting or running). Request
    /// ids are engine-scoped: reusing one is only legal after the previous
    /// request carrying it has fully finished. Without this rejection a
    /// duplicate would silently clobber the live record in `byID` while the
    /// stale record kept its queue slot — orphaning the first request's
    /// bookkeeping. The provider already guards against duplicate ids; the
    /// engine now enforces it (PR#62 review).
    case duplicateRequestID(CBv2RequestID)
    /// The engine was constructed with a sampler that did not opt into the
    /// complete token-constraint lifecycle. Reject at submit instead of
    /// silently decoding an unconstrained row.
    case tokenConstraintUnsupportedBySampler
    /// The constraint and request must consume the same output budget.
    /// Divergence would make viability pruning disagree with engine length
    /// termination.
    case tokenConstraintBudgetMismatch(request: Int, constraint: Int)
}

// MARK: - Per-request scheduling record

/// Book-keeping for one request inside the v2 scheduler.
///
/// Token accounting (the vLLM optimistic-advance model):
/// - `tokens` — prompt + CONFIRMED generated token values (host-visible).
/// - `pendingSamples` — samples launched but not yet confirmed (deferred stop
///   detection inspects tokens one step late; chained decode keeps them lazy).
/// - `numComputedTokens` — tokens fed through the model, advanced
///   OPTIMISTICALLY at plan time and rolled back on failure/rejection.
public final class CBv2ScheduledRequest {
    public let request: CBv2Request
    /// Monotonic admission sequence — FCFS tie-break within a priority class.
    public let arrivalSeq: UInt64
    public let submittedAt: Date
    /// Engine enqueue instant (`DispatchTime.now().uptimeNanoseconds`, ONE
    /// read in `SchedulerV2.enqueue`). Every `CBv2RequestTiming` offset is
    /// measured from here using the step's existing clock reads.
    public internal(set) var enqueuedNanos: UInt64
    /// Per-request timing stamps and step-participation counters. Engine
    /// thread only; exported once on the terminal usage (see
    /// `CBv2RequestTiming+Stamps.swift`).
    internal var timing = CBv2RequestTiming()
    /// Backpressure pause start (monotonic), nil while running.
    internal var pausedSince: ContinuousClock.Instant?

    /// Prompt + confirmed generated tokens.
    public internal(set) var tokens: [Int]
    /// Tokens fed through the model (optimistically advanced at plan time).
    public internal(set) var numComputedTokens: Int = 0
    /// Samples launched but not yet confirmed on the host.
    public internal(set) var pendingSamples: Int = 0
    public internal(set) var status: CBv2RequestStatus = .waiting
    /// Backpressure: slot retained, scheduling skipped until the consumer
    /// drains its event stream.
    public internal(set) var isPaused: Bool = false
    /// Set by the engine's cancel path; the row is dropped at the next step
    /// boundary. `plan()` never assigns work to a cancel-pending row.
    public internal(set) var cancelRequested: Bool = false
    /// Times this request was preempted (telemetry).
    public internal(set) var preemptionCount: Int = 0
    /// Active exact-prefix replay contract. Set only after atomic adoption;
    /// cleared on preemption because the adopted state is discarded.
    internal var prefixReusePlan: CBv2PrefixReusePlan?
    /// Segmented rows prepay their complete backend promise, including MTP
    /// and recurrent obligations. This does not advance computed tokens.
    internal let fullSequenceCapacityTokens: Int?
    internal var prefixReplayBoundarySplits = 0
    internal var plannedPrefillChunkSize = 0
    internal var recurrentChunkWaits = 0
    /// Monotonic capture veto from an actually packed/disarmed range. This
    /// prevents scheduling a later short boundary that capture cannot use.
    internal var shortCheckpointCaptureDisarmed = false
    /// One actual long range's end, carried only while its qualified solo
    /// geometry remains compatible. Plans restore changes on rollback.
    internal var demandedCheckpointContinuation: CBv2DemandedCheckpointContinuation?

    public var id: CBv2RequestID { request.id }
    public var numTokens: Int { tokens.count }
    /// Known + in-flight tokens: what `numComputedTokens` catches up to.
    public var effectiveTokenCount: Int { tokens.count + pendingSamples }
    public var generatedTokenCount: Int { tokens.count - request.promptTokens.count }
    /// A decode row: exactly one un-computed token remains (its next input).
    public var isDecodeReady: Bool { effectiveTokenCount - numComputedTokens == 1 }
    var remainingTokens: Int { effectiveTokenCount - numComputedTokens }

    /// Coalesced multimodal mask blocks (absolute prompt positions; adjacent
    /// image spans merge — they attend bidirectionally as one block). Empty
    /// for text requests. Chunk planning must NEVER split one of these
    /// across prefill chunks (`snappedChunkTokens`); the whole block's
    /// bidirectional attention needs all of its keys in one forward.
    public let multimodalBlocks: [CBv2ImageSpan]

    init(
        request: CBv2Request, arrivalSeq: UInt64, submittedAt: Date,
        enqueuedNanos: UInt64 = 0, reserveFullSequenceTokens: Bool = false
    ) {
        self.request = request
        self.arrivalSeq = arrivalSeq
        self.submittedAt = submittedAt
        self.enqueuedNanos = enqueuedNanos
        self.tokens = request.promptTokens
        let (maximum, overflow) = request.promptTokens.count.addingReportingOverflow(
            max(1, request.maxTokens))
        self.fullSequenceCapacityTokens =
            reserveFullSequenceTokens ? (overflow ? Int.max : maximum) : nil
        self.multimodalBlocks =
            request.multimodal?.attention == .bidirectionalSpans
            ? CBv2MultimodalPlan.coalescedBlocks(spans: request.multimodal?.spans ?? [])
            : []
    }

    func capacityTokensForChunk(start: Int, count: Int) -> Int {
        Self.capacityTokensForChunk(
            start: start, count: count, plan: prefixReusePlan,
            fullSequenceTokens: fullSequenceCapacityTokens)
    }

    /// Shared by scheduling, rollback, MTP planning and deadline projection.
    /// Adoption has already prepaid its plan; a cold row prepays only on its
    /// first assignment. Rolling an unexecuted first assignment back refunds
    /// that same amount, while later speculative rollbacks retain the promise.
    static func capacityTokensForChunk(
        start: Int, count: Int, plan: CBv2PrefixReusePlan?, fullSequenceTokens: Int?
    ) -> Int {
        if let plan { return plan.capacityTokensForChunk(start: start, count: count) }
        if let fullSequenceTokens { return start == 0 && count > 0 ? fullSequenceTokens : 0 }
        return count
    }

    /// Snap a proposed prefill chunk `[start, start + proposed)` so no
    /// multimodal block is split across chunk boundaries:
    ///  - a proposed end STRICTLY inside a block SHRINKS to the block's
    ///    start (the block rides a later chunk whole), unless the chunk
    ///    begins exactly at that block — then it EXTENDS to the block's end
    ///    (may exceed `prefillChunkSize`; that is the intended "snap over"),
    ///    bounded by the step's remaining token `budget`;
    ///  - returns 0 when the block cannot fit this step's remaining budget
    ///    (the row simply waits for a step with more headroom — submit-time
    ///    validation guarantees every block fits a FULL step budget).
    /// Text requests (no blocks) return `proposed` unchanged.
    func snappedChunkTokens(start: Int, proposed: Int, budget: Int) -> Int {
        let unclamped = proposed
        let proposed = prefixReusePlan?.clampedChunk(start: start, proposed: proposed) ?? proposed
        if prefixReusePlan?.recurrentChunkSize != nil {
            recurrentChunkWaits = proposed == 0 ? recurrentChunkWaits + 1 : 0
        }
        if proposed < unclamped {
            prefixReplayBoundarySplits += 1
        }
        guard proposed > 0, !multimodalBlocks.isEmpty else { return proposed }
        // Chunks never split blocks, so a chunk can never START strictly
        // inside one (preemption restarts at 0; adoption is excluded for
        // multimodal requests).
        assert(
            !multimodalBlocks.contains { start > $0.tokenOffset && start < $0.end },
            "CBv2 multimodal: chunk start \(start) lies inside a block — a previous chunk split it"
        )
        let end = start + proposed
        guard let block = multimodalBlocks.first(where: { $0.tokenOffset < end && end < $0.end })
        else { return proposed }
        if block.tokenOffset > start {
            return block.tokenOffset - start
        }
        // The chunk begins at the block's start: the whole block must ride
        // this chunk (blocks are maximal contiguous runs, so the extended
        // end lands on a block edge, never inside another block).
        let needed = block.end - start
        return needed <= budget ? needed : 0
    }
}

// MARK: - SchedulerV2

/// vLLM-V1-style scheduler: single token budget per step, RUNNING first in
/// order, WAITING admitted while budget and slots allow (chunked prefill =
/// partial token counts), optimistic advance with rollback, and preemption
/// (lowest priority / youngest victim, requeued front) as the capacity
/// backstop.
public final class SchedulerV2 {
    public let config: CBv2SchedulerConfig
    /// Soft KV capacity oracle (AdmissionV2). Optional so pure simulations
    /// can run without any capacity model.
    let capacity: CBv2StepCapacity?

    /// MTP speculation hook (set by the engine loop): returns the number of
    /// EXTRA speculative draft tokens (k ≥ 0) to plan for a decode-ready
    /// RUNNING row this step, making its assignment 1 + k. Consulted ONLY
    /// when `remainingTokens == 1` — never for paused/cancelled rows,
    /// prefill chunks, or waiting admission. nil ⇒ planning is byte-identical
    /// to plain decode.
    public var speculationPlanner: ((CBv2ScheduledRequest) -> Int)?
    /// Pure upper bound for `1+k` deadline projection. The live planner has
    /// engine-state side effects and cannot be called from a non-mutating
    /// projection; this bound keeps speculative false rejection capped at the
    /// configured/tested MTP width instead of charging the whole step budget.
    var speculationDraftTokenUpperBound: Int?
    /// Pure mirror of the live MTP plan's depth gates for a step with the
    /// given decode-ready rows: zero beyond `maxSpeculativeBatch`, otherwise
    /// the automatic verification envelope. Reads only immutable config.
    /// nil leaves the projection charging `1+k` at every width.
    var speculationDepthCeiling: ((Int) -> Int)?

    /// OPT-IN mixed-step prefill quota (nil ⇒ disabled, byte-identical to the
    /// unguarded vLLM-V1 behavior).
    ///
    /// PROBLEM: one budget of `maxBatchedTokensPerStep` covers decode AND
    /// prefill, so a step can pair one decoding row's single token with
    /// several full prefill chunks. All of it shares one `asyncEval` and one
    /// readback boundary, so the decoding request's inter-token latency
    /// tracks the whole mixed forward, not its own 1 token.
    ///
    /// SEMANTICS when non-nil: within a single `plan()`, IF the step carries
    /// decode work (at least one schedulable RUNNING row with
    /// `isDecodeReady`), the cumulative tokens assigned to PREFILL rows in
    /// that plan are limited to this value. It is a SECOND budget layered on
    /// top of `budget`, consumed in the same order the rows are visited, so
    /// the earliest prefill row (running order, then waiting order) has first
    /// claim. A row whose remaining quota is 0 is simply SKIPPED: no
    /// optimistic advance, no capacity reservation, no preemption, no
    /// cancellation, and it keeps its queue position.
    ///
    /// NOT capped: decode rows (never — including their MTP speculative
    /// width), pure-prefill steps (no decode row ⇒ the quota is not armed at
    /// all), and the one-shot deferred multimodal-block row — whether it is
    /// admitted from `waiting` or already `running` (its tokens count against
    /// the quota for the rest of the step, but it is never blocked by it —
    /// otherwise the block starvation guard would be defeated).
    ///
    /// NO STARVATION: the quota only ever *defers* prefill work, and the set
    /// of decode rows can only be replenished by rows that finished prefill.
    /// (a) Prefill rows are visited in FIFO/priority order and the quota is
    /// consumed in that order, so the head prefill row gets first claim every
    /// capped step; with `cap >= 1` it advances by at least 1 token per step
    /// until its prompt is done, then it leaves the prefill set. (b) Even
    /// with `cap == 0`, decode rows have finite output budgets and no NEW
    /// decode row can appear while prefill is fully blocked, so the running
    /// set drains to zero decode rows and the next step is pure prefill —
    /// which is uncapped. A skipped row therefore always gets a later step.
    public var mixedStepPrefillTokenCap: Int?

    /// RUNNING requests, in admission order (plan preserves this order,
    /// with ONE exception: a row starved by the block-chunk guard is moved
    /// to the front — see `deferredBlockRequestID`).
    public private(set) var running: [CBv2ScheduledRequest] = []
    /// WAITING requests, sorted by (priority desc, arrivalSeq asc); preempted
    /// requests are re-inserted at the FRONT of their priority class.
    public private(set) var waiting: [CBv2ScheduledRequest] = []

    private var byID: [CBv2RequestID: CBv2ScheduledRequest] = [:]
    private var nextArrivalSeq: UInt64 = 0
    /// Set by the engine after a step's transient scratch was refused
    /// (`CBv2StepScratchRefusal`) and it requeued rows to make the rest fit.
    /// Waiting rows are not admitted until a running request finishes, is
    /// preempted or is requeued — re-admitting them sooner only repeats the
    /// refusal.
    public private(set) var admissionHeld = false
    /// The hold is inert while nothing runs, so it can never strand the queue.
    public var admissionHoldActive: Bool { admissionHeld && !running.isEmpty }
    /// Enabled only for a backend that materializes its whole sequence promise.
    var reserveFullSequenceTokens = false

    /// Fixed prompt-chunk grid (`CBv2ModelCapabilities.requiresFixedPrefillChunkGrid`;
    /// nil = off, the historical planning). A text prompt's chunks then end
    /// only at multiples of this size from position 0 or at the prompt's
    /// end: a chunk the step's remaining budget cannot hold waits for a
    /// later step instead of being shortened, solo stripes are cut at grid
    /// boundaries, and demanded short checkpoints are not taken. Progress:
    /// the first prompt row visited in a step always gets its full grid
    /// chunk, even past the step budget. Requests with multimodal blocks keep
    /// the block snapping (not covered by the grid). Suppressed when
    /// `prefillChunkAlignment` is set.
    public var fixedPrefillChunkGrid: Int?
    /// Set with `fixedPrefillChunkGrid` for models whose prompt partition must
    /// not depend on company (`CBv2ModelCapabilities.prefillPartitionIgnoresCompany`):
    /// no solo stripe arms, every text prompt row takes its company-invariant
    /// grid cell (the grid is the stripe a lone request took), and demanded
    /// prompt-end / fork-target checkpoint cuts apply to that invariant cell.
    public var disarmsSoloStripe = false

    /// The model's prefill grid (`CBv2ModelCapabilities.prefillChunkAlignment`),
    /// installed by the engine; nil keeps ordinary chunking. A text prompt is
    /// cut only at multiples of it, at the prompt end and at a boundary its
    /// prefix plan requires (`prefillGridCell`), and each cell runs whole or
    /// waits, so load and other requests never move a cut. The solo stripe,
    /// the plain chunk and the demanded checkpoint ranges do not apply to such
    /// a row. A step may carry one cell even when `maxBatchedTokensPerStep`
    /// is smaller.
    ///
    /// Fairness: decode rows are planned before prompt rows, so a cell takes
    /// only what they leave. A cell that does not fit waits, then gets first
    /// claim on the next step's whole budget through the multimodal block's
    /// guard (`deferredBlockRequestID`), exempt from the mixed-step quota and
    /// the prompt-row limits. Only a claim step can leave a decode row
    /// without a token, and a claim step arms no further claim, so a decode
    /// row waits at most one step for a cell, and the first cell that did
    /// not fit runs within two steps; others take claims in running order.
    var prefillChunkAlignment: Int?

    /// Whether a text prompt that finishes in this step may be admitted past
    /// a full complement of partial prefills
    /// (`CBv2SchedulerConfig.finishingPromptsPassPartialCap`). A fixed grid
    /// keeps serialized admission. Shared by `plan()` and the first-token
    /// projection.
    var finishingPromptsMayPassPartialCap: Bool {
        config.finishingPromptsPassPartialCap
            && fixedPrefillChunkGrid == nil
            && prefillChunkAlignment == nil
    }

    /// Starvation guard for block-sized vision chunks (PR#63 review): the id
    /// of a row whose next multimodal block, or prefill grid cell
    /// (`prefillChunkAlignment`), fits a FULL step budget (submit validates
    /// blocks; a step always holds one cell) but not the budget REMAINING
    /// after earlier rows were assigned this step. The NEXT `plan()` gives that row first claim on
    /// the fresh budget — a running row is moved to the front of `running`,
    /// a waiting row is admitted ahead of the running pass — because
    /// otherwise persistent earlier rows (e.g. long decodes at 1 token/step)
    /// can pin the remaining budget below the block size for the row's whole
    /// deadline and it never progresses.
    private(set) var deferredBlockRequestID: CBv2RequestID?
    /// A waiting one-cell text prompt that claimed the next step's cell under
    /// the fixed grid (`CBv2SchedulerConfig.finishingPromptsClaimUnderFixedGrid`):
    /// the next `plan()` admits it first and whole. One at a time.
    private(set) var fixedGridFinishingClaimID: CBv2RequestID?
    /// Captured chunk of an ordinary text finishing prompt that gets its own
    /// step (`CBv2SchedulerConfig.mixedStepSinglePromptChunk`). The chunk is
    /// the exact cut the mixed plan that deferred the row computed, so the
    /// claim preserves its chunk geometry. One at a time.
    struct MixedFinishingClaim: Equatable {
        let id: CBv2RequestID
        /// Keys request-ID reuse: a new request with the claimed row's finished
        /// id never inherits its claim.
        let arrivalSeq: UInt64
        let startComputedTokens: Int
        let tokens: Int
    }
    private(set) var mixedFinishingClaim: MixedFinishingClaim?
    /// The claims each mid-prefill row has been passed by
    /// (`maxFinishingClaimsPerPartialPrefill`); pruned to live mid-prefill rows.
    /// `rollback(_:)` does not undo a count, so a rolled-back claim still
    /// spends one of the row's passes (conservative: fewer claims, never more).
    private(set) var finishingClaimsPassed: [CBv2RequestID: Int] = [:]
    /// The most claims one mid-prefill row is passed by under the fixed grid:
    /// each costs it one step, so its extra wait is at most this many cells.
    static let maxFinishingClaimsPerPartialPrefill = 2
    /// Decode-only plans still owed before the next prompt chunk
    /// (`CBv2SchedulerConfig.decodeStepsBetweenPrefillChunks`). The
    /// first-token projection starts from it.
    private(set) var decodeOnlyStepsOwed = 0

    public init(config: CBv2SchedulerConfig, capacity: CBv2StepCapacity? = nil) {
        self.config = config
        self.mixedStepPrefillTokenCap = config.mixedStepPrefillTokenCap
        self.capacity = capacity
    }

    // MARK: Queries

    public var waitingCount: Int { waiting.count }
    public var runningCount: Int { running.count }
    public var hasWork: Bool { !running.isEmpty || !waiting.isEmpty }
    /// Tokens known + in flight across running requests (capacity snapshot).
    /// Includes `pendingSamples` — an in-flight MTP row counts its 1+k
    /// unconfirmed drafts — an intentionally optimistic capacity signal
    /// (finalize discards trim it right back).
    public var activeTokens: Int { running.reduce(0) { $0 + $1.effectiveTokenCount } }

    public func record(for id: CBv2RequestID) -> CBv2ScheduledRequest? { byID[id] }

    /// The grid cell `[start, start + cell)` of a prompt row, or nil when the
    /// row is not cut on the grid: no alignment, a row with multimodal blocks
    /// or a recurrent chunk stride of its own, or a decode row. The cell ends
    /// at the next multiple of the alignment, the prompt end, `end`, or a
    /// boundary the prefix plan requires (`CBv2PrefixReusePlan.clampedChunk`),
    /// whichever comes first. Shared by `plan()` and the deadline projection.
    static func prefillGridCell(
        alignment: Int?, start: Int, promptTokens: Int, end: Int,
        plan: CBv2PrefixReusePlan?, hasBlocks: Bool
    ) -> Int? {
        guard let alignment, alignment > 0, !hasBlocks, plan?.recurrentChunkSize == nil,
            start >= 0, end - start > 1
        else { return nil }
        var cellEnd = min((start / alignment + 1) * alignment, end)
        if start < promptTokens { cellEnd = min(cellEnd, promptTokens) }
        let cell = cellEnd - start
        return plan?.clampedChunk(start: start, proposed: cell) ?? cell
    }

    func prefillGridCell(for rec: CBv2ScheduledRequest) -> Int? {
        Self.prefillGridCell(
            alignment: prefillChunkAlignment, start: rec.numComputedTokens,
            promptTokens: rec.request.promptTokens.count, end: rec.effectiveTokenCount,
            plan: rec.prefixReusePlan, hasBlocks: !rec.multimodalBlocks.isEmpty)
    }

    // MARK: Submission

    /// Enqueue a new request. Throws `CBv2SchedulerError.duplicateRequestID`
    /// when a request with the same id is still live (waiting or running),
    /// and `capacityExhausted` when the waiting queue is full (`maxWaiting`).
    ///
    /// ORDER IS LOAD-BEARING: the duplicate check runs BEFORE any state
    /// mutation, so a rejected duplicate leaves the live record's `byID`
    /// entry and queue slot untouched (`enqueue` is the only `byID` writer).
    /// The engine mirrors this discipline one layer up: `EngineV2.submit`
    /// refuses to register a stream for a live id, so the duplicate can
    /// never orphan the original request's stream either (PR#62 review).
    @discardableResult
    public func enqueue(
        _ request: CBv2Request, now: Date = Date()
    ) throws -> CBv2ScheduledRequest {
        guard byID[request.id] == nil else {
            throw CBv2SchedulerError.duplicateRequestID(request.id)
        }
        guard waiting.count < config.maxWaiting else {
            throw CBv2KVError.capacityExhausted(needed: 1, available: 0)
        }
        // ONE monotonic read per enqueue: the origin of every timing offset.
        let record = CBv2ScheduledRequest(
            request: request, arrivalSeq: nextArrivalSeq, submittedAt: now,
            enqueuedNanos: DispatchTime.now().uptimeNanoseconds,
            reserveFullSequenceTokens: reserveFullSequenceTokens)
        nextArrivalSeq += 1
        byID[request.id] = record
        insertWaiting(record, preemptedRequeue: false)
        return record
    }

    // MARK: Plan (the vLLM-V1 core)

    /// Produce one step's work assignment under a single token budget.
    ///
    /// - RUNNING first, in order: each gets `min(remaining, chunk, budget)`;
    ///   decode rows request exactly 1.
    /// - On `capacityExhausted` from the capacity oracle, preempt the lowest
    ///   priority / youngest running request (free KV via the returned
    ///   `preemptions`, keep generated tokens, requeue front,
    ///   `numComputedTokens = 0`). If the victim is the requester itself,
    ///   scheduling stops (vLLM scheduler.py:573-575).
    /// - WAITING admitted only if nothing was preempted this step
    ///   (vLLM scheduler.py:634), while budget and `maxConcurrentRequests`
    ///   allow; chunked prefill admits with a partial token count.
    /// - `numComputedTokens` advances optimistically at plan time; use
    ///   `rollback(_:)` if the planned step is never executed.
    public func plan() -> CBv2StepPlan {
        if !finishingClaimsPassed.isEmpty {
            let midPrefill = Set(running.filter { !$0.isDecodeReady }.map(\.id))
            finishingClaimsPassed = finishingClaimsPassed.filter { midPrefill.contains($0.key) }
        }
        // An armed claim whose row left the queue (admitted the ordinary way,
        // cancelled or finished) no longer holds the claim slot.
        if let claimID = fixedGridFinishingClaimID, !waiting.contains(where: { $0.id == claimID }) {
            fixedGridFinishingClaimID = nil
        }
        if let claim = mixedFinishingClaim {
            let live = (running + waiting).contains {
                $0.id == claim.id && $0.arrivalSeq == claim.arrivalSeq
                    && $0.numComputedTokens == claim.startComputedTokens
                    && !$0.cancelRequested && !$0.isPaused
            }
            if !live { mixedFinishingClaim = nil }
        }
        // Solo-prefill stripe (`CBv2SchedulerConfig.soloPrefillStripeTokens`).
        // Armed ONLY when this plan cannot delay anyone else's work: exactly
        // one live request exists across running+waiting (paused rows count —
        // they resume), it has no bidirectional blocks (causal media follows
        // its optional preserved stripe ceiling), it is prefilling (not decode-ready),
        // and it is not itself paused. Solo also means raising the step
        // budget to the stripe cannot starve a decode row — there is none.
        let soloStripe: (tokens: Int, id: CBv2RequestID)? = {
            guard !disarmsSoloStripe, let stripe = config.soloPrefillStripeTokens,
                stripe > config.prefillChunkSize
            else { return nil }
            let liveRunning = running.filter {
                !$0.cancelRequested && $0.remainingTokens > 0
            }
            let candidate: CBv2ScheduledRequest?
            if liveRunning.count + waiting.count == 1 {
                candidate = liveRunning.first ?? waiting.first
            } else if config.maxConcurrentPartialPrefills == 1,
                liveRunning.count <= 1,
                !liveRunning.contains(where: { $0.isDecodeReady && !$0.isPaused }),
                deferredBlockRequestID == nil
            {
                // Serialized-prefill policy: waiters queue behind the one
                // active prefill BY POLICY, so striping it only brings
                // their turns forward. Decode company still disarms. A
                // pending deferred BLOCK admission is the one waiter the
                // policy does NOT serialize — it is cap-exempt and admitted
                // ahead of the running pass with first claim on the step —
                // so a stripe must never run beside it.
                candidate = liveRunning.first ?? waiting.first
            } else {
                candidate = nil
            }
            guard let solo = candidate,
                !solo.isPaused, !solo.cancelRequested,
                solo.multimodalBlocks.isEmpty,
                solo.remainingTokens > 1
            else { return nil }
            guard
                let selectedStripe = config.resolvedSoloPrefillStripeTokens(
                    isMultimodal: solo.request.multimodal != nil)
            else { return nil }
            return (tokens: selectedStripe, id: solo.id)
        }()
        let soloStripeTokens = soloStripe?.tokens
        // The stripe belongs to ONE armed request. A successor admitted in
        // the striped row's final step (its remainder < stripe leaves step
        // budget behind) must take the PLAIN chunk, or its oversized first
        // chunk delays the striped row's own sample — defeating the very
        // TTFT the stripe exists for.
        func prefillChunkCap(for rec: CBv2ScheduledRequest) -> Int {
            if let alignment = prefillChunkAlignment, let cell = prefillGridCell(for: rec) {
                rec.plannedPrefillChunkSize = alignment
                return cell
            }
            var cap =
                rec.prefixReusePlan?.recurrentChunkSize
                ?? (soloStripe?.id == rec.id
                    ? soloStripe!.tokens
                    : config.plainPrefillChunkSize(
                        hasBidirectionalBlocks: !rec.multimodalBlocks.isEmpty))
            if prefillChunkAlignment == nil, disarmsSoloStripe, let grid = fixedPrefillChunkGrid,
                rec.prefixReusePlan?.recurrentChunkSize == nil, rec.multimodalBlocks.isEmpty
            {
                cap = max(cap, grid)
            }
            rec.plannedPrefillChunkSize = cap
            return cap
        }
        // Fixed chunk grid (`fixedPrefillChunkGrid`, suppressed when the
        // model-enforced `prefillChunkAlignment` grid owns the step): whether
        // a prompt row already got a grid chunk this step, and the
        // grid-aligned chunk of `rec` within `proposed` tokens (nil when the
        // grid does not apply to the row; 0 = wait).
        let fixedGrid: Int? =
            prefillChunkAlignment == nil
            ? fixedPrefillChunkGrid.flatMap { $0 > 0 ? $0 : nil }
            : nil
        let companyInvariantGrid: Int? = disarmsSoloStripe ? fixedGrid : nil
        var gridChunkAssigned = false
        func gridApplies(to rec: CBv2ScheduledRequest) -> Bool {
            guard fixedGrid != nil, rec.multimodalBlocks.isEmpty else { return false }
            return rec.numComputedTokens < rec.request.promptTokens.count
        }
        var demandedShortCheckpointPositions: [CBv2RequestID: Int] = [:]
        var demandedCheckpointRanges: [CBv2RequestID: CBv2DemandedCheckpointRange] = [:]
        func demandedCheckpointChunk(for rec: CBv2ScheduledRequest, proposed: Int) -> Int {
            if fixedPrefillChunkGrid != nil, !disarmsSoloStripe, rec.multimodalBlocks.isEmpty {
                return proposed
            }
            let effectiveStripe =
                soloStripe?.id == rec.id ? soloStripe?.tokens : companyInvariantGrid
            let latestMinimumGain =
                companyInvariantGrid != nil ? CBv2SchedulerConfig.demandedBoundaryAlignment : nil
            let range = config.demandedCheckpointRange(
                promptTokens: rec.request.promptTokens.count,
                hintTokens: rec.request.prefixCheckpointTargetTokens,
                computedTokens: rec.numComputedTokens, proposed: proposed,
                armedSoloStripeTokens: effectiveStripe,
                hasPrefixReuse: rec.prefixReusePlan != nil,
                requestAllowsCheckpoint: rec.canScheduleDemandedShortCheckpoint,
                continuation: rec.demandedCheckpointContinuation,
                latestMinimumGainTokens: latestMinimumGain)
            if rec.demandedCheckpointContinuation != nil || range.continuation != nil {
                demandedCheckpointRanges[rec.id] = range
            }
            if range.count < proposed {
                demandedShortCheckpointPositions[rec.id] = rec.numComputedTokens + range.count
            }
            return range.count
        }
        func gridChunk(for rec: CBv2ScheduledRequest, proposed: Int) -> Int? {
            guard gridApplies(to: rec), let grid = fixedGrid else { return nil }
            let start = rec.numComputedTokens
            let promptEnd = rec.request.promptTokens.count
            if disarmsSoloStripe {
                // Company-invariant grid: resolve the row's grid cell
                // independently of decode company, then apply demanded
                // checkpoint cuts to that invariant cell so prompt-end and
                // fork-target boundaries stay identical alone and in company.
                let cellEnd = min(promptEnd, (start / grid + 1) * grid)
                let cell = cellEnd - start
                let cut = demandedCheckpointChunk(for: rec, proposed: cell)
                let snapped = rec.snappedChunkTokens(
                    start: start, proposed: cut, budget: max(proposed, cut))
                guard snapped > 0 else { return 0 }
                if snapped <= proposed || !gridChunkAssigned {
                    gridChunkAssigned = true
                    return snapped
                }
                return 0
            }
            var chunk: Int
            if start + proposed >= promptEnd {
                chunk = promptEnd - start
            } else {
                let boundary = ((start + proposed) / grid) * grid
                chunk = boundary > start ? boundary - start : 0
            }
            if chunk <= 0, !gridChunkAssigned {
                // Progress guarantee: the first prompt row of the step takes
                // its full grid chunk whatever the budget left.
                chunk = min(promptEnd, (start / grid + 1) * grid) - start
            }
            if chunk > 0 { gridChunkAssigned = true }
            return chunk
        }
        // A step always holds one grid cell (`prefillChunkAlignment`).
        let stepTokenLimit = max(config.maxBatchedTokensPerStep, prefillChunkAlignment ?? 0)
        var budget = max(stepTokenLimit, soloStripeTokens ?? 0)
        // The raise above exists ONLY for the armed row. Every other
        // consumer stays inside the configured step limit, or a successor
        // admitted beside the striped row's final short remainder could
        // push the step past `maxBatchedTokensPerStep`.
        var totalAssignedTokens = 0
        var assignments: [(id: CBv2RequestID, numTokens: Int)] = []
        var assignmentIndex: [CBv2RequestID: Int] = [:]
        var preemptions: [CBv2RequestID] = []
        var speculationFallbacks: [CBv2RequestID: CBv2SpeculationFallback] = [:]
        var stopScheduling = false

        // Exact recurrent geometry can stop fitting when another request
        // arrives or capacity shrinks. Bound that wait, then discard the
        // checkpoint and cold-prefill through the ordinary scheduler.
        for rec in running + waiting
        where rec.recurrentChunkWaits >= 3 && rec.pendingSamples == 0 {
            if running.contains(where: { $0 === rec }) {
                preempt(
                    rec, assignments: &assignments, assignmentIndex: &assignmentIndex,
                    budget: &budget)
            } else {
                capacity?.releaseAll(id: rec.id)
                rec.numComputedTokens = 0
                rec.prefixReusePlan = nil
                rec.prefixReplayBoundarySplits = 0
                rec.preemptionCount += 1
            }
            rec.recurrentChunkWaits = 0
            preemptions.append(rec.id)
        }

        // Mixed-step prefill quota (opt-in — see `mixedStepPrefillTokenCap`).
        // Armed ONCE, up front, from the RUNNING set: a step is "mixed" when
        // it carries at least one schedulable decode-ready running row. Rows
        // cannot cross between the decode and prefill sets inside one plan
        // (`isDecodeReady` is a function of state that only `plan()` mutates),
        // so this pre-scan is exact for membership. It is conservative in one
        // direction only: if that decode row later fails to be scheduled
        // (budget exhausted by earlier rows, or `stopScheduling`), the quota
        // stays armed for a plan with no decode assignment — capping prefill
        // slightly harder on a step that was already degenerate. Arming it
        // early is what lets the quota bind on prefill rows that are visited
        // BEFORE the decode row in running order.
        var prefillTokensAssigned = 0
        // Mean-TTFT cap slot accounting: rows that RECEIVED prompt work this
        // plan and remain mid-prefill after their optimistic advance. Work
        // assignment — not membership — is what the cap serializes: a paused
        // row holds no slot (its stalled consumer must not head-of-line
        // block admission), and on resume the FCFS running order hands the
        // slot back to the elder row while younger partials simply receive
        // no prompt work until it finishes.
        var midPrefillAssigned = 0
        let hasDecodeRows = running.contains { rec in
            !rec.isPaused && !rec.cancelRequested && rec.isDecodeReady
        }
        if !hasDecodeRows {
            // A pure-prefill plan keeps the parent path even when the last
            // decode row drained between arming a claim and this step.
            mixedFinishingClaim = nil
        }
        let prefillCap: Int? = {
            guard let cap = mixedStepPrefillTokenCap else { return nil }
            return hasDecodeRows ? max(0, cap) : nil
        }()
        /// Tokens the quota still permits this step (`.max` when disarmed).
        func prefillHeadroom() -> Int {
            guard let prefillCap else { return .max }
            return max(0, prefillCap - prefillTokensAssigned)
        }
        // Mixed-step single-prompt-chunk quantum (opt-in, see
        // `CBv2SchedulerConfig.mixedStepSinglePromptChunk`). Armed only when
        // decode-ready running rows are live and no fixed grid owns the
        // prompt geometry; pure-prefill plans keep the parent path.
        let mixedPromptChunkAllowance: Int? = {
            guard config.mixedStepSinglePromptChunk, hasDecodeRows,
                prefillChunkAlignment == nil, fixedPrefillChunkGrid == nil,
                !disarmsSoloStripe
            else { return nil }
            return config.plainPrefillChunkSize(hasBidirectionalBlocks: false)
        }()
        // Prompt-row ceiling and decode-only interleave (both opt-in). Like
        // the quota they only defer prompt work: no advance, reservation or
        // preemption for a skipped row, and it keeps its queue position.
        let decodeOnlyStepsOwedBefore = decodeOnlyStepsOwed
        let promptWorkHeld = hasDecodeRows && decodeOnlyStepsOwed > 0
        var prefillRowsAssigned = 0
        func admitsPromptRow() -> Bool {
            guard !promptWorkHeld else { return false }
            guard let cap = config.maxPrefillRowsPerStep, cap > 0 else { return true }
            return prefillRowsAssigned < cap
        }

        // 0. Starved block-sized chunk from the previous step: first claim on
        // this step's full budget (see `deferredBlockRequestID`). One-shot —
        // re-armed below if the row starves again.
        var deferredAdmittedID: CBv2RequestID? = nil
        var deferredRunningID: CBv2RequestID? = nil
        if let deferredID = deferredBlockRequestID {
            deferredBlockRequestID = nil
            if let dIdx = running.firstIndex(where: { $0.id == deferredID }) {
                // Move to the FRONT of the running order (persistently, so a
                // chunk of leading text this step still leaves it in front
                // for the block itself next step).
                if dIdx > 0 { running.insert(running.remove(at: dIdx), at: 0) }
                // Remembered for the running pass so the quota can exempt it
                // — the marker itself is consumed here (one-shot).
                deferredRunningID = deferredID
            } else if !admissionHoldActive,
                let wIdx = waiting.firstIndex(where: { $0.id == deferredID })
            {
                deferredAdmittedID = admitDeferredBlockRow(
                    at: wIdx, budget: &budget, totalAssignedTokens: &totalAssignedTokens,
                    assignments: &assignments, assignmentIndex: &assignmentIndex)
            }
        }
        // 0b. A one-cell text prompt's claim under the fixed grid
        // (`finishingPromptsClaimUnderFixedGrid`): admitted first and whole, so
        // it finishes its prompt in this step. It takes the step's grid cell,
        // so the mid-prefill row's next cell waits one step. Charged and exempt
        // like the deferred block row below. Kept armed through a decode-only
        // hold or another claim this step; dropped if the row left the queue.
        if let claimID = fixedGridFinishingClaimID, deferredAdmittedID == nil,
            deferredRunningID == nil,
            !promptWorkHeld, !admissionHoldActive
        {
            fixedGridFinishingClaimID = nil
            if let grid = fixedGrid, let wIdx = waiting.firstIndex(where: { $0.id == claimID }) {
                let passed = running.filter {
                    !$0.isDecodeReady && !$0.isPaused && !$0.cancelRequested
                        && $0.numComputedTokens > 0
                }
                // Every decode row keeps at least its one token in the claim
                // step: the claim is admitted only beside that reserve, else
                // it is dropped (no pass counted) and the row waits as before.
                let decodeReserve = running.filter {
                    $0.isDecodeReady && !$0.isPaused && !$0.cancelRequested
                        && $0.remainingTokens > 0
                }.count
                if let admitted = admitFixedGridFinishingClaim(
                    at: wIdx, grid: grid, decodeReserve: decodeReserve, budget: &budget,
                    totalAssignedTokens: &totalAssignedTokens,
                    assignments: &assignments, assignmentIndex: &assignmentIndex)
                {
                    deferredAdmittedID = admitted
                    gridChunkAssigned = true
                    for row in passed { finishingClaimsPassed[row.id, default: 0] += 1 }
                }
            }
        }
        // A waiting finishing prompt that the paired mixed plan would have
        // co-scheduled beside a continuing mid-prefill row gets its own step
        // first: the running prompt row waits this step, and the waiter's
        // whole remainder is admitted beside one reserved token per decode
        // row. Bounded to the one case where the paired plan's cut for that
        // waiter is its whole remainder (its step budget, mixed quota and
        // row cap all leave room for it) and the running mid-prefill row has
        // passes left, so the claim preserves both rows' cuts exactly.
        let mixedPriorityClaim: MixedFinishingClaim? = {
            guard mixedPromptChunkAllowance != nil, !promptWorkHeld,
                !admissionHoldActive, preemptions.isEmpty, !stopScheduling,
                deferredAdmittedID == nil, deferredRunningID == nil,
                mixedFinishingClaim == nil, midPrefillAssigned == 0,
                running.count < config.maxConcurrentRequests
            else { return nil }
            if let rowsCap = config.maxPrefillRowsPerStep, rowsCap > 0, rowsCap <= 1 {
                return nil
            }
            let plain = config.plainPrefillChunkSize(hasBidirectionalBlocks: false)
            let runningPrompts = running.filter {
                !$0.isDecodeReady && !$0.isPaused && !$0.cancelRequested
                    && $0.remainingTokens > 0
            }
            guard runningPrompts.count == 1, let runner = runningPrompts.first,
                runner.remainingTokens > 1, runner.numComputedTokens > 0,
                mixedSingleChunkPromptCut(
                    runner, proposed: min(runner.remainingTokens, plain), gridCell: nil) != nil
            else { return nil }
            if let cap = config.maxConcurrentPartialPrefills, cap == 1,
                !finishingPromptsMayPassPartialCap
            {
                return nil
            }
            let runnerChunk = min(runner.remainingTokens, plain)
            let decodeRows = running.filter {
                $0.isDecodeReady && !$0.isPaused && !$0.cancelRequested
                    && $0.remainingTokens > 0
            }.count
            guard decodeRows > 0 else { return nil }
            var decodeWorst = decodeRows
            if speculationPlanner != nil {
                guard let upper = speculationDraftTokenUpperBound else { return nil }
                decodeWorst = decodeRows * (1 + max(0, upper))
            }
            guard let head = waiting.first(where: { !$0.isPaused }) else { return nil }
            guard !head.cancelRequested, head.pendingSamples == 0,
                head.request.multimodal == nil,
                head.remainingTokens <= plain,
                head.remainingTokens + decodeWorst + runnerChunk <= stepTokenLimit,
                prefillCap == nil
                    || head.remainingTokens + runnerChunk <= (prefillCap ?? Int.max),
                mixedSingleChunkPromptCut(
                    head, proposed: head.remainingTokens, gridCell: nil) != nil,
                finishingClaimsPassed[runner.id, default: 0]
                    < Self.maxFinishingClaimsPerPartialPrefill
            else { return nil }
            return MixedFinishingClaim(
                id: head.id, arrivalSeq: head.arrivalSeq,
                startComputedTokens: head.numComputedTokens,
                tokens: head.remainingTokens)
        }()
        if let priority = mixedPriorityClaim { mixedFinishingClaim = priority }
        // 0c. An ordinary text finishing prompt's own step
        // (`mixedStepSinglePromptChunk`). Its chunk is the cut captured in
        // the mixed plan that deferred it (or the whole remainder the paired
        // plan would have co-scheduled); it runs first beside one token
        // reserved for every decode row, and other prompt rows wait this
        // step. One-shot; dropped when the row left the queue, moved its
        // cursor or no longer fits.
        var mixedOwnStepClaimID: CBv2RequestID? = nil
        if let claim = mixedFinishingClaim, hasDecodeRows,
            deferredAdmittedID == nil, deferredRunningID == nil, !admissionHoldActive
        {
            mixedFinishingClaim = nil
            let decodeRows = running.filter {
                $0.isDecodeReady && !$0.isPaused && !$0.cancelRequested
                    && $0.remainingTokens > 0
            }.count
            // Reserve the speculation upper bound per decode row: a claim is
            // admitted before the running pass, so one-token-per-row would let
            // an earlier speculative width take a later decode row's token.
            let decodeReserve: Int?
            if decodeRows == 0 {
                decodeReserve = 0
            } else if speculationPlanner == nil {
                decodeReserve = decodeRows
            } else {
                decodeReserve = speculationDraftTokenUpperBound.map {
                    decodeRows * (1 + max(0, $0))
                }
            }
            let passed = running.filter {
                $0.id != claim.id && !$0.isDecodeReady && !$0.isPaused
                    && !$0.cancelRequested && $0.numComputedTokens > 0
            }
            let passesAvailable = passed.allSatisfy {
                finishingClaimsPassed[$0.id, default: 0]
                    < Self.maxFinishingClaimsPerPartialPrefill
            }
            if let decodeReserve, passesAvailable,
                let admitted = admitMixedFinishingClaim(
                    claim, decodeReserve: decodeReserve, budget: &budget,
                    totalAssignedTokens: &totalAssignedTokens,
                    assignments: &assignments, assignmentIndex: &assignmentIndex)
            {
                deferredAdmittedID = admitted
                mixedOwnStepClaimID = admitted
                for row in passed where row.id != admitted {
                    finishingClaimsPassed[row.id, default: 0] += 1
                }
            }
        }
        // The deferred block row is EXEMPT from the quota (it must keep its
        // first claim on the full budget or the block starvation guard is
        // defeated), but its tokens are prefill and are charged to the quota
        // so the rest of the step stays bounded. This is the one path that
        // can overshoot the cap, and only for multimodal block chunks.
        if let admitted = deferredAdmittedID, let aIdx = assignmentIndex[admitted] {
            prefillTokensAssigned += assignments[aIdx].numTokens
            prefillRowsAssigned += 1
        }

        // A claim step arms no further claim, so claim steps never follow
        // each other (see `prefillChunkAlignment`).
        let claimStep = deferredRunningID != nil || deferredAdmittedID != nil
        func armGridClaim(_ rec: CBv2ScheduledRequest) {
            if !claimStep, deferredBlockRequestID == nil { deferredBlockRequestID = rec.id }
        }
        /// The fixed-grid finishing claim (`finishingPromptsClaimUnderFixedGrid`)
        /// for a head waiter held by the partial cap: a text prompt with no prefix
        /// reuse whose whole remainder lies in one grid cell, while every
        /// mid-prefill row has room for one more pass.
        func armFixedGridFinishingClaim(_ rec: CBv2ScheduledRequest) {
            // Company-invariant grid only (`disarmsSoloStripe`, EngineV2): there
            // a cell's arithmetic depends on its own cuts alone, which is what
            // leaves the claimed and the passed rows' tokens unchanged by design.
            guard config.finishingPromptsClaimUnderFixedGrid, disarmsSoloStripe,
                let grid = fixedGrid,
                !claimStep, fixedGridFinishingClaimID == nil,
                finishesInSingleCell(rec, grid: grid)
            else { return }
            let midPrefill = running.filter {
                !$0.isDecodeReady && !$0.isPaused && !$0.cancelRequested && $0.numComputedTokens > 0
            }
            guard
                midPrefill.allSatisfy({
                    finishingClaimsPassed[$0.id, default: 0]
                        < Self.maxFinishingClaimsPerPartialPrefill
                })
            else { return }
            fixedGridFinishingClaimID = rec.id
        }
        /// Arms the own-step claim for an ordinary text finishing prompt whose
        /// exact mixed-step chunk was cut by the single-chunk allowance. The
        /// row must finish its prompt with that chunk (or leave only its
        /// final decode-shaped token), and every running mid-prefill row must
        /// still have a pass left.
        func armMixedFinishingClaim(_ rec: CBv2ScheduledRequest, chunk: Int) {
            guard mixedPromptChunkAllowance != nil, !claimStep,
                mixedFinishingClaim == nil, chunk > 0,
                chunk <= rec.remainingTokens,
                rec.remainingTokens - chunk <= 1,
                rec.pendingSamples == 0, rec.generatedTokenCount == 0,
                !rec.isPaused, !rec.cancelRequested,
                rec.request.multimodal == nil, rec.multimodalBlocks.isEmpty,
                rec.prefixReusePlan == nil,
                rec.demandedCheckpointContinuation == nil
            else { return }
            let passed = running.filter {
                $0.id != rec.id && !$0.isDecodeReady && !$0.isPaused
                    && !$0.cancelRequested && $0.numComputedTokens > 0
            }
            guard
                passed.allSatisfy({
                    finishingClaimsPassed[$0.id, default: 0]
                        < Self.maxFinishingClaimsPerPartialPrefill
                })
            else { return }
            mixedFinishingClaim = MixedFinishingClaim(
                id: rec.id, arrivalSeq: rec.arrivalSeq,
                startComputedTokens: rec.numComputedTokens, tokens: chunk)
        }
        // Grid: decode rows are planned first, after only the row holding
        // the claim; the running order is restored after the plan.
        let runningOrder: [ObjectIdentifier: Int]? =
            prefillChunkAlignment == nil
            ? nil
            : Dictionary(
                uniqueKeysWithValues: running.enumerated().map { (ObjectIdentifier($1), $0) })
        if runningOrder != nil {
            let claim = running.filter { $0.id == deferredRunningID }
            let others = running.filter { $0.id != deferredRunningID }
            running = claim + others.filter(\.isDecodeReady) + others.filter { !$0.isDecodeReady }
        }

        // 1. RUNNING first, in order.
        var idx = 0
        while idx < running.count,
            budget > 0 || (fixedGrid != nil && !gridChunkAssigned), !stopScheduling
        {
            let rec = running[idx]
            if rec.isPaused || rec.cancelRequested || rec.remainingTokens <= 0
                || rec.id == deferredAdmittedID
            {
                idx += 1
                continue
            }
            // Captured BEFORE any mutation: the optimistic advance below can
            // flip `isDecodeReady`, and the quota must charge what the row
            // WAS when it was scheduled.
            let isPrefillRow = !rec.isDecodeReady
            // A finishing prompt's own step carries no other prompt row's
            // chunk (an ordinary mixed-step quantum).
            if isPrefillRow, hasDecodeRows, mixedOwnStepClaimID != nil,
                rec.id != mixedOwnStepClaimID
            {
                idx += 1
                continue
            }
            // Past the budget only a grid prompt row may still be visited (its
            // progress guarantee); every other row waits as before.
            if budget <= 0, !isPrefillRow || !gridApplies(to: rec) {
                idx += 1
                continue
            }
            // Cap binds BEFORE any mutation, exactly like the quota skip: a
            // row beyond the cap is left untouched for a later step (FCFS —
            // earlier running rows claimed the slots).
            if isPrefillRow, rec.remainingTokens > 1,
                let cap = config.maxConcurrentPartialPrefills, cap > 0,
                midPrefillAssigned >= cap
            {
                idx += 1
                continue
            }
            if isPrefillRow, rec.id != deferredRunningID, !admitsPromptRow() {
                idx += 1
                continue
            }
            var n = rec.remainingTokens
            var speculated = false
            let gridCell = n > 1 ? prefillGridCell(for: rec) : nil
            if n > 1 {
                n = min(n, prefillChunkCap(for: rec))  // solo stripe raises ONLY its own row
            } else if let planner = speculationPlanner {
                // MTP: 1 known token + k speculative draft slots. Speculation
                // never eats into a smaller budget — fall back to plain decode.
                let k = max(0, CBv2StepProfiler.time("v2.plan.speculation") { planner(rec) })
                if k > 0, 1 + k <= budget {
                    n = 1 + k
                    speculated = true
                } else if k > 0 {
                    speculationFallbacks[rec.id] = .tokenBudget
                }
            }
            n = min(n, budget)
            // A grid cell runs whole: it must fit the budget and the quota
            // (the row with the claim is exempt from the quota). Otherwise it
            // waits, untouched, and may arm the first claim.
            if let gridCell,
                gridCell > budget
                    || (rec.id != deferredRunningID && gridCell > prefillHeadroom())
            {
                armGridClaim(rec)
                idx += 1
                continue
            }
            // Mixed-step prefill quota: a second budget that binds ONLY on
            // prefill rows. Applied BEFORE snapping/reservation so a skipped
            // row leaves nothing behind: no optimistic advance, no capacity
            // reservation, and no `snappedChunkTokens` side effects.
            //
            // The block starvation guard is untouched by the quota. Snapping
            // still runs against the REAL `budget`, so its only 0-return
            // (a chunk starting at a block whose whole span exceeds `budget`)
            // is quota-independent; the shrink-to-block-start branch always
            // returns > 0. A block chunk may therefore extend past the quota
            // — block integrity outranks the quota, and the overshoot is
            // charged below so the rest of the step stays bounded.
            //
            // The row deferred by the starvation guard on the PREVIOUS step
            // is exempt (PR#64 review). Moving it to the front of `running`
            // is worthless on its own: a zero-headroom `continue` fires
            // BEFORE `snappedChunkTokens`, so the row would neither be
            // scheduled nor re-arm `deferredBlockRequestID` — at `cap == 0`
            // it would then be skipped on every step for as long as ANY
            // decode row lives and could hit its progress deadline. Chose
            // exemption over re-arming the marker because (a) re-arming
            // preserves the marker but still never schedules the block while
            // a decoder is alive, so it does not fix the starvation, and
            // (b) exemption is exactly what `admitDeferredBlockRow` already
            // does for the deferred WAITING row and what this property's
            // contract promises ("NOT capped: ... the one-shot deferred
            // multimodal-block row"). It stays one-shot (the marker was
            // consumed above) and its tokens are still charged below.
            if isPrefillRow, prefillCap != nil, rec.id != deferredRunningID {
                let headroom = prefillHeadroom()
                if headroom <= 0 {
                    idx += 1
                    continue
                }
                n = min(n, headroom)
            }
            // Mixed-step single-prompt-chunk quantum: an ordinary text chunk
            // runs whole here or waits untouched for a later step. A row whose
            // chunk does not fit the remaining allowance is never trimmed, so
            // its cut is the one it would get with the whole allowance.
            if isPrefillRow, let allowance = mixedPromptChunkAllowance,
                rec.id != deferredRunningID,
                let cut = mixedSingleChunkPromptCut(rec, proposed: n, gridCell: gridCell)
            {
                if prefillTokensAssigned + cut > allowance {
                    armMixedFinishingClaim(rec, chunk: cut)
                    idx += 1
                    continue
                }
            }
            // Vision requests: never split a multimodal block across chunks
            // (snap to block edges; extend over prefillChunkSize when the
            // chunk starts at a block, bounded by the step budget). 0 ⇒ the
            // block cannot fit this step's remaining budget — skip the row
            // and arm the starvation guard so the NEXT step schedules it
            // first (earlier rows would otherwise starve it indefinitely).
            if isPrefillRow, disarmsSoloStripe,
                let gridded = gridChunk(for: rec, proposed: max(0, n))
            {
                guard gridded > 0 else {
                    idx += 1
                    continue
                }
                n = gridded
            } else {
                if gridCell == nil { n = demandedCheckpointChunk(for: rec, proposed: n) }
                n = rec.snappedChunkTokens(
                    start: rec.numComputedTokens, proposed: n, budget: budget)
                if isPrefillRow, let gridded = gridChunk(for: rec, proposed: max(0, n)) {
                    guard gridded > 0 else {
                        idx += 1
                        continue
                    }
                    n = gridded
                }
            }
            if n <= 0 {
                if deferredBlockRequestID == nil { deferredBlockRequestID = rec.id }
                idx += 1
                continue
            }

            // Reserve KV headroom; preemption is the backstop.
            // A striped solo chunk holds capacity it only wants
            // opportunistically: on reservation failure it shrinks back to
            // the plain chunk size ONCE (like the speculation fallback)
            // before the preemption machinery may run. Text-only by the solo
            // gate, so re-snapping is a no-op and the shrink cannot split a
            // multimodal block.
            var striped =
                soloStripeTokens != nil && n > config.prefillChunkSize
                && rec.prefixReusePlan?.recurrentChunkSize == nil && gridCell == nil
            var reservationTokens = rec.capacityTokensForChunk(
                start: rec.numComputedTokens,
                count: n)
            var reservationBytes =
                rec.prefixReusePlan?.capacityBytesForChunk(
                    start: rec.numComputedTokens,
                    count: n) ?? 0
            var reserved =
                capacity == nil || (reservationTokens == 0 && reservationBytes == 0)
            while !reserved {
                do {
                    let reserveStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
                    try capacity?.reserve(
                        id: rec.id,
                        additionalTokens: reservationTokens,
                        additionalBytes: reservationBytes)
                    if CBv2StepProfiler.enabled {
                        CBv2StepProfiler.record(
                            "v2.plan.reserve", seconds: CFAbsoluteTimeGetCurrent() - reserveStart)
                    }
                    reserved = true
                } catch {
                    if striped {
                        striped = false
                        n = min(n, config.prefillChunkSize)
                        reservationTokens = rec.capacityTokensForChunk(
                            start: rec.numComputedTokens,
                            count: n)
                        reservationBytes =
                            rec.prefixReusePlan?.capacityBytesForChunk(
                                start: rec.numComputedTokens,
                                count: n) ?? 0
                        continue
                    }
                    // Speculative slack must never trigger the preemption
                    // backstop: retry once as plain decode before preempting.
                    if speculated {
                        n = 1
                        speculated = false
                        reservationTokens = rec.capacityTokensForChunk(
                            start: rec.numComputedTokens,
                            count: n)
                        reservationBytes =
                            rec.prefixReusePlan?.capacityBytesForChunk(
                                start: rec.numComputedTokens,
                                count: n) ?? 0
                        speculationFallbacks[rec.id] = .kvHeadroom
                        continue
                    }
                    guard let victim = preemptionVictim() else {
                        stopScheduling = true
                        break
                    }
                    if victim === rec {
                        preempt(
                            victim, assignments: &assignments,
                            assignmentIndex: &assignmentIndex, budget: &budget)
                        preemptions.append(victim.id)
                        stopScheduling = true  // victim == requester ⇒ stop
                        break
                    }
                    if let vIdx = running.firstIndex(where: { $0 === victim }), vIdx < idx {
                        idx -= 1
                    }
                    preempt(
                        victim, assignments: &assignments,
                        assignmentIndex: &assignmentIndex, budget: &budget)
                    preemptions.append(victim.id)
                }
            }
            if !reserved { break }

            rec.numComputedTokens += n  // optimistic advance
            budget -= n
            totalAssignedTokens += n
            if isPrefillRow {
                prefillTokensAssigned += n
                prefillRowsAssigned += 1
            }
            if isPrefillRow, rec.remainingTokens > 1 { midPrefillAssigned += 1 }
            assignmentIndex[rec.id] = assignments.count
            assignments.append((id: rec.id, numTokens: n))
            idx += 1
        }

        // The fixed-grid finishing claim for the head waiter. The mid-prefill
        // row's cell usually spends the whole budget, so the waiting pass below
        // may not run at all; FCFS: only the head waiter may claim.
        if config.finishingPromptsClaimUnderFixedGrid, fixedGrid != nil, preemptions.isEmpty,
            !stopScheduling,
            !admissionHoldActive, let cap = config.maxConcurrentPartialPrefills, cap > 0,
            midPrefillAssigned >= cap,
            let head = waiting.first(where: { !$0.isPaused }), !head.cancelRequested
        {
            armFixedGridFinishingClaim(head)
        }

        // 2. WAITING admission — skipped entirely if anything was preempted
        // or a step-scratch refusal holds admission.
        if preemptions.isEmpty, !stopScheduling, !admissionHoldActive {
            var wIdx = 0
            while budget > 0 || (fixedGrid != nil && !gridChunkAssigned),
                running.count < config.maxConcurrentRequests,
                wIdx < waiting.count
            {
                if hasDecodeRows, mixedOwnStepClaimID != nil { break }
                let rec = waiting[wIdx]
                // Backpressure survives preemption: a paused row demoted
                // back to waiting must NOT be re-admitted while its consumer
                // is still over the high watermark — `resume` clears the
                // flag. Skip it (slot NOT consumed, nothing reserved, no
                // optimistic advance) exactly like the running path skips
                // paused rows; later waiting rows may still admit (PR#62
                // review).
                if rec.isPaused {
                    wIdx += 1
                    continue
                }
                if rec.cancelRequested { break }  // engine cleans at the boundary
                // A preempted request whose in-flight samples are unconfirmed
                // cannot re-prefill yet (its token values are not
                // host-visible). MTP rows may hold up to 1+k pendings; they
                // stay blocked here until the finalize-side correction
                // (recordSampled + discardPendingSamples) zeroes them.
                guard rec.pendingSamples == 0 else { break }
                // Mean-TTFT prefill serialization (opt-in): a full complement
                // of mid-prefill running rows blocks further admission. FCFS:
                // a capped head waiter must not be jumped, so the pass ends.
                // A full complement still admits a text prompt that finishes
                // in this step (`finishingPromptsPassPartialCap`); a waiter
                // that would stay mid-prompt is then passed over below.
                var partialCapFull = false
                if let cap = config.maxConcurrentPartialPrefills, cap > 0 {
                    // cap > 0: nonpositive values are treated as UNLIMITED
                    // (fail-open to the historical interleave) — a cap of 0
                    // would otherwise starve the head waiter forever and
                    // hang accepted requests until their deadline. The slot
                    // counter covers running-pass assignments AND earlier
                    // admissions this plan; a row whose final chunk samples
                    // this step frees its slot for the successor.
                    if midPrefillAssigned >= cap {
                        guard finishingPromptsMayPassPartialCap, rec.request.multimodal == nil
                        else {
                            // Under the fixed grid a one-cell text prompt may
                            // claim the next step's cell instead.
                            armFixedGridFinishingClaim(rec)
                            break
                        }
                        partialCapFull = true
                    }
                }
                // Mixed-step prefill quota. Every admission is prefill work,
                // so an exhausted quota ends the pass (like an exhausted
                // budget): no later waiter could fit either, and stopping
                // here preserves FCFS. Checked BEFORE chunk/snap so a
                // quota-blocked row never arms the block starvation guard.
                let admissionHeadroom = prefillHeadroom()
                guard admissionHeadroom > 0, admitsPromptRow() else { break }
                // Non-armed admissions may not touch the stripe-only budget
                // surplus: they are bounded by what remains of the ORDINARY
                // step limit. The armed row itself (admission-path solo
                // striping) keeps the raised budget.
                let normalHeadroom =
                    soloStripe?.id == rec.id
                    ? budget
                    : max(0, stepTokenLimit - totalAssignedTokens)
                var chunk = min(
                    rec.remainingTokens, prefillChunkCap(for: rec), budget,
                    normalHeadroom, admissionHeadroom)
                // A grid cell is admitted whole or the pass ends, arming the
                // same first claim as a block (FCFS).
                let gridCell = prefillGridCell(for: rec)
                if let gridCell, chunk < gridCell {
                    armGridClaim(rec)
                    break
                }
                // Mixed-step single-prompt-chunk quantum: compare the exact
                // cut the ordinary waiting path would assign (no trim) with
                // the step's remaining prompt allowance. A finishing prompt
                // that would have been admitted beside a prompt chunk instead
                // captures its cut and claims its own step.
                if let allowance = mixedPromptChunkAllowance,
                    let cut = mixedSingleChunkPromptCut(rec, proposed: chunk, gridCell: gridCell),
                    prefillTokensAssigned + cut > allowance
                {
                    if partialCapFull, rec.remainingTokens - cut > 1 {
                        wIdx += 1
                        continue
                    }
                    if rec.remainingTokens - cut <= 1 {
                        armMixedFinishingClaim(rec, chunk: cut)
                    }
                    break
                }
                // Same block snapping as the running path. 0 ⇒ this step's
                // remaining budget cannot cover the request's first block —
                // stop admitting (FCFS: younger waiters must not jump a
                // block-bearing elder).
                if disarmsSoloStripe,
                    let gridded = gridChunk(for: rec, proposed: max(0, chunk))
                {
                    // FCFS: a waiter whose grid chunk does not fit ends the pass.
                    guard gridded > 0 else { break }
                    chunk = gridded
                } else {
                    if gridCell == nil {
                        chunk = demandedCheckpointChunk(for: rec, proposed: chunk)
                    }
                    chunk = rec.snappedChunkTokens(
                        start: rec.numComputedTokens, proposed: chunk, budget: budget)
                    if let gridded = gridChunk(for: rec, proposed: max(0, chunk)) {
                        // FCFS: a waiter whose grid chunk does not fit ends the pass.
                        guard gridded > 0 else { break }
                        chunk = gridded
                    }
                }
                guard chunk > 0 else {
                    // Same starvation guard as the running path: a head-of-
                    // queue block that fits a full budget but not what the
                    // running rows left over gets first claim next step.
                    // Never past a full complement: the deferred row's next
                    // admission skips the partial cap.
                    if !partialCapFull, deferredBlockRequestID == nil {
                        deferredBlockRequestID = rec.id
                    }
                    break
                }
                // Past a full complement only a prompt this chunk finishes is
                // admitted; one that would stay mid-prompt keeps its place.
                if partialCapFull, rec.remainingTokens - chunk > 1 {
                    wIdx += 1
                    continue
                }
                if let capacity {
                    // Mirrors the running path's striped shrink: a stripe the
                    // KV limiter cannot hold falls back to the plain chunk
                    // size once (text-only by the solo gate — no block to
                    // split) before admission gives up for this step.
                    var striped =
                        soloStripeTokens != nil && chunk > config.prefillChunkSize
                        && rec.prefixReusePlan?.recurrentChunkSize == nil && gridCell == nil
                    var reservedAdmission = false
                    while !reservedAdmission {
                        let reservationTokens = rec.capacityTokensForChunk(
                            start: rec.numComputedTokens,
                            count: chunk)
                        let reservationBytes =
                            rec.prefixReusePlan?.capacityBytesForChunk(
                                start: rec.numComputedTokens,
                                count: chunk) ?? 0
                        do {
                            if reservationTokens > 0 || reservationBytes > 0 {
                                try capacity.reserve(
                                    id: rec.id,
                                    additionalTokens: reservationTokens,
                                    additionalBytes: reservationBytes)
                            }
                            reservedAdmission = true
                        } catch {
                            if striped {
                                striped = false
                                chunk = min(chunk, config.prefillChunkSize)
                                continue
                            }
                            break  // no preemption on behalf of WAITING requests
                        }
                    }
                    guard reservedAdmission else { break }
                }
                waiting.remove(at: wIdx)  // wIdx now points at the next record
                rec.status = .running
                rec.numComputedTokens += chunk
                budget -= chunk
                totalAssignedTokens += chunk
                prefillTokensAssigned += chunk
                prefillRowsAssigned += 1
                if rec.remainingTokens > 1 { midPrefillAssigned += 1 }
                assignmentIndex[rec.id] = assignments.count
                assignments.append((id: rec.id, numTokens: chunk))
                running.append(rec)
            }
        }

        if let runningOrder {
            running = running.enumerated().sorted { a, b in
                (runningOrder[ObjectIdentifier(a.element)] ?? .max, a.offset)
                    < (runningOrder[ObjectIdentifier(b.element)] ?? .max, b.offset)
            }.map(\.element)
        }

        if mixedOwnStepClaimID != nil, hasDecodeRows {
            // The finishing prompt's own step replaces a step the paired plan
            // would have spent on the same chunk beside the mid-prefill row:
            // it neither adds nor consumes interleave debt.
        } else if !hasDecodeRows {
            decodeOnlyStepsOwed = 0
        } else if prefillRowsAssigned > 0 {
            decodeOnlyStepsOwed = max(0, config.decodeStepsBetweenPrefillChunks)
        } else if promptWorkHeld {
            decodeOnlyStepsOwed -= 1
        }
        var result = CBv2StepPlan(
            assignments: assignments.filter { $0.numTokens > 0 },
            preemptions: preemptions,
            speculationFallbacks: speculationFallbacks)
        result.decodeOnlyStepsOwedBefore = decodeOnlyStepsOwedBefore
        // Commit continuation only for the final accepted range. A KV
        // fallback or incompatible assigned geometry discards it; a paused
        // or unscheduled plan does not. Rollback restores the prior state.
        for assignment in result.assignments {
            guard let range = demandedCheckpointRanges[assignment.id],
                let rec = record(for: assignment.id)
            else { continue }
            let next = assignment.numTokens == range.count ? range.continuation : nil
            if next != rec.demandedCheckpointContinuation {
                result.demandedCheckpointContinuationUndo[assignment.id] = .init(
                    previous: rec.demandedCheckpointContinuation)
                rec.demandedCheckpointContinuation = next
            }
        }
        // A reservation refusal can replace the requested range with an
        // ordinary plain chunk. Protect only the boundary actually assigned.
        result.demandedShortCheckpointRows = Set(
            result.assignments.compactMap { assignment in
                guard let target = demandedShortCheckpointPositions[assignment.id],
                    record(for: assignment.id)?.numComputedTokens == target
                else { return nil }
                return assignment.id
            })
        return result
    }

    /// Whether `rec` may take a fixed-grid finishing claim: a waiting text
    /// prompt (no media, no prefix reuse, no pending samples) whose whole
    /// remainder lies in ONE cell of the grid, so its partition is the one it
    /// has alone.
    static func claimsWholeCell(_ rec: CBv2ScheduledRequest, grid: Int) -> Bool {
        let end = rec.request.promptTokens.count
        let start = rec.numComputedTokens
        return grid > 0 && rec.request.multimodal == nil && rec.multimodalBlocks.isEmpty
            && rec.prefixReusePlan == nil && rec.pendingSamples == 0
            && start < end && rec.remainingTokens == end - start && start / grid == (end - 1) / grid
    }

    /// Whether a one-cell text prompt keeps its whole remainder uncut under
    /// the company-invariant grid (so a finishing claim preserves the exact
    /// partition it takes alone).
    private func finishesInSingleCell(_ rec: CBv2ScheduledRequest, grid: Int) -> Bool {
        guard Self.claimsWholeCell(rec, grid: grid) else { return false }
        let range = config.demandedCheckpointRange(
            promptTokens: rec.request.promptTokens.count,
            hintTokens: rec.request.prefixCheckpointTargetTokens,
            computedTokens: rec.numComputedTokens, proposed: rec.remainingTokens,
            armedSoloStripeTokens: grid, hasPrefixReuse: false,
            requestAllowsCheckpoint: rec.canScheduleDemandedShortCheckpoint,
            continuation: rec.demandedCheckpointContinuation,
            latestMinimumGainTokens: CBv2SchedulerConfig.demandedBoundaryAlignment)
        return range.count == rec.remainingTokens
    }

    /// The exact cut an ordinary mixed-step prompt row keeps for `proposed`,
    /// or nil when the row is outside the single-prompt-chunk path: media,
    /// prefix/reuse plans, fixed grids, or a demanded checkpoint cut that
    /// changes the proposal all keep the parent path.
    private func mixedSingleChunkPromptCut(
        _ rec: CBv2ScheduledRequest, proposed: Int, gridCell: Int?
    ) -> Int? {
        guard config.mixedStepSinglePromptChunk,
            prefillChunkAlignment == nil, fixedPrefillChunkGrid == nil, !disarmsSoloStripe,
            proposed > 0, rec.numComputedTokens < rec.request.promptTokens.count,
            gridCell == nil,
            rec.request.multimodal == nil, rec.multimodalBlocks.isEmpty,
            rec.prefixReusePlan == nil, rec.demandedCheckpointContinuation == nil,
            rec.pendingSamples == 0, rec.generatedTokenCount == 0
        else { return nil }
        let range = config.demandedCheckpointRange(
            promptTokens: rec.request.promptTokens.count,
            hintTokens: rec.request.prefixCheckpointTargetTokens,
            computedTokens: rec.numComputedTokens, proposed: proposed,
            armedSoloStripeTokens: nil, hasPrefixReuse: false,
            requestAllowsCheckpoint: rec.canScheduleDemandedShortCheckpoint,
            continuation: rec.demandedCheckpointContinuation)
        guard range.count == proposed, range.continuation == nil else { return nil }
        return proposed
    }

    /// Admits a finishing prompt's own captured chunk in this step, from
    /// `waiting` or from `running` (a running finishing prompt deferred behind
    /// another prompt row's chunk). Nil leaves the row and its queue untouched
    /// when it no longer qualifies, the allowance is off, the budget cannot
    /// hold the chunk beside `decodeReserve`, or capacity refuses it.
    private func admitMixedFinishingClaim(
        _ claim: MixedFinishingClaim, decodeReserve: Int, budget: inout Int,
        totalAssignedTokens: inout Int,
        assignments: inout [(id: CBv2RequestID, numTokens: Int)],
        assignmentIndex: inout [CBv2RequestID: Int]
    ) -> CBv2RequestID? {
        let rec: CBv2ScheduledRequest
        let waitingIndex: Int?
        if let wIdx = waiting.firstIndex(where: { $0.id == claim.id }) {
            rec = waiting[wIdx]
            waitingIndex = wIdx
        } else if let row = running.first(where: { $0.id == claim.id }) {
            rec = row
            waitingIndex = nil
        } else {
            return nil
        }
        let chunk = claim.tokens
        guard config.mixedStepSinglePromptChunk,
            !rec.isPaused, !rec.cancelRequested, rec.pendingSamples == 0,
            rec.generatedTokenCount == 0,
            rec.arrivalSeq == claim.arrivalSeq,
            rec.numComputedTokens == claim.startComputedTokens,
            chunk > 0, chunk <= rec.remainingTokens,
            rec.remainingTokens - chunk <= 1,
            waitingIndex == nil || rec.status == .waiting || rec.status == .preempted,
            waitingIndex == nil || running.count < config.maxConcurrentRequests,
            waitingIndex != nil || rec.status == .running,
            chunk + max(0, decodeReserve) <= budget
        else { return nil }
        guard mixedSingleChunkPromptCut(rec, proposed: chunk, gridCell: nil) != nil else {
            return nil
        }
        if let capacity {
            let reservationTokens = rec.capacityTokensForChunk(
                start: rec.numComputedTokens, count: chunk)
            let reservationBytes =
                rec.prefixReusePlan?.capacityBytesForChunk(
                    start: rec.numComputedTokens, count: chunk) ?? 0
            do {
                if reservationTokens > 0 || reservationBytes > 0 {
                    try capacity.reserve(
                        id: rec.id, additionalTokens: reservationTokens,
                        additionalBytes: reservationBytes)
                }
            } catch {
                return nil  // no preemption on behalf of a finishing prompt
            }
        }
        rec.plannedPrefillChunkSize = config.plainPrefillChunkSize(hasBidirectionalBlocks: false)
        if let waitingIndex {
            waiting.remove(at: waitingIndex)
            rec.status = .running
            running.append(rec)
        }
        rec.numComputedTokens += chunk
        budget -= chunk
        totalAssignedTokens += chunk
        assignmentIndex[rec.id] = assignments.count
        assignments.append((id: rec.id, numTokens: chunk))
        return rec.id
    }

    /// Admits the fixed-grid finishing claim's row whole: its remainder, which
    /// lies in one grid cell, in this step. Nil (the row stays waiting) when it
    /// no longer qualifies, does not fit the budget, or capacity refuses it.
    private func admitFixedGridFinishingClaim(
        at wIdx: Int, grid: Int, decodeReserve: Int, budget: inout Int,
        totalAssignedTokens: inout Int,
        assignments: inout [(id: CBv2RequestID, numTokens: Int)],
        assignmentIndex: inout [CBv2RequestID: Int]
    ) -> CBv2RequestID? {
        let rec = waiting[wIdx]
        guard !rec.isPaused, !rec.cancelRequested, running.count < config.maxConcurrentRequests,
            finishesInSingleCell(rec, grid: grid)
        else { return nil }
        let chunk = rec.remainingTokens
        guard chunk + max(0, decodeReserve) <= budget else { return nil }
        if let capacity {
            let reservationTokens = rec.capacityTokensForChunk(
                start: rec.numComputedTokens, count: chunk)
            do {
                if reservationTokens > 0 {
                    try capacity.reserve(
                        id: rec.id, additionalTokens: reservationTokens, additionalBytes: 0)
                }
            } catch {
                return nil  // no preemption on behalf of WAITING requests
            }
        }
        // The chunk size the row records when it runs alone (`prefillChunkCap`
        // for a text row without reuse under the company-invariant grid), so
        // its recurrent checkpoint metadata matches its alone run.
        rec.plannedPrefillChunkSize = max(
            config.plainPrefillChunkSize(hasBidirectionalBlocks: false), grid)
        waiting.remove(at: wIdx)
        rec.status = .running
        rec.numComputedTokens += chunk
        budget -= chunk
        totalAssignedTokens += chunk
        assignmentIndex[rec.id] = assignments.count
        assignments.append((id: rec.id, numTokens: chunk))
        running.append(rec)
        return rec.id
    }

    /// One-off admission of a starved block-bearing WAITING row ahead of the
    /// running pass — the ONLY departure from RUNNING-first, taken at most
    /// once per step for the single deferred row: with the full step budget
    /// available its block is guaranteed to fit (submit validates every
    /// block against a full budget). Same eligibility rules as the regular
    /// admission path; no preemption on its behalf. Returns the admitted id
    /// (so the running pass skips it — one assignment per row per plan), or
    /// nil when the row is not currently admissible.
    private func admitDeferredBlockRow(
        at wIdx: Int, budget: inout Int, totalAssignedTokens: inout Int,
        assignments: inout [(id: CBv2RequestID, numTokens: Int)],
        assignmentIndex: inout [CBv2RequestID: Int]
    ) -> CBv2RequestID? {
        let rec = waiting[wIdx]
        guard !rec.isPaused, !rec.cancelRequested, rec.pendingSamples == 0,
            running.count < config.maxConcurrentRequests
        else { return nil }
        let gridCell = prefillGridCell(for: rec)
        let cap =
            gridCell
            ?? rec.prefixReusePlan?.recurrentChunkSize
            ?? config.plainPrefillChunkSize(hasBidirectionalBlocks: !rec.multimodalBlocks.isEmpty)
        rec.plannedPrefillChunkSize = gridCell != nil ? (prefillChunkAlignment ?? cap) : cap
        var chunk = min(rec.remainingTokens, cap, budget)
        if let gridCell, chunk < gridCell { return nil }
        chunk = rec.snappedChunkTokens(
            start: rec.numComputedTokens, proposed: chunk, budget: budget)
        guard chunk > 0 else { return nil }
        if let capacity {
            let reservationTokens = rec.capacityTokensForChunk(
                start: rec.numComputedTokens,
                count: chunk)
            let reservationBytes =
                rec.prefixReusePlan?.capacityBytesForChunk(
                    start: rec.numComputedTokens,
                    count: chunk) ?? 0
            do {
                if reservationTokens > 0 || reservationBytes > 0 {
                    try capacity.reserve(
                        id: rec.id,
                        additionalTokens: reservationTokens,
                        additionalBytes: reservationBytes)
                }
            } catch {
                return nil  // no preemption on behalf of WAITING requests
            }
        }
        waiting.remove(at: wIdx)
        rec.status = .running
        rec.numComputedTokens += chunk
        budget -= chunk
        totalAssignedTokens += chunk
        assignmentIndex[rec.id] = assignments.count
        assignments.append((id: rec.id, numTokens: chunk))
        running.append(rec)
        return rec.id
    }

    /// Undo the optimistic advance of an UNEXECUTED plan (failure/rejection
    /// path). Requests admitted from waiting by this plan stay in `running`
    /// with zero progress — the next `plan()` reassigns them (vLLM never
    /// un-admits except via preemption). Preemptions are NOT undone.
    /// Speculative 1+k assignments roll back unchanged (full n subtracted
    /// and unreserved — nothing was marked pending yet).
    public func rollback(_ plan: CBv2StepPlan) {
        decodeOnlyStepsOwed = plan.decodeOnlyStepsOwedBefore
        for (id, n) in plan.assignments {
            guard let rec = byID[id] else { continue }
            if let undo = plan.demandedCheckpointContinuationUndo[id] {
                rec.demandedCheckpointContinuation = undo.previous
            }
            let start = max(0, rec.numComputedTokens - n)
            let reservationTokens = rec.capacityTokensForChunk(
                start: start,
                count: n)
            let reservationBytes =
                rec.prefixReusePlan?.capacityBytesForChunk(
                    start: start,
                    count: n) ?? 0
            rec.numComputedTokens = start
            capacity?.unreserve(
                id: id, tokens: reservationTokens, bytes: reservationBytes)
        }
    }

    // MARK: Post-execution accounting (engine → scheduler)

    /// The engine launched a step that will sample one token for each of
    /// `ids` (deferred confirmation — the values are still lazy).
    public func markPendingSamples(ids: [CBv2RequestID]) {
        for id in ids { byID[id]?.pendingSamples += 1 }
    }

    /// Multi-count variant for MTP speculation: the launched step samples
    /// `count` tokens (1 known + k drafts) for each row.
    public func markPendingSamples(counts: [(id: CBv2RequestID, count: Int)]) {
        for (id, count) in counts { byID[id]?.pendingSamples += count }
    }

    /// Finalize-side correction for speculative samples that were rejected
    /// or truncated: drop `count` launched-but-unconfirmed samples without
    /// confirming tokens (the accepted prefix is confirmed via
    /// `recordSampled`, one call per token).
    public func discardPendingSamples(id: CBv2RequestID, count: Int) {
        guard let rec = byID[id] else { return }
        rec.pendingSamples = max(0, rec.pendingSamples - count)
    }

    /// Finalize-side rejection of speculative writes: roll back the
    /// optimistic `numComputedTokens` advance for an executed-but-rejected
    /// suffix and return its reservation (mirrors `rollback(_:)`).
    /// No-op for unknown ids: a request that finished mid-flight already
    /// dropped ALL its reservations via the finish path's `releaseAll`
    /// (`AdmissionV2.unreserve`/`releaseAll` clamp at zero, so even a late
    /// double release could not underflow the ledger). Preempted rows are
    /// safe too: `numComputedTokens` clamps at 0 and unreserving a released
    /// id is a no-op.
    public func rollbackComputed(id: CBv2RequestID, tokens n: Int) {
        guard let rec = byID[id] else { return }
        let start = max(0, rec.numComputedTokens - n)
        let reservationTokens = rec.capacityTokensForChunk(
            start: start,
            count: n)
        let reservationBytes =
            rec.prefixReusePlan?.capacityBytesForChunk(
                start: start,
                count: n) ?? 0
        rec.numComputedTokens = start
        capacity?.unreserve(
            id: id, tokens: reservationTokens, bytes: reservationBytes)
    }

    /// Confirm one sampled token (called at step finalization, one step
    /// late). Valid for running AND preempted records — a preempted request
    /// keeps its generated tokens.
    public func recordSampled(id: CBv2RequestID, token: Int) {
        guard let rec = byID[id] else { return }
        rec.tokens.append(token)
        rec.pendingSamples = max(0, rec.pendingSamples - 1)
    }

    /// Remove a request in any state. Returns the record for usage reporting.
    @discardableResult
    public func finish(id: CBv2RequestID, reason: CBv2FinishReason) -> CBv2ScheduledRequest? {
        if mixedFinishingClaim?.id == id { mixedFinishingClaim = nil }
        guard let rec = byID.removeValue(forKey: id) else { return nil }
        if rec.status == .running { admissionHeld = false }
        running.removeAll { $0 === rec }
        waiting.removeAll { $0 === rec }
        rec.status = .finished(reason)
        return rec
    }

    /// Hold waiting admission until a running request leaves `running`
    /// (see `admissionHeld`). No-op while nothing runs.
    public func holdAdmissionUntilRunningRequestLeaves() {
        admissionHeld = !running.isEmpty
    }

    // MARK: Cancellation & backpressure

    /// Mark a request for cancellation. The engine drops the row at the next
    /// step boundary (O(1)); `plan()` never assigns to a marked row.
    public func requestCancel(_ id: CBv2RequestID) {
        byID[id]?.cancelRequested = true
        if mixedFinishingClaim?.id == id { mixedFinishingClaim = nil }
    }

    /// Backpressure: retain the slot, skip scheduling until resumed.
    public func pause(_ id: CBv2RequestID) {
        byID[id]?.isPaused = true
        if mixedFinishingClaim?.id == id { mixedFinishingClaim = nil }
    }
    public func resume(_ id: CBv2RequestID) { byID[id]?.isPaused = false }

    // MARK: Chained-decode eligibility

    /// The exact row set the next `plan()` would schedule IF it is a pure
    /// rectangular-decode step with unchanged membership — or nil when the
    /// next step cannot chain (mid-prefill rows, joins possible, cancels
    /// pending, everything paused, or budget too small).
    ///
    /// The engine compares this against the in-flight step's sampled rows to
    /// decide whether to build step N+1 on top of step N's lazy tokens
    /// (SGLang-MLX chained overlap; chain breaks on ANY membership change).
    ///
    /// NOTE (MTP): an in-flight MTP row keeps `remainingTokens == 1` by the
    /// plan-time invariant (`numComputedTokens` +1+k, `pendingSamples` +1+k),
    /// so it reads decode-ready here exactly like a plain decode row. That
    /// is intended — the engine guards chaining off MTP steps itself; this
    /// eligibility check stays agnostic.
    public func chainCandidateIDs() -> [CBv2RequestID]? {
        guard !running.isEmpty else { return nil }
        var ids: [CBv2RequestID] = []
        ids.reserveCapacity(running.count)
        for rec in running {
            if rec.cancelRequested { return nil }
            if rec.isPaused { continue }
            guard rec.isDecodeReady else { return nil }
            ids.append(rec.id)
        }
        guard !ids.isEmpty, ids.count <= config.maxBatchedTokensPerStep else { return nil }
        // A join would change membership: if any waiting request could be
        // admitted, the chain must break so the mixed step can run.
        if !waiting.isEmpty, running.count < config.maxConcurrentRequests, !admissionHoldActive {
            return nil
        }
        return ids
    }

    // MARK: Preemption internals

    /// Victim = LOWEST priority; tie → YOUNGEST (largest arrivalSeq).
    private func preemptionVictim() -> CBv2ScheduledRequest? {
        running.min(by: Self.isPreemptedBefore)
    }

    /// Preemption order: `a` is evicted before `b` (lower priority, then
    /// younger). The engine's step-scratch deferral uses the same order.
    static func isPreemptedBefore(_ a: CBv2ScheduledRequest, _ b: CBv2ScheduledRequest) -> Bool {
        if a.request.priority != b.request.priority {
            return a.request.priority < b.request.priority
        }
        return a.arrivalSeq > b.arrivalSeq
    }

    private func preempt(
        _ victim: CBv2ScheduledRequest,
        assignments: inout [(id: CBv2RequestID, numTokens: Int)],
        assignmentIndex: inout [CBv2RequestID: Int],
        budget: inout Int
    ) {
        // Refund an assignment the victim received earlier in this same plan
        // (vLLM scheduler.py:550-567).
        if let aIdx = assignmentIndex.removeValue(forKey: victim.id) {
            budget += assignments[aIdx].numTokens
            assignments[aIdx].numTokens = 0  // filtered out on return
        }
        capacity?.releaseAll(id: victim.id)
        running.removeAll { $0 === victim }
        admissionHeld = false
        // Full restart: keep generated tokens, recompute everything (the
        // prefix cache makes re-prefill cheap once WS-D lands).
        victim.numComputedTokens = 0
        victim.prefixReusePlan = nil
        victim.prefixReplayBoundarySplits = 0
        victim.status = .preempted
        victim.preemptionCount += 1
        insertWaiting(victim, preemptedRequeue: true)
    }

    /// Loop-side capacity backstop: a running request whose first KV
    /// allocation threw `capacityExhausted` is demoted back to waiting
    /// (preempted-style full restart — generated tokens kept, capacity
    /// released, front-of-class requeue) instead of error-finishing, so an
    /// ACCEPTED request waits for room rather than failing when several
    /// same-step admissions race for the last bytes (PR#62 review, paged
    /// admission alignment). Returns false when the id is not running.
    public func requeueOnCapacity(_ id: CBv2RequestID) -> Bool {
        guard let rec = running.first(where: { $0.id == id }) else { return false }
        capacity?.releaseAll(id: rec.id)
        running.removeAll { $0 === rec }
        admissionHeld = false
        rec.numComputedTokens = 0
        rec.prefixReusePlan = nil
        rec.prefixReplayBoundarySplits = 0
        rec.status = .preempted
        rec.preemptionCount += 1
        insertWaiting(rec, preemptedRequeue: true)
        return true
    }

    /// New arrivals: before the first STRICTLY lower priority (FCFS within a
    /// class). Preempted requeues: before the first SAME-or-lower priority
    /// (front of their class — vLLM prepends preempted requests).
    private func insertWaiting(_ rec: CBv2ScheduledRequest, preemptedRequeue: Bool) {
        let priority = rec.request.priority
        let idx: Int
        if preemptedRequeue {
            idx = waiting.firstIndex { $0.request.priority <= priority } ?? waiting.count
        } else {
            idx = waiting.firstIndex { $0.request.priority < priority } ?? waiting.count
        }
        waiting.insert(rec, at: idx)
    }
}
