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
    var prefillSlice: CBv2PrefillLayerSlice?
    /// Admission policy belongs to the request, not its current KV allocation.
    var requiresWholePrefill = false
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
    /// Slot retained, scheduling skipped: until the consumer drains its event
    /// stream, or while a short answer writes first.
    public var isPaused: Bool { isBackpressured || shortAnswersFirst.holdsStill }
    /// The consumer doesn't drain its event stream.
    internal var isBackpressured = false
    internal var shortAnswersFirst = CBv2ShortAnswersFirstState()
    /// Time this prompt has sat out for another engine's (`CBv2PromptRoom`),
    /// and since when it does now.
    internal var roomGivenNanos: UInt64 = 0
    internal var roomSinceNanos: UInt64?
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
    /// The prompt's canonical partition (grid multiples and message
    /// boundaries), set at enqueue; nil while the canonical grid is off.
    internal var canonicalPartition: CBv2CanonicalPartition?
    internal var recurrentChunkWaits = 0
    /// The decode-only steps this long prompt may still pay for
    /// (`takeArrivalOrderFirstTurns`); nil until it first does.
    internal var firstTurnsLeft: Int?
    /// Spent deferrals survive pauses and peer replacement.
    internal var promptFinishState: CBv2PromptFinishState = .fresh
    /// A scratch refusal with two held peers must retry ordinary scheduling
    /// at most once. Never re-arm alignment on those held requests.
    internal var promptFinishScratchVeto = false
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
    /// Changed only by tests.
    public internal(set) var config: CBv2SchedulerConfig
    /// Opt-in fair batch formation policy (`CBv2FairBatchPolicy`). Nil (the
    /// default) runs the parent planning path unchanged.
    public let fairBatchPolicy: CBv2FairBatchPolicy?
    /// Soft KV capacity oracle (AdmissionV2). Optional so pure simulations
    /// can run without any capacity model.
    let capacity: CBv2StepCapacity?
    /// Fair-policy accounting: prompt tokens this policy served each live
    /// mid-prefill row, and bounded-bypass counts of waiting rows.
    var fairPrefillServedTokens: [CBv2RequestID: Int] = [:]
    var fairWaitingBypasses: [CBv2RequestID: Int] = [:]

    /// MTP speculation hook (set by the engine loop): returns the number of
    /// EXTRA speculative draft tokens (k ≥ 0) to plan for a decode-ready
    /// RUNNING row this step, making its assignment 1 + k. Consulted ONLY
    /// when `remainingTokens == 1` — never for paused/cancelled rows,
    /// prefill chunks, or waiting admission. nil ⇒ planning is byte-identical
    /// to plain decode.
    public var speculationPlanner: ((CBv2ScheduledRequest) -> Int)?
    /// Set by the engine before each plan: the one decode-ready row this step
    /// takes, its neighbours waiting untouched (`mtpCopyStep`). nil: all of them.
    var decodeStepOwner: CBv2RequestID?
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
    public internal(set) var running: [CBv2ScheduledRequest] = []
    /// WAITING requests, sorted by (priority desc, arrivalSeq asc); preempted
    /// requests are re-inserted at the FRONT of their priority class.
    public internal(set) var waiting: [CBv2ScheduledRequest] = []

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
    var mixedPrefillLayers = 0
    /// Retry one already-reserved cell alone after a mixed scratch refusal.
    var suspendedScratchRetry: CBv2RequestID?

    /// Admission and execution must use the actual scheduled width, after grid rounding.
    func canSlicePrefill(
        _ row: CBv2ScheduledRequest, start: Int, width: Int, sharing: Bool
    ) -> Bool {
        mixedPrefillLayers > 0 && sharing && !row.requiresWholePrefill
            && row.request.positionState == nil
            && row.request.multimodal == nil
            && CBv2PrefillLayerSlice.exceedsBudget(start: start, width: width)
    }

    /// Set with `fixedPrefillChunkGrid` for models whose prompt partition must
    /// not depend on company (`CBv2ModelCapabilities.prefillPartitionIgnoresCompany`):
    /// no solo stripe arms, and every text prompt row may take a whole grid
    /// chunk (the grid is the stripe a lone request took).
    public var disarmsSoloStripe = false
    var projectsCheckpointGrid = false
    /// Prompt rows whose current fixed-grid chunk is running in layer slices
    /// (Q14 layer-sliced prefill). They take no new prompt work until their
    /// slice finishes; at most `layerSlicedPrefillMaxPendingChunks` prompt
    /// chunks may be in flight at once (1 keeps serialized prompts).
    public var layerSlicedPrefillPending: Set<CBv2RequestID> = []
    public var layerSlicedPrefillMaxPendingChunks = 1
    /// True only when the engine installed a layer-slicing model (Q14 ON).
    /// Sliced prompt chunks already share every step with decode rows, so the
    /// coarse decode-only hold between whole chunks is disabled.
    public var layerSlicedPrefillEnabled = false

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
        (config.finishingPromptsPassPartialCap
            || fairBatchPolicy?.letsFinishingPromptsPassPartialCap == true)
            && fixedPrefillChunkGrid == nil
            && prefillChunkAlignment == nil
    }

    // Disabled even with the partial-cap lane on. Draft width can change the
    // winning waiter and its KV cost, and arrivals can reload the hold forever.
    var finishingPromptsMayPassDecodeHold: Bool { false }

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
    /// A waiting warm-hit short-suffix text prompt that claimed the next step's
    /// prefill turn on a non-fixed-grid engine
    /// (`CBv2SchedulerConfig.warmShortSuffixFinishingClaim`): the next `plan()`
    /// admits it first and whole beside live decode rows only, so a cold
    /// prefill holding `mixedStepPrefillTokenCap` cannot starve it. One at a time.
    private(set) var warmShortSuffixClaimID: CBv2RequestID?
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
    /// Grid slices served per live request under fixed-grid prefill fair share
    /// (`CBv2SchedulerConfig.fixedGridPrefillFairShare`), keyed by arrival
    /// sequence so request-id reuse never inherits a prior row's count.
    /// `rollback(_:)` reverses the count a rolled-back plan advanced.
    private(set) var gridPrefillFairShareServed: [UInt64: Int] = [:]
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
    var decodeOnlyStepsOwed = 0
    /// Work-budget credit carried between plans while decode rows live. Only
    /// read or written when `config.prefillDecodeBudget != nil`.
    private(set) var prefillDecodeCredit = 0
    /// Layer-sliced prefill cost fraction for the budget governor; copied
    /// from `config` at init and set by the engine loop once layer slicing is
    /// known to be active. Read only when the budget is on.
    public var prefillSliceLayers: Int = 0
    public var prefillModelLayerCount: Int = 0
    /// Prompt tokens short requests have read past the oldest long prompt since
    /// its last cell (`CBv2SchedulerConfig.arrivalOrderShortPromptTokens`).
    private(set) var arrivalOrderPassedTokens = 0
    /// Whether a request waits while short answers begin
    /// (`updateShortAnswersFirst`): image jobs write thousands of tokens.
    var isLongJob: (CBv2ScheduledRequest) -> Bool = { $0.request.multimodal != nil }
    /// Waits begun so far.
    var shortAnswersFirstWaits = 0
    private(set) var fairShareState = CBv2FairShareState()
    private var fairTurn: UInt64 = 0

    /// Engine-queue callback invoked by `preempt(_:...)` and
    /// `requeueOnCapacity(_:)` before releasing a victim's capacity
    /// reservation. Return `true` when the caller detached the reservation
    /// (e.g. an in-flight early checkpoint publication still pins the victim's
    /// KV state) so the scheduler does not refund it prematurely.
    var onPreemptWillRelease: ((CBv2RequestID) -> Bool)?

    public init(config: CBv2SchedulerConfig, capacity: CBv2StepCapacity? = nil) {
        var config = config
        if config.schedulerPolicy != .current { config.fairShareDecodePolicy = nil }
        self.config = config
        self.mixedStepPrefillTokenCap = config.mixedStepPrefillTokenCap
        self.capacity = capacity
        self.prefillSliceLayers = config.prefillSliceLayers
        self.prefillModelLayerCount = config.prefillModelLayerCount
        self.fairBatchPolicy = config.fairBatchPolicy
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
        // Message boundaries for text prompts; media prompts keep the grid alone.
        record.canonicalPartition = config.canonicalPartition(
            for: request.multimodal == nil ? request.promptTokens : [])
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
        if config.schedulerPolicy != .current || config.fairShareDecodePolicy != nil {
            fairTurn &+= 1
        }
        return plan(allowFairWaiter: true)
    }

    // Called only after the fair-share and fixed-grid checks, before any assignment.
    private func reserveFairTailTrio(
        budget: Int, ownerDenied: inout Bool
    ) -> [CBv2ScheduledRequest]? {
        guard running.count == 3, waiting.isEmpty, !admissionHeld,
            !config.enablePrefixCache, config.prefillSliceLayers == 0, prefillSliceLayers == 0,
            config.maxConcurrentRequests >= 3, config.maxConcurrentPartialPrefills == 3,
            config.maxBatchedTokensPerStep == 6208, budget == 6208,
            config.maxPrefillRowsPerStep == nil,
            config.demandedShortCheckpointMinimumTokens == nil,
            !config.demandedCheckpointPartitionIncludesLongPrompts,
            config.demandedCaptureBoundaryMinimumTokens == nil,
            config.demandedLatestCheckpointMinimumTokens == nil,
            running.allSatisfy({ row in
                row.status == .running && row.preemptionCount == 0
                    && row.prefillSlice == nil && row.generatedTokenCount == 0
                    && row.request.prefixCheckpointTargetTokens == nil
                    && row.remainingTokens == row.request.promptTokens.count - row.numComputedTokens
            }),
            let indices = CBv2FinalPromptCells.select(
                starts: running.map(\.numComputedTokens),
                ends: running.map { $0.request.promptTokens.count },
                adjacent: config.fairTailProgress)
        else { return nil }
        let selected = indices.map { running[$0] }
        guard let capacity else { return selected }
        if running.contains(where: { $0.fullSequenceCapacityTokens != nil }) {
            guard
                running.allSatisfy({
                    ($0.fullSequenceCapacityTokens ?? 0) >= $0.request.promptTokens.count
                })
            else { return nil }
            return selected
        }
        guard let admission = capacity as? AdmissionV2 else { return nil }
        let rows = running.enumerated().map { index, row in
            let take = indices.contains(index) ? min(2048, row.remainingTokens) : 0
            return (
                id: row.id, start: row.numComputedTokens, now: take, remaining: row.remainingTokens
            )
        }
        switch admission.reserveFairTailCells(rows) {
        case .reserved: return selected
        case .insufficientRoom, .refused: return nil
        case .ownerDenied:
            // Do not issue a second owner transaction or preempt a peer
            // through the ordinary running pass after a process veto.
            ownerDenied = true
            return nil
        }
    }

    private func plan(allowFairWaiter: Bool) -> CBv2StepPlan {
        if let id = suspendedScratchRetry {
            suspendedScratchRetry = nil
            if let row = byID[id], let slice = row.prefillSlice,
                !row.cancelRequested, !row.isPaused
            {
                row.numComputedTokens += slice.width
                var retry = CBv2StepPlan(assignments: [(id, slice.width)], preemptions: [])
                retry.decodeOnlyStepsOwedBefore = decodeOnlyStepsOwed
                decodeOnlyStepsOwed = 0
                return retry
            }
        }
        if !finishingClaimsPassed.isEmpty {
            let midPrefill = Set(running.filter { !$0.isDecodeReady }.map(\.id))
            finishingClaimsPassed = finishingClaimsPassed.filter { midPrefill.contains($0.key) }
        }
        // An armed claim whose row left the queue (admitted the ordinary way,
        // cancelled or finished) no longer holds the claim slot.
        if let claimID = fixedGridFinishingClaimID, !waiting.contains(where: { $0.id == claimID }) {
            fixedGridFinishingClaimID = nil
        }
        if let claimID = warmShortSuffixClaimID, !waiting.contains(where: { $0.id == claimID }) {
            warmShortSuffixClaimID = nil
        }
        // A row that left the running set (preempted, cancelled, finished)
        // cannot still own a layer-sliced chunk.
        if !layerSlicedPrefillPending.isEmpty {
            layerSlicedPrefillPending = layerSlicedPrefillPending.filter { id in
                guard let rec = byID[id] else { return false }
                return rec.status == .running && rec.numComputedTokens > 0
            }
        }
        let slicedPending = layerSlicedPrefillPending
        let slicePendingBlocksPrompt =
            slicedPending.count >= max(1, layerSlicedPrefillMaxPendingChunks)
        if let claim = mixedFinishingClaim {
            let live = (running + waiting).contains {
                $0.id == claim.id && $0.arrivalSeq == claim.arrivalSeq
                    && $0.numComputedTokens == claim.startComputedTokens
                    && !$0.cancelRequested && !$0.isPaused
            }
            if !live { mixedFinishingClaim = nil }
        }
        // Opt-in fair batch formation: reorder running and waiting before the
        // parent planner visits them. Nil policy leaves the arrays untouched.
        var fairBatchUndo: CBv2FairBatchUndo?
        if let fairBatchPolicy {
            fairBatchUndo = prepareFairBatchPlan(policy: fairBatchPolicy)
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
                deferredBlockRequestID == nil,
                warmShortSuffixClaimID == nil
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
            // Canonical grid: exactly the rest of the current cell, whatever
            // the stripe, the company or an adoption. The cap recorded for
            // checkpoint capture is the grid itself.
            if let cell = config.canonicalCellTokens(
                start: rec.numComputedTokens, hasMultimodalBlocks: !rec.multimodalBlocks.isEmpty,
                boundaries: rec.canonicalPartition?.boundaries ?? [])
            {
                rec.plannedPrefillChunkSize = config.canonicalPrefillGridTokens!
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
        var demandedShortCheckpointPositions: [CBv2RequestID: Int] = [:]
        var demandedCheckpointRanges: [CBv2RequestID: CBv2DemandedCheckpointRange] = [:]
        func demandedCheckpointChunk(for rec: CBv2ScheduledRequest, proposed: Int) -> Int {
            if fixedPrefillChunkGrid != nil, rec.multimodalBlocks.isEmpty { return proposed }
            // The canonical grid already ends a range at every boundary.
            if config.canonicalPrefillGridTokens != nil { return proposed }
            let range = config.demandedCheckpointRange(
                promptTokens: rec.request.promptTokens.count,
                hintTokens: rec.request.prefixCheckpointTargetTokens,
                computedTokens: rec.numComputedTokens, proposed: proposed,
                armedSoloStripeTokens: soloStripe?.id == rec.id ? soloStripe?.tokens : nil,
                hasPrefixReuse: rec.prefixReusePlan != nil,
                requestAllowsCheckpoint: rec.canScheduleDemandedShortCheckpoint,
                requestAllowsLatestCheckpoint: rec.canScheduleDemandedLatestCheckpoint,
                continuation: rec.demandedCheckpointContinuation)
            if rec.demandedCheckpointContinuation != nil || range.continuation != nil {
                demandedCheckpointRanges[rec.id] = range
            }
            if range.count < proposed {
                demandedShortCheckpointPositions[rec.id] = rec.numComputedTokens + range.count
            }
            return range.count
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
        var gridChunkAssigned = false
        func gridApplies(to rec: CBv2ScheduledRequest) -> Bool {
            guard fixedGrid != nil, rec.multimodalBlocks.isEmpty else { return false }
            return rec.numComputedTokens < rec.request.promptTokens.count
        }
        func gridChunk(for rec: CBv2ScheduledRequest, proposed: Int) -> Int? {
            guard gridApplies(to: rec), let grid = fixedGrid else { return nil }
            let count = Self.fixedGridCount(
                start: rec.numComputedTokens, end: rec.request.promptTokens.count,
                proposed: proposed, grid: grid, assigned: &gridChunkAssigned)
            if disarmsSoloStripe, let cut = gridCut(rec, proposed: count) {
                demandedShortCheckpointPositions[rec.id] = rec.numComputedTokens + cut
                return cut
            }
            return count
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
        where rec.recurrentChunkWaits >= 3 && rec.pendingSamples == 0 && rec.prefillSlice == nil {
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
        // Opt-in only: snapshot who is schedulable before this plan's optimistic
        // advance flips decode rows out of `isDecodeReady`. With the cap unset
        // this evaluates the guard only; no filter runs OFF.
        let schedulableDecodeRowCount: Int? =
            config.multiDecodeHoldCap != nil && !layerSlicedPrefillEnabled
            ? running.filter { rec in
                !rec.isPaused && !rec.cancelRequested && rec.isDecodeReady
                    && rec.remainingTokens > 0
            }.count
            : nil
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
        var prefillDecodeCreditBefore = 0
        if config.prefillDecodeBudget != nil {
            prefillDecodeCreditBefore = prefillDecodeCredit
            decodeOnlyStepsOwed = 0
        }
        decodeOnlyStepsOwed = decodeOnlyStepsStillOwed()
        let fair =
            config.fairShareDecodePolicy == nil
            ? nil : fairShareRound(allowWaiter: allowFairWaiter)
        let promptWorkHeld = fair == nil && hasDecodeRows && decodeOnlyStepsOwed > 0
        var fairPrice: Int?
        var localLimit = false
        var waiterRefused = false
        // Cost only the actual grid width. A continuation already owns its entire reservation.
        // Slice eligibility is an estimate here. Execution still has the final backend veto.
        func fairAdmits(_ row: CBv2ScheduledRequest, width: Int) -> Bool {
            guard let fair else { return true }
            guard row.id == fair.candidate, fairPrice == nil else { return false }
            let actual = row.prefillSlice?.width ?? width
            let sliced =
                row.prefillSlice != nil
                || canSlicePrefill(
                    row, start: row.numComputedTokens, width: actual, sharing: hasDecodeRows)
            let price = fair.policy.workCostUs(
                cellTokens: actual, sliced: sliced, layersPerSlice: mixedPrefillLayers,
                modelLayerCount: CBv2PrefillLayerSlice.a3bLayerCount)
            guard fair.allows(cost: price) else { return false }
            fairPrice = price
            return true
        }
        // Prefill/decode policy (all switches default OFF). Every new snapshot,
        // allocation and arithmetic below is reached only from an ON branch;
        // with every switch OFF the parent plan is unchanged.
        let policyDecodePriority = config.decodePriorityEnabled
        let policyBudgetActive = config.prefillDecodeBudget != nil
        let policyDecodeSnapshotNeeded = policyDecodePriority || policyBudgetActive
        let policyDecodeRows: [CBv2ScheduledRequest]? =
            policyDecodeSnapshotNeeded
            ? running.filter { rec in
                !rec.isPaused && !rec.cancelRequested && rec.isDecodeReady
                    && rec.remainingTokens > 0
            }
            : nil
        let policyDecodeRowCount = policyDecodeRows?.count ?? 0
        let policyDecodeRowsLive = policyDecodeRowCount > 0
        var policyDecodeDepth = 0
        if policyDecodeRowsLive {
            if let ceiling = speculationDepthCeiling {
                policyDecodeDepth = max(0, ceiling(policyDecodeRowCount))
            } else {
                policyDecodeDepth = max(0, speculationDraftTokenUpperBound ?? 0)
            }
        }
        let policyDecodeReserveTokens: Int =
            policyDecodePriority && policyDecodeRowsLive
            ? policyDecodeRows!.reduce(0) { sum, rec in
                let width = min(rec.remainingTokens, 1 + policyDecodeDepth)
                return CBv2PrefillDecodeBudget.clampedAdd(sum, max(0, width))
            }
            : 0
        var policyDecodeTokensAssigned = 0
        var policyInputs: CBv2PrefillDecodeBudget.Inputs? = nil
        if let budgetUnits = config.prefillDecodeBudget {
            let policyMaxCellTokens = max(config.prefillChunkSize, fixedPrefillChunkGrid ?? 0)
            let verifyRows =
                policyDecodeRows?.reduce(0) { sum, rec in
                    let width = min(rec.remainingTokens, 1 + policyDecodeDepth)
                    return CBv2PrefillDecodeBudget.clampedAdd(sum, max(0, width))
                } ?? 0
            let inputs = CBv2PrefillDecodeBudget.Inputs(
                decodeVerifyRows: verifyRows,
                fixedCost: config.decodeFixedCost,
                rowCost: config.decodeRowCost,
                tokenCost: config.prefillTokenCost,
                budget: budgetUnits,
                layersPerSlice: prefillSliceLayers,
                layerCount: prefillModelLayerCount)
            policyInputs = inputs
            prefillDecodeCredit =
                policyDecodeRowsLive
                ? CBv2PrefillDecodeBudget.accrue(
                    credit: prefillDecodeCredit, inputs: inputs,
                    maxCellTokens: policyMaxCellTokens)
                : 0
        }
        var prefillRowsAssigned = 0
        func admitsPromptRow() -> Bool {
            !promptWorkHeld && promptRowFitsLimits()
        }
        func promptRowFitsLimits() -> Bool {
            guard !slicePendingBlocksPrompt else { return false }
            if !hasDecodeRows || config.prefillDecodeMaxRows == nil {
                guard let cap = config.maxPrefillRowsPerStep, cap > 0 else { return true }
                return prefillRowsAssigned < cap
            }
            let configuredCap = config.maxPrefillRowsPerStep.flatMap { $0 > 0 ? $0 : nil }
            let decodeCap = config.prefillDecodeMaxRows.flatMap { $0 > 0 ? $0 : nil }
            let cap: Int?
            if let configuredCap, let decodeCap {
                cap = min(configuredCap, decodeCap)
            } else {
                cap = configuredCap ?? decodeCap
            }
            guard let cap else { return true }
            return prefillRowsAssigned < cap
        }

        // Fixed-grid prefill fair share (opt-in, see
        // `CBv2SchedulerConfig.fixedGridPrefillFairShare`). Rotates the step's
        // prompt grid slice among live plain-text prompt rows by fewest
        // slices served; each row still takes its own grid cell. Off: nothing
        // below changes any plan or state.
        if config.fixedGridPrefillFairShare {
            let live = Set((running + waiting).map(\.arrivalSeq))
            gridPrefillFairShareServed = gridPrefillFairShareServed.filter {
                live.contains($0.key)
            }
        }
        let fairShareOwner: (rec: CBv2ScheduledRequest, waiting: Bool)? = {
            guard let grid = fixedGrid, grid > 0,
                config.schedulerPolicy != .current, disarmsSoloStripe,
                !layerSlicedPrefillEnabled, slicedPending.isEmpty, !slicePendingBlocksPrompt,
                !running.contains(where: { $0.prefillSlice != nil }),
                warmShortSuffixClaimID == nil, !stopScheduling,
                prefillChunkAlignment == nil,
                stepTokenLimit > 0, grid <= stepTokenLimit,
                grid == stepTokenLimit || (config.maxConcurrentPartialPrefills ?? 0) >= 3,
                !config.finishingPromptsClaimUnderFixedGrid
                    || (config.maxConcurrentPartialPrefills ?? 0) >= 3,
                deferredBlockRequestID == nil, fixedGridFinishingClaimID == nil,
                !admissionHoldActive, decodeOnlyStepsOwed == 0,
                !promptWorkHeld,
                (prefillCap ?? 1) > 0,
                config.maxConcurrentRequests > 0,
                !(running + waiting).contains(where: \.cancelRequested)
            else { return nil }
            func isActivePromptRow(_ rec: CBv2ScheduledRequest) -> Bool {
                !rec.isPaused && !rec.isDecodeReady && rec.remainingTokens > 1
                    && rec.numComputedTokens < rec.request.promptTokens.count
            }
            func eligible(_ rec: CBv2ScheduledRequest) -> Bool {
                rec.request.multimodal == nil && rec.multimodalBlocks.isEmpty
                    && rec.prefixReusePlan == nil
                    && rec.demandedCheckpointContinuation == nil
                    && rec.request.prefixCheckpointTargetTokens == nil
                    && !rec.canScheduleDemandedShortCheckpoint
                    && rec.pendingSamples == 0 && rec.generatedTokenCount == 0
                    && rec.preemptionCount == 0
            }
            var candidates: [(rec: CBv2ScheduledRequest, waiting: Bool)] = []
            for rec in running where isActivePromptRow(rec) {
                guard eligible(rec) else { return nil }
                candidates.append((rec, false))
            }
            // Admission order is already bounded by the fair-batch bypass
            // counter. Only consider the first active waiter in that arm.
            for rec in waiting where isActivePromptRow(rec) {
                guard eligible(rec) else { return nil }
                candidates.append((rec, true))
                if config.schedulerPolicy == .fairbatch { break }
            }
            guard let first = candidates.first,
                candidates.allSatisfy({ $0.rec.request.priority == first.rec.request.priority })
            else { return nil }
            // Preserve a full pure-prefill burst for mixed and fair batch
            // when every live prompt fits one whole cell in this step.
            // Grid deliberately takes one cell even with a wider budget.
            if config.schedulerPolicy != .grid, !hasDecodeRows,
                running.count + waiting.count <= stepTokenLimit / grid,
                running.count + waiting.count <= (config.maxConcurrentPartialPrefills ?? Int.max),
                running.count + waiting.count <= (config.maxPrefillRowsPerStep ?? Int.max)
            {
                return nil
            }
            // Rotate cold rows before the running pass can monopolize it.
            // Mixed uses progress, grid counts turns, fair batch counts tokens.
            func service(_ rec: CBv2ScheduledRequest) -> Int {
                switch config.schedulerPolicy {
                case .grid: return gridPrefillFairShareServed[rec.arrivalSeq] ?? 0
                case .fairbatch: return fairPrefillServedTokens[rec.id] ?? 0
                case .mixed, .current: return rec.numComputedTokens
                }
            }
            candidates.sort {
                let lhs = service($0.rec)
                let rhs = service($1.rec)
                if lhs != rhs { return lhs < rhs }
                if config.schedulerPolicy == .fairbatch { return false }
                return $0.rec.arrivalSeq < $1.rec.arrivalSeq
            }
            for candidate in candidates {
                if !candidate.waiting { return candidate }
                guard running.count < config.maxConcurrentRequests else { continue }
                let rec = candidate.rec
                let start = rec.numComputedTokens
                let promptEnd = rec.request.promptTokens.count
                let cell = min(promptEnd - start, grid - start % grid)
                guard cell > 0 else { continue }
                let tokens = rec.capacityTokensForChunk(start: start, count: cell)
                if let capacity, !capacity.hasHeadroom(additionalTokens: tokens) {
                    continue
                }
                return candidate
            }
            return nil
        }()
        let fairShareOwnerID = fairShareOwner?.rec.id
        let fairShareOwnerIsWaiting = fairShareOwner?.waiting ?? false
        var fairShareWaitingOrder: [CBv2RequestID]? = nil

        // Which prompts this plan may read when a long one competes
        // (`arrivalOrderShortPromptTokens`). Nil leaves every pass unchanged.
        let arrivalOrder = arrivalOrderTurn()

        // 0. Starved block-sized chunk from the previous step: first claim on
        // this step's full budget (see `deferredBlockRequestID`). One-shot —
        // re-armed below if the row starves again.
        var deferredAdmittedID: CBv2RequestID? = nil
        var deferredRunningID: CBv2RequestID? = nil
        if !slicePendingBlocksPrompt, let deferredID = deferredBlockRequestID {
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
        func finishingClaimReserve(for row: CBv2ScheduledRequest) -> Int? {
            if policyDecodeRowsLive, var priced = policyInputs {
                priced.promptTokens = row.remainingTokens
                guard prefillDecodeCredit >= CBv2PrefillDecodeBudget.promptWorkCost(priced)
                else { return nil }
            }
            let decodeReserve = running.filter {
                $0.isDecodeReady && !$0.isPaused && !$0.cancelRequested
                    && $0.remainingTokens > 0
            }.count
            return max(decodeReserve, policyDecodeReserveTokens)
        }

        // 0b. A one-cell text prompt's claim under the fixed grid
        // (`finishingPromptsClaimUnderFixedGrid`): admitted first and whole, so
        // it finishes its prompt in this step. It takes the step's grid cell,
        // so the mid-prefill row's next cell waits one step. Charged and exempt
        // like the deferred block row below. Kept armed through a decode-only
        // hold or another claim this step; dropped if the row left the queue.
        if let claimID = fixedGridFinishingClaimID, deferredAdmittedID == nil,
            deferredRunningID == nil, !admissionHoldActive, admitsPromptRow()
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
                if let claimReserve = finishingClaimReserve(for: waiting[wIdx]),
                    let admitted = admitFixedGridFinishingClaim(
                        at: wIdx, grid: grid, decodeReserve: claimReserve, budget: &budget,
                        totalAssignedTokens: &totalAssignedTokens,
                        assignments: &assignments, assignmentIndex: &assignmentIndex)
                {
                    deferredAdmittedID = admitted
                    gridChunkAssigned = true
                    for row in passed { finishingClaimsPassed[row.id, default: 0] += 1 }
                }
            }
        }
        // 0c. A warm-hit short-suffix prompt's claim on a non-fixed-grid engine
        // (`warmShortSuffixFinishingClaim`): admitted first and whole beside
        // live decode rows only, so a running cold prefill consuming
        // `mixedStepPrefillTokenCap` cannot starve warm-hit suffixes.
        var warmClaimDisplacedPrefill = false
        if let claimID = warmShortSuffixClaimID, deferredAdmittedID == nil,
            deferredRunningID == nil, fixedGrid == nil, prefillChunkAlignment == nil,
            !admissionHoldActive, admitsPromptRow()
        {
            warmShortSuffixClaimID = nil
            if let wIdx = waiting.firstIndex(where: { $0.id == claimID }) {
                let passed = running.filter {
                    !$0.isDecodeReady && !$0.isPaused && !$0.cancelRequested
                        && $0.numComputedTokens > 0
                }
                if let claimReserve = finishingClaimReserve(for: waiting[wIdx]),
                    let admitted = admitWarmShortSuffixClaim(
                        at: wIdx, decodeReserve: claimReserve, prefillCap: prefillCap,
                        stepTokenLimit: stepTokenLimit, budget: &budget,
                        totalAssignedTokens: &totalAssignedTokens,
                        assignments: &assignments, assignmentIndex: &assignmentIndex)
                {
                    deferredAdmittedID = admitted
                    warmClaimDisplacedPrefill = true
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
        func mixedDecodeReserve(_ count: Int) -> Int? {
            guard count > 0, speculationPlanner != nil else { return count }
            guard let upper = speculationDraftTokenUpperBound,
                max(0, upper) < stepTokenLimit / count
            else { return nil }
            return count * (1 + max(0, upper))
        }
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
            guard decodeRows > 0, let decodeWorst = mixedDecodeReserve(decodeRows),
                decodeWorst <= stepTokenLimit, runnerChunk <= stepTokenLimit - decodeWorst
            else { return nil }
            guard let head = waiting.first(where: { !$0.isPaused }) else { return nil }
            guard !head.cancelRequested, head.pendingSamples == 0,
                head.request.multimodal == nil,
                head.remainingTokens <= plain,
                head.remainingTokens <= stepTokenLimit - decodeWorst - runnerChunk,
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
        if let claim = mixedFinishingClaim, hasDecodeRows, !slicePendingBlocksPrompt,
            !stopScheduling, preemptions.isEmpty, config.prefillDecodeBudget == nil,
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
            let decodeReserve = mixedDecodeReserve(decodeRows)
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
            if policyDecodeRowsLive, let inputs = policyInputs {
                var priced = inputs
                priced.promptTokens = assignments[aIdx].numTokens
                prefillDecodeCredit = max(
                    0, prefillDecodeCredit - CBv2PrefillDecodeBudget.promptWorkCost(priced))
            }
        }

        // A claim step arms no further claim, so claim steps never follow
        // each other (see `prefillChunkAlignment`).
        let claimStep = deferredRunningID != nil || deferredAdmittedID != nil
        func armGridClaim(_ rec: CBv2ScheduledRequest) {
            if !claimStep, deferredBlockRequestID == nil { deferredBlockRequestID = rec.id }
        }
        /// The fixed-grid finishing claim (`finishingPromptsClaimUnderFixedGrid`
        /// or `warmShortSuffixFinishingClaim` for warm-hit short suffixes): a
        /// text prompt whose whole remainder lies in one grid cell, while every
        /// mid-prefill row has room for one more pass.
        func armFixedGridFinishingClaim(_ rec: CBv2ScheduledRequest) {
            // Company-invariant grid only (`disarmsSoloStripe`, EngineV2): there
            // a cell's arithmetic depends on its own cuts alone, which is what
            // leaves the claimed and the passed rows' tokens unchanged by design.
            guard disarmsSoloStripe, let grid = fixedGrid, arrivalOrder == nil,
                config.finishingPromptsClaimUnderFixedGrid
                    || claimsWarmShortSuffixOnFixedGrid(rec, grid: grid),
                !claimStep, fixedGridFinishingClaimID == nil, Self.claimsWholeCell(rec, grid: grid),
                gridCut(rec, proposed: rec.remainingTokens) == nil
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
        /// Scan `waiting` (starting at `startIndex`) past cold/paused waiters
        /// for the first warm-hit short-suffix candidate under the fixed grid.
        func armWarmShortSuffixFixedGridClaim(from startIndex: Int = 0) {
            guard config.warmShortSuffixFinishingClaim, disarmsSoloStripe,
                let grid = fixedGrid, !claimStep, fixedGridFinishingClaimID == nil
            else { return }
            for idx in startIndex ..< waiting.count {
                let candidate = waiting[idx]
                if candidate.isPaused || candidate.cancelRequested { continue }
                if claimsWarmShortSuffixOnFixedGrid(candidate, grid: grid) {
                    armFixedGridFinishingClaim(candidate)
                    return
                }
            }
        }
        /// Scan `waiting` past cold/paused waiters for the first warm-hit
        /// short-suffix candidate on a non-fixed-grid engine when a live
        /// mid-prefill row still has pass headroom.
        func armWarmShortSuffixClaimIfNeeded() {
            guard config.warmShortSuffixFinishingClaim, fixedGrid == nil,
                prefillChunkAlignment == nil, !claimStep, warmShortSuffixClaimID == nil,
                deferredBlockRequestID == nil, !warmClaimDisplacedPrefill
            else { return }
            let midPrefill = running.filter {
                !$0.isDecodeReady && !$0.isPaused && !$0.cancelRequested && $0.numComputedTokens > 0
            }
            guard !midPrefill.isEmpty,
                midPrefill.allSatisfy({
                    finishingClaimsPassed[$0.id, default: 0]
                        < Self.maxFinishingClaimsPerPartialPrefill
                })
            else { return }
            for candidate in waiting {
                if candidate.isPaused || candidate.cancelRequested { continue }
                if claimsWarmShortSuffix(
                    candidate, prefillCap: prefillCap, stepTokenLimit: stepTokenLimit)
                {
                    warmShortSuffixClaimID = candidate.id
                    return
                }
            }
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
        if let owner = fairShareOwner {
            if owner.waiting {
                fairShareWaitingOrder = waiting.map(\.id)
                if let wIdx = waiting.firstIndex(where: { $0.id == owner.rec.id }) {
                    let rec = waiting.remove(at: wIdx)
                    waiting.insert(rec, at: 0)
                }
            } else if let firstPrompt = running.firstIndex(where: { rec in
                !rec.isDecodeReady && !rec.isPaused && !rec.cancelRequested
                    && rec.remainingTokens > 0
                    && rec.numComputedTokens < rec.request.promptTokens.count
            }), let ownerIdx = running.firstIndex(where: { $0.id == owner.rec.id }),
                ownerIdx != firstPrompt
            {
                running.insert(running.remove(at: ownerIdx), at: firstPrompt)
            }
        }
        // Grid: decode rows are planned first, after only the row holding
        // the claim; the running order is restored after the plan.
        let runningOrder: [ObjectIdentifier: Int]? =
            prefillChunkAlignment == nil && !policyDecodePriority && fair == nil
            ? nil
            : Dictionary(
                uniqueKeysWithValues: running.enumerated().map { (ObjectIdentifier($1), $0) })
        if let fair {
            running.sort(by: fair.decodeFirst)
        } else if runningOrder != nil {
            let claim = running.filter { $0.id == deferredRunningID }
            let others = running.filter { $0.id != deferredRunningID }
            running = claim + others.filter(\.isDecodeReady) + others.filter { !$0.isDecodeReady }
        }

        // 1. RUNNING first, in order.
        var idx = 0
        var coldService: [UInt64]?
        var tailOwnerDenied = false
        if config.joinFairShareTails, let fair, fair.decoders.isEmpty,
            !hasDecodeRows, fixedGrid == 2048, admitsPromptRow(), !stopScheduling,
            assignments.isEmpty, preemptions.isEmpty, !gridChunkAssigned,
            deferredRunningID == nil, deferredAdmittedID == nil,
            let selected = reserveFairTailTrio(budget: budget, ownerDenied: &tailOwnerDenied)
        {
            // The full charge succeeded. Retain the common plan and rollback path.
            coldService = selected.map(\.arrivalSeq)
            for row in selected {
                let n = min(row.remainingTokens, 2048)
                _ = prefillChunkCap(for: row)
                row.numComputedTokens += n
                budget -= n
                totalAssignedTokens += n
                prefillTokensAssigned += n
                prefillRowsAssigned += 1
                if row.remainingTokens > 1 { midPrefillAssigned += 1 }
                assignmentIndex[row.id] = assignments.count
                assignments.append((id: row.id, numTokens: n))
            }
            gridChunkAssigned = true
            idx = running.count
        }
        if tailOwnerDenied { stopScheduling = true }
        runningPass: while idx < running.count,
            budget > 0 || (fixedGrid != nil && !gridChunkAssigned), !stopScheduling
        {
            let rec = running[idx]
            if rec.isPaused || rec.cancelRequested || rec.remainingTokens <= 0
                || rec.id == deferredAdmittedID || slicedPending.contains(rec.id)
            {
                idx += 1
                continue
            }
            // Captured BEFORE any mutation: the optimistic advance below can
            // flip `isDecodeReady`, and the quota must charge what the row
            // WAS when it was scheduled.
            let isPrefillRow = !rec.isDecodeReady
            if !isPrefillRow, let owner = decodeStepOwner, rec.id != owner {
                idx += 1
                continue
            }
            if isPrefillRow,
                (fair != nil && rec.id != fair?.candidate)
                    || (mixedOwnStepClaimID != nil && rec.id != mixedOwnStepClaimID)
                    || (fairShareOwnerID != nil && rec.id != fairShareOwnerID)
            {
                idx += 1
                continue
            }
            if isPrefillRow, let arrivalOrder, rec.id != deferredRunningID,
                !arrivalOrder.reads(rec)
            {
                idx += 1
                continue
            }
            // Only a fixed-grid row can claim progress past the budget.
            if budget <= 0, !isPrefillRow || !gridApplies(to: rec) {
                idx += 1
                continue
            }
            // A warm-hit finishing claim took this step's prefill turn; live
            // decode rows still run, while running mid-prefill rows wait one step.
            if isPrefillRow, warmClaimDisplacedPrefill {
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
                    || (policyDecodePriority && rec.id != deferredRunningID
                        && gridCell
                            > max(
                                0,
                                budget
                                    - max(
                                        0,
                                        policyDecodeReserveTokens
                                            - policyDecodeTokensAssigned)))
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
            if isPrefillRow, policyDecodePriority, rec.id != deferredRunningID {
                let headroom = max(
                    0,
                    budget
                        - max(
                            0,
                            policyDecodeReserveTokens - policyDecodeTokensAssigned))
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
            if gridCell == nil { n = demandedCheckpointChunk(for: rec, proposed: n) }
            n = rec.snappedChunkTokens(start: rec.numComputedTokens, proposed: n, budget: budget)
            if isPrefillRow, let gridded = gridChunk(for: rec, proposed: max(0, n)) {
                guard gridded > 0 else {
                    idx += 1
                    continue
                }
                n = gridded
            }
            if n <= 0 {
                if deferredBlockRequestID == nil { deferredBlockRequestID = rec.id }
                idx += 1
                continue
            }
            // Canonical grid: never split a cell. A row the budget or quota
            // would cut short waits for a step that holds its whole cell.
            if isPrefillRow,
                let cell = config.canonicalCellTokens(
                    start: rec.numComputedTokens,
                    hasMultimodalBlocks: !rec.multimodalBlocks.isEmpty,
                    boundaries: rec.canonicalPartition?.boundaries ?? []),
                n < min(rec.remainingTokens, cell)
            {
                idx += 1
                continue
            }
            var policyChargedCost = 0
            if isPrefillRow, policyDecodeRowsLive, let inputs = policyInputs {
                var priced = inputs
                priced.promptTokens = n
                let cost = CBv2PrefillDecodeBudget.promptWorkCost(priced)
                if rec.id != deferredRunningID, prefillDecodeCredit < cost {
                    idx += 1
                    continue
                }
                policyChargedCost = cost
            }

            if isPrefillRow, fair != nil, !fairAdmits(rec, width: n) {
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
            // A suspended cell already owns its entire reservation.
            if let slice = rec.prefillSlice { n = slice.width }
            var reserved =
                rec.prefillSlice != nil || capacity == nil
                || (reservationTokens == 0 && reservationBytes == 0)
            while !reserved {
                do {
                    let reserveStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
                    try capacity?.reserve(
                        id: rec.id,
                        additionalTokens: reservationTokens,
                        additionalBytes: reservationBytes)
                    if CBv2StepProfiler.enabled {
                        CBv2StepProfiler.record(
                            "v2.plan.reserve", seconds: lmWallTimeNow() - reserveStart)
                    }
                    reserved = true
                } catch {
                    // Recovery can spend spare capacity, never evict another row.
                    if !allowFairWaiter {
                        stopScheduling = true
                        break
                    }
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
                        // The requester left at idx. Let an already-paid cell
                        // behind it advance instead of returning an empty plan.
                        if running.dropFirst(idx).contains(where: { $0.prefillSlice != nil }) {
                            continue runningPass
                        }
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
                if policyChargedCost > 0 {
                    prefillDecodeCredit = max(0, prefillDecodeCredit - policyChargedCost)
                }
            } else if policyDecodePriority {
                policyDecodeTokensAssigned += n
            }
            if isPrefillRow, rec.remainingTokens > 1 { midPrefillAssigned += 1 }
            assignmentIndex[rec.id] = assignments.count
            assignments.append((id: rec.id, numTokens: n))
            idx += 1
        }

        // The fixed-grid finishing claim for the head waiter (when
        // `finishingPromptsClaimUnderFixedGrid` is on) and/or a warm-hit
        // short-suffix waiter scanned past cold waiters (when
        // `warmShortSuffixFinishingClaim` is on). The mid-prefill row's cell
        // usually spends the whole budget, so the waiting pass below may not
        // run at all.
        if config.finishingPromptsClaimUnderFixedGrid || config.warmShortSuffixFinishingClaim,
            fixedGrid != nil, preemptions.isEmpty, !stopScheduling, !slicePendingBlocksPrompt,
            !admissionHoldActive, let cap = config.maxConcurrentPartialPrefills, cap > 0,
            midPrefillAssigned >= cap
        {
            if config.finishingPromptsClaimUnderFixedGrid,
                let head = waiting.first(where: { !$0.isPaused }), !head.cancelRequested
            {
                armFixedGridFinishingClaim(head)
            }
            if fixedGridFinishingClaimID == nil, config.warmShortSuffixFinishingClaim {
                armWarmShortSuffixFixedGridClaim()
            }
        }

        // 2. WAITING admission — skipped entirely if anything was preempted,
        // a step-scratch refusal holds admission, or a warm-hit finishing
        // claim took this step's prefill turn.
        if preemptions.isEmpty, !stopScheduling, !admissionHoldActive, !warmClaimDisplacedPrefill {
            let arrivalOrderQueue = arrivalOrder.flatMap { bringArrivalOrderLongForward($0) }
            defer { if let arrivalOrderQueue { restoreWaitingOrder(arrivalOrderQueue) } }
            var arrivalOrderPassing = false
            var wIdx = 0
            while budget > 0 || (fixedGrid != nil && !gridChunkAssigned),
                running.count < config.maxConcurrentRequests,
                wIdx < waiting.count
            {
                if hasDecodeRows, mixedOwnStepClaimID != nil { break }
                if let owner = fairShareOwnerID, waiting[wIdx].id != owner { break }
                let rec = waiting[wIdx]
                if let fair, rec.id != fair.candidate { break }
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
                if let arrivalOrder {
                    guard arrivalOrder.reads(rec) else {
                        arrivalOrderPassing = true
                        wIdx += 1
                        continue
                    }
                    guard arrivalOrderHasSlot(passing: arrivalOrderPassing) else { break }
                }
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
                            // Under the fixed grid a one-cell text prompt (or
                            // a warm-hit short-suffix waiter further down the
                            // queue) may claim the next step's cell instead.
                            armFixedGridFinishingClaim(rec)
                            if fixedGridFinishingClaimID == nil {
                                armWarmShortSuffixFixedGridClaim(from: wIdx)
                            }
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
                guard admissionHeadroom > 0, promptRowFitsLimits() else { break }
                let heldFinishingOnly: Bool
                if promptWorkHeld {
                    guard finishingPromptsMayPassDecodeHold else { break }
                    if rec.request.multimodal != nil {
                        wIdx += 1
                        continue
                    }
                    heldFinishingOnly = true
                } else {
                    heldFinishingOnly = false
                }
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
                if policyDecodePriority {
                    let policyPromptReserveHeadroom = max(
                        0,
                        budget
                            - max(
                                0,
                                policyDecodeReserveTokens - policyDecodeTokensAssigned))
                    chunk = min(chunk, policyPromptReserveHeadroom)
                }
                // A grid cell is admitted whole or the pass ends, arming the
                // same first claim as a block (FCFS).
                let gridCell = prefillGridCell(for: rec)
                if let gridCell, chunk < gridCell {
                    if !partialCapFull, !heldFinishingOnly {
                        armGridClaim(rec)
                    }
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
                if gridCell == nil { chunk = demandedCheckpointChunk(for: rec, proposed: chunk) }
                chunk = rec.snappedChunkTokens(
                    start: rec.numComputedTokens, proposed: chunk, budget: budget)
                if let gridded = gridChunk(for: rec, proposed: max(0, chunk)) {
                    // FCFS: a waiter whose grid chunk does not fit ends the pass.
                    guard gridded > 0 else { break }
                    chunk = gridded
                }
                guard chunk > 0 else {
                    // Same starvation guard as the running path: a head-of-
                    // queue block that fits a full budget but not what the
                    // running rows left over gets first claim next step.
                    // Never past a full complement or during a decode hold:
                    // the deferred row's next admission skips those gates.
                    if !partialCapFull, !heldFinishingOnly, deferredBlockRequestID == nil {
                        deferredBlockRequestID = rec.id
                    }
                    break
                }
                // Canonical grid: admit only with a whole first cell (FCFS).
                if let cell = config.canonicalCellTokens(
                    start: rec.numComputedTokens,
                    hasMultimodalBlocks: !rec.multimodalBlocks.isEmpty,
                    boundaries: rec.canonicalPartition?.boundaries ?? []),
                    chunk < min(rec.remainingTokens, cell)
                {
                    break
                    idx += 1
                    continue
                }
                if fair != nil, !fairAdmits(rec, width: chunk) { break }
                // During a decode-only interleave hold only a single-chunk
                // finishing waiter is exempt; multi-chunk waiters stay queued.
                if heldFinishingOnly, rec.remainingTokens - chunk > 0 {
                    wIdx += 1
                    continue
                }
                // Past a full complement only a prompt this chunk finishes is
                // admitted; one that would stay mid-prompt keeps its place.
                if partialCapFull, rec.remainingTokens - chunk > 1 {
                    wIdx += 1
                    continue
                }
                var policyChargedCost = 0
                if policyDecodeRowsLive, let inputs = policyInputs {
                    var priced = inputs
                    priced.promptTokens = chunk
                    let cost = CBv2PrefillDecodeBudget.promptWorkCost(priced)
                    guard prefillDecodeCredit >= cost else { break }
                    policyChargedCost = cost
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
                                if let admission = capacity as? AdmissionV2,
                                    let fair, allowFairWaiter, fair.displacedRunning,
                                    fair.decoders.isEmpty, waiting.count == 1, running.count == 2,
                                    assignments.isEmpty, preemptions.isEmpty, !striped,
                                    reservationBytes == 0, reservationTokens >= 2048,
                                    chunk == 2048, fixedPrefillChunkGrid == 2048,
                                    rec.numComputedTokens == 0, rec.preemptionCount == 0,
                                    running.allSatisfy({ row in
                                        row.preemptionCount == 0 && row.prefillSlice == nil
                                            && row.numComputedTokens >= 2048
                                            && row.numComputedTokens.isMultiple(of: 2048)
                                            && (2 ... 2048).contains(row.remainingTokens)
                                    })
                                {
                                    try admission.reserveReportingLocalLimit(
                                        id: rec.id, additionalTokens: reservationTokens,
                                        additionalBytes: reservationBytes, localLimit: &localLimit)
                                } else {
                                    try capacity.reserve(
                                        id: rec.id, additionalTokens: reservationTokens,
                                        additionalBytes: reservationBytes)
                                }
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
                    guard reservedAdmission else {
                        waiterRefused = fair != nil
                        break
                    }
                }
                waiting.remove(at: wIdx)  // wIdx now points at the next record
                rec.status = .running
                rec.numComputedTokens += chunk
                budget -= chunk
                totalAssignedTokens += chunk
                prefillTokensAssigned += chunk
                prefillRowsAssigned += 1
                if policyChargedCost > 0 {
                    prefillDecodeCredit = max(0, prefillDecodeCredit - policyChargedCost)
                }
                if rec.remainingTokens > 1 { midPrefillAssigned += 1 }
                assignmentIndex[rec.id] = assignments.count
                assignments.append((id: rec.id, numTokens: chunk))
                running.append(rec)
                if fairShareOwnerIsWaiting { break }
            }
        }

        // Non-fixed-grid warm-hit short-suffix claim: if a waiting warm-hit
        // prompt with a short suffix could not be admitted in this step (e.g.
        // a running cold prefill consumed `mixedStepPrefillTokenCap` or the
        // partial-prefill slot), arm it for the next step's prefill turn.
        if preemptions.isEmpty, !stopScheduling, !admissionHoldActive, !slicePendingBlocksPrompt {
            armWarmShortSuffixClaimIfNeeded()
        }

        if let fairShareWaitingOrder {
            let order = Dictionary(
                uniqueKeysWithValues: fairShareWaitingOrder.enumerated().map { ($1, $0) })
            waiting = waiting.enumerated().sorted { lhs, rhs in
                (order[lhs.element.id] ?? .max, lhs.offset)
                    < (order[rhs.element.id] ?? .max, rhs.offset)
            }.map(\.element)
        }
        if let runningOrder {
            running = running.enumerated().sorted { a, b in
                (runningOrder[ObjectIdentifier(a.element)] ?? .max, a.offset)
                    < (runningOrder[ObjectIdentifier(b.element)] ?? .max, b.offset)
            }.map(\.element)
        }

        // A head waiter can lose its capacity bid. Retry once with the running cell
        // only if no assignment or preemption took place. Never replay a decode.
        if allowFairWaiter, waiterRefused, localLimit, let fair, fair.displacedRunning,
            fair.decoders.isEmpty,
            assignments.isEmpty, preemptions.isEmpty
        {
            return plan(allowFairWaiter: false)
        }

        if mixedOwnStepClaimID != nil, hasDecodeRows {
            // The finishing prompt's own step replaces a step the paired plan
            // would have spent on the same chunk beside the mid-prefill row:
            // it neither adds nor consumes interleave debt.
        } else if fair != nil || !hasDecodeRows {
            decodeOnlyStepsOwed = 0
        } else if prefillRowsAssigned > 0 {
            if config.prefillDecodeBudget != nil {
                // The work budget replaces the static hold debt while ON.
                decodeOnlyStepsOwed = 0
            } else {
                decodeOnlyStepsOwed = holdStepsOwed(
                    after: assignments, writers: schedulableDecodeRowCount ?? 0)
            }
        } else if promptWorkHeld {
            decodeOnlyStepsOwed -= 1
        }
        var firstTurnsUndo: CBv2ArrivalOrderFirstTurnsUndo?
        if prefillRowsAssigned > 0, fair == nil, preemptions.isEmpty,
            config.prefillDecodeBudget == nil,
            let added = takeArrivalOrderFirstTurns(owed: decodeOnlyStepsOwed)
        {
            decodeOnlyStepsOwed += added.steps
            firstTurnsUndo = added.undo
        }
        // Opt-in only: a schedulable prompt row left waiting after this
        // plan's admission caps the hold burst. With the switch unset the
        // guard short-circuits; no waiting scan executes OFF.
        if hasDecodeRows, prefillRowsAssigned > 0, !layerSlicedPrefillEnabled,
            let cap = config.prefillHoldWaitersCap,
            waiting.contains(where: { rec in
                !rec.isPaused && !rec.cancelRequested && rec.pendingSamples == 0
                    && rec.remainingTokens > 0
            })
        {
            decodeOnlyStepsOwed = min(decodeOnlyStepsOwed, cap)
        }
        if config.prefillDecodeBudget != nil, !policyDecodeRowsLive {
            prefillDecodeCredit = 0
        }
        var deferredFinishes: [CBv2PromptFinishUndo] = []
        if config.alignThreePromptFinishes, !hasDecodeRows, preemptions.isEmpty,
            assignments.count == 3, prefillRowsAssigned == 3, running.count == 3,
            waiting.isEmpty, !admissionHeld, !layerSlicedPrefillEnabled, slicedPending.isEmpty,
            disarmsSoloStripe, fixedGrid == 2048, config.maxBatchedTokensPerStep == 6208,
            config.maxConcurrentPartialPrefills == 3, config.prefillDecodeBudget == nil,
            demandedCheckpointRanges.isEmpty, demandedShortCheckpointPositions.isEmpty,
            deferredBlockRequestID == nil, !claimStep
        {
            alignThreePromptFinishes(&assignments, deferred: &deferredFinishes)
        }
        if config.prefillTailAlign, !config.alignThreePromptFinishes, deferredFinishes.isEmpty,
            fair == nil, coldService == nil, !hasDecodeRows, preemptions.isEmpty, !stopScheduling,
            disarmsSoloStripe, let grid = fixedGrid, !layerSlicedPrefillEnabled,
            slicedPending.isEmpty, config.maxConcurrentPartialPrefills.map({ $0 != 1 }) ?? true,
            config.prefillDecodeBudget == nil, demandedCheckpointRanges.isEmpty,
            demandedShortCheckpointPositions.isEmpty, deferredBlockRequestID == nil,
            fixedGridFinishingClaimID == nil, warmShortSuffixClaimID == nil, !claimStep,
            !warmClaimDisplacedPrefill
        {
            alignPromptTails(
                &assignments, deferred: &deferredFinishes, grid: grid,
                stepTokenLimit: stepTokenLimit)
        }
        var result = CBv2StepPlan(
            assignments: assignments.filter { $0.numTokens > 0 },
            preemptions: preemptions,
            speculationFallbacks: speculationFallbacks)
        result.promptFinishUndo = deferredFinishes
        result.decodeOnlyStepsOwedBefore = decodeOnlyStepsOwedBefore
        result.arrivalOrderFirstTurnsUndo = firstTurnsUndo
        if config.prefillDecodeBudget != nil {
            result.prefillDecodeCreditBefore = prefillDecodeCreditBefore
        }
        if config.fairShareDecodePolicy != nil || config.schedulerPolicy != .current {
            if fair != nil || config.schedulerPolicy != .current
                || fairShareState != CBv2FairShareState()
            {
                result.fairShareBefore = fairShareState
            }
            if fair != nil || config.schedulerPolicy != .current {
                result.fairTurn = fairTurn
                for (id, count) in result.assignments {
                    guard let row = byID[id] else { continue }
                    result.fairRanges[id] = (
                        row.arrivalSeq, row.preemptionCount, row.numComputedTokens - count
                    )
                }
            }
            if assignments.isEmpty && preemptions.isEmpty
                && (waiterRefused || tailOwnerDenied || !allowFairWaiter)
            {
                // No work happened. Do not bias the next plan after a veto.
                return result
            }
            if let fair, preemptions.isEmpty {
                fairShareState = fair.accounted(result, price: fairPrice)
                if let coldService {
                    fairShareState.service.removeAll { coldService.contains($0) }
                    fairShareState.service.append(contentsOf: coldService)
                    fairShareState.stalls = 0
                }
            } else {
                fairShareState = CBv2FairShareState()
            }
        }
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
        if config.fixedGridPrefillFairShare, let owner = fairShareOwner,
            result.assignments.contains(where: { $0.id == owner.rec.id && $0.numTokens > 0 })
        {
            gridPrefillFairShareServed[owner.rec.arrivalSeq, default: 0] += 1
            result.gridPrefillFairShareServedArrival = owner.rec.arrivalSeq
        }
        if let arrivalOrder {
            result.arrivalOrderPassedTokensBefore = arrivalOrderPassedTokens
            if !promptWorkHeld, preemptions.isEmpty, (prefillCap ?? 1) > 0 {
                let long =
                    result.assignments.first { $0.id == arrivalOrder.long.id }?.numTokens ?? 0
                arrivalOrderPassedTokens = Self.arrivalOrderPassed(
                    arrivalOrderPassedTokens, long: long, short: prefillTokensAssigned - long,
                    limit: arrivalOrder.shortLimit)
            }
        } else if arrivalOrderPassedTokens > 0, !promptWorkHeld {
            result.arrivalOrderPassedTokensBefore = arrivalOrderPassedTokens
            arrivalOrderPassedTokens = 0
        }
        if let fairBatchPolicy, let fairBatchUndo {
            finalizeFairBatchPlan(
                policy: fairBatchPolicy, undo: fairBatchUndo,
                assignments: result.assignments)
            result.fairBatchUndo = fairBatchUndo
        }
        return result
    }

    private func gridCut(_ rec: CBv2ScheduledRequest, proposed: Int) -> Int? {
        config.demandedLatestCheckpointCut(
            promptTokens: rec.request.promptTokens.count,
            hintTokens: rec.request.prefixCheckpointTargetTokens,
            computedTokens: rec.numComputedTokens, proposed: proposed,
            requestAllowsCheckpoint: rec.canScheduleDemandedShortCheckpoint)
    }

    /// Only the first grid row may exceed the residual budget to guarantee progress.
    static func fixedGridCount(
        start: Int, end: Int, proposed: Int, grid: Int, assigned: inout Bool
    ) -> Int {
        let left = end - start
        let limit = start + max(0, min(left, proposed))
        var count = limit == end ? left : max(0, limit - limit % grid - start)
        if count == 0 && !assigned { count = min(left, grid - start % grid) }
        if count > 0 { assigned = true }
        return count
    }

    static func fitsFixedGridCell(start: Int, end: Int, remaining: Int, grid: Int) -> Bool {
        grid > 0 && start < end && remaining == end - start && start / grid == (end - 1) / grid
    }

    static func promptTailCells(_ tokens: Int, extended: Bool) -> Int? {
        switch tokens {
        case 2 ... 2048: return 1
        case 2050 ... 4096 where extended: return 2
        default: return nil  // a one-token tail is a decode row
        }
    }

    // Reservations for all three must have succeeded. Return only entire
    // unexecuted final cells. At least one peer advances a full grid cell.
    private func alignThreePromptFinishes(
        _ assignments: inout [(id: CBv2RequestID, numTokens: Int)],
        deferred: inout [CBv2PromptFinishUndo]
    ) {
        guard let first = running.first else { return }
        var finishes = 0
        var nextTokens = 0
        var gap = 0
        let extended = config.allowSecondPromptDeferral
        var nextCursors: [CBv2PromptCursor] = []
        for (id, count) in assignments {
            guard let row = byID[id], row.request.priority == first.request.priority,
                row.request.multimodal == nil, row.multimodalBlocks.isEmpty,
                row.prefixReusePlan == nil, row.request.prefixCheckpointTargetTokens == nil,
                row.demandedCheckpointContinuation == nil, row.preemptionCount == 0,
                row.prefillSlice == nil, row.generatedTokenCount == 0, row.pendingSamples == 0,
                !row.isPaused, !row.cancelRequested, (2 ... 2048).contains(count),
                (row.numComputedTokens - count).isMultiple(of: 2048)
            else { return }
            let rest = row.remainingTokens
            let start = row.numComputedTokens - count
            if rest == 0 {
                guard start > 0, !row.promptFinishScratchVeto, row.promptFinishState != .spent
                else { return }
                finishes += 1
            } else {
                guard count == 2048, row.promptFinishState == .fresh else { return }
                guard let cells = Self.promptTailCells(rest, extended: extended) else { return }
                gap = max(gap, cells)
                // Reservations still include the finishing cells. Charge all
                // incremental tails here, then recheck on the following plan.
                if row.fullSequenceCapacityTokens == nil { nextTokens += cells * 2048 }
            }
            if extended {
                nextCursors.append(
                    CBv2PromptCursor(
                        id: id, arrival: row.arrivalSeq,
                        start: rest == 0 ? start : row.numComputedTokens))
            }
        }
        guard finishes == 1 || finishes == 2 else { return }
        if gap == 2 {
            // This longer hold is only for staggered, equal-length cold prompts.
            // Each member must already have a nonempty, prior grid range.
            // Do not postpone two cells behind a first KV allocation.
            guard extended,
                assignments.allSatisfy({ item in
                    guard let live = byID[item.id] else { return false }
                    return live.numComputedTokens > item.numTokens
                }),
                running.allSatisfy({
                    $0.request.promptTokens.count == first.request.promptTokens.count
                        && $0.promptFinishState == .fresh
                })
            else { return }
        }
        for row in running {
            if case .oneMore(let expected) = row.promptFinishState {
                guard extended, gap == 1, expected.count == 3 else { return }
                for (cursor, assignment) in zip(expected, assignments) {
                    guard cursor.id == assignment.id, let live = byID[cursor.id],
                        cursor.arrival == live.arrivalSeq,
                        cursor.start == live.numComputedTokens - assignment.numTokens
                    else { return }
                }
            }
        }
        if nextTokens > 0, capacity?.hasHeadroom(additionalTokens: nextTokens) == false { return }
        assignments.removeAll { assignment in
            guard let row = byID[assignment.id], row.remainingTokens == 0 else { return false }
            deferred.append(
                CBv2PromptFinishUndo(
                    id: assignment.id, arrival: row.arrivalSeq, prior: row.promptFinishState,
                    startedTwoStep: gap == 2))
            row.promptFinishState = gap == 2 ? .oneMore(nextCursors) : .spent
            rollbackComputed(id: assignment.id, tokens: assignment.numTokens)
            return true
        }
    }

    /// Whether `alignPromptTails` could hold `row`'s final cell for one plan
    /// while `peers` other cold prompts of the same final-cell length catch up
    /// one cell: the configuration lets it act and their final cells fit its
    /// one-cell joint step. Static configuration only; each plan rechecks.
    func prefillTailAlignAbsorbsOneCellLead(of row: CBv2ScheduledRequest, peers: Int) -> Bool {
        guard config.prefillTailAlign, !config.alignThreePromptFinishes, !fairShareConfigured,
            disarmsSoloStripe, prefillChunkAlignment == nil, let grid = fixedPrefillChunkGrid,
            grid > 0, !layerSlicedPrefillEnabled,
            config.maxConcurrentPartialPrefills.map({ $0 != 1 }) ?? true,
            config.prefillDecodeBudget == nil, (config.maxPrefillRowsPerStep ?? 0) <= 0,
            peers > 0, row.request.multimodal == nil, row.prefixReusePlan == nil,
            row.request.prefixCheckpointTargetTokens == nil, row.numComputedTokens == 0
        else { return false }
        let prompt = row.request.promptTokens.count
        // A one-cell prompt has no earlier cell, so its final cell is never held.
        guard prompt > grid else { return false }
        let last = prompt - (prompt - 1) / grid * grid
        let (joint, overflow) = last.multipliedReportingOverflow(by: peers + 1)
        return last >= 2 && !overflow && joint <= min(grid, config.maxBatchedTokensPerStep)
    }

    /// `prefillTailAlign`: return the final cells of rows that finish now when
    /// every other running row finishes with one short cell next plan, so the
    /// held rows and their peers sample together. Every running row must have
    /// work in this plan. Each request is held at most once and the joint step
    /// carries at most one grid cell of tokens. Cuts do not move.
    private func alignPromptTails(
        _ assignments: inout [(id: CBv2RequestID, numTokens: Int)],
        deferred: inout [CBv2PromptFinishUndo], grid: Int, stepTokenLimit: Int
    ) {
        // A row ceiling would let the joint step crowd out a waiter.
        guard assignments.count >= 2, assignments.count == running.count,
            let priority = running.first?.request.priority,
            (config.maxPrefillRowsPerStep ?? 0) <= 0
        else { return }
        var held: [CBv2ScheduledRequest] = []
        var jointTokens = 0
        var newTokens = 0
        for (id, count) in assignments {
            guard let row = byID[id], row.status == .running, row.request.priority == priority,
                row.request.multimodal == nil, row.multimodalBlocks.isEmpty,
                row.request.positionState == nil, !row.requiresWholePrefill,
                row.prefixReusePlan == nil, row.request.prefixCheckpointTargetTokens == nil,
                row.demandedCheckpointContinuation == nil, row.preemptionCount == 0,
                row.prefillSlice == nil, row.generatedTokenCount == 0, row.pendingSamples == 0,
                !row.isPaused, !row.cancelRequested, !row.promptFinishScratchVeto, count > 0
            else { return }
            let end = row.request.promptTokens.count
            let rest = row.remainingTokens
            if rest == 0 {
                // A short final cell that started on the grid after earlier cells.
                let start = row.numComputedTokens - count
                guard row.promptFinishState == .fresh, start > 0, start.isMultiple(of: grid),
                    count >= 2,
                    Self.fitsFixedGridCell(start: start, end: end, remaining: count, grid: grid)
                else { return }
                held.append(row)
                jointTokens += count
            } else {
                // This row finishes next plan with one short cell from its last cut.
                guard rest >= 2, row.numComputedTokens.isMultiple(of: grid),
                    Self.fitsFixedGridCell(
                        start: row.numComputedTokens, end: end, remaining: rest, grid: grid)
                else { return }
                jointTokens += rest
                if row.fullSequenceCapacityTokens == nil { newTokens += rest }
            }
        }
        guard !held.isEmpty, held.count < assignments.count,
            jointTokens <= min(grid, stepTokenLimit)
        else { return }
        // The held cells return their own reservations. Peers' tails must fit too.
        if newTokens > 0, capacity?.hasHeadroom(additionalTokens: newTokens) == false { return }
        let heldIDs = Set(held.map(\.id))
        assignments.removeAll { assignment in
            guard heldIDs.contains(assignment.id), let row = byID[assignment.id] else {
                return false
            }
            deferred.append(
                CBv2PromptFinishUndo(
                    id: row.id, arrival: row.arrivalSeq, prior: row.promptFinishState,
                    startedTwoStep: false))
            row.promptFinishState = .spent
            rollbackComputed(id: row.id, tokens: assignment.numTokens)
            return true
        }
    }

    /// Whether `rec` may take a fixed-grid finishing claim: a waiting text
    /// prompt (no media or pending samples) whose whole clamped
    /// remainder lies in ONE cell of the grid, so its partition is the one it
    /// has alone.
    static func claimsWholeCell(_ rec: CBv2ScheduledRequest, grid: Int) -> Bool {
        let end = rec.request.promptTokens.count
        let start = rec.numComputedTokens
        guard rec.request.multimodal == nil, rec.multimodalBlocks.isEmpty, rec.pendingSamples == 0,
            fitsFixedGridCell(start: start, end: end, remaining: rec.remainingTokens, grid: grid)
        else { return false }
        return reuseAllowsWholeCell(
            rec.prefixReusePlan, start: start, remaining: rec.remainingTokens)
    }

    static func reuseAllowsWholeCell(_ plan: CBv2PrefixReusePlan?, start: Int, remaining: Int)
        -> Bool
    {
        guard let plan else { return true }
        if plan.recurrentChunkSize != nil, plan.recurrentPromptLength == nil { return false }
        return plan.clampedChunk(start: start, proposed: remaining) == remaining
    }

    /// Whether `rec` is a warm-hit short-suffix candidate under the fixed grid.
    func claimsWarmShortSuffixOnFixedGrid(_ rec: CBv2ScheduledRequest, grid: Int) -> Bool {
        guard config.warmShortSuffixFinishingClaim, config.finishingLaneMaxTokens > 0,
            rec.prefixReusePlan != nil, rec.numComputedTokens > 0,
            rec.remainingTokens > 0, rec.remainingTokens <= config.finishingLaneMaxTokens,
            Self.claimsWholeCell(rec, grid: grid),
            gridCut(rec, proposed: rec.remainingTokens) == nil
        else { return false }
        return true
    }

    /// Whether `rec` is a warm-hit short-suffix candidate on a non-fixed-grid
    /// engine: a waiting text prompt with an active prefix-reuse plan whose
    /// whole uncached suffix fits `finishingLaneMaxTokens`, one plain prefill
    /// chunk, the step token limit, and any active mixed-step prefill cap
    /// without being split by reuse clamping or demanded checkpoints.
    func claimsWarmShortSuffix(
        _ rec: CBv2ScheduledRequest, prefillCap: Int?, stepTokenLimit: Int
    ) -> Bool {
        guard config.warmShortSuffixFinishingClaim, config.finishingLaneMaxTokens > 0,
            (fixedPrefillChunkGrid ?? 0) <= 0, prefillChunkAlignment == nil,
            !rec.isPaused, !rec.cancelRequested, rec.pendingSamples == 0,
            rec.request.multimodal == nil, rec.multimodalBlocks.isEmpty,
            let plan = rec.prefixReusePlan, rec.numComputedTokens > 0
        else { return false }
        let end = rec.request.promptTokens.count
        let start = rec.numComputedTokens
        let remaining = rec.remainingTokens
        guard start < end, remaining == end - start,
            remaining > 0, remaining <= config.finishingLaneMaxTokens,
            remaining <= stepTokenLimit
        else { return false }
        if let prefillCap, remaining > prefillCap { return false }
        let plainCap =
            plan.recurrentChunkSize
            ?? config.plainPrefillChunkSize(hasBidirectionalBlocks: false)
        guard remaining <= plainCap,
            Self.reuseAllowsWholeCell(plan, start: start, remaining: remaining)
        else { return false }
        let demanded = config.demandedCheckpointRange(
            promptTokens: end, hintTokens: rec.request.prefixCheckpointTargetTokens,
            computedTokens: start, proposed: remaining,
            armedSoloStripeTokens: nil, hasPrefixReuse: true,
            requestAllowsCheckpoint: rec.canScheduleDemandedShortCheckpoint,
            requestAllowsLatestCheckpoint: rec.canScheduleDemandedLatestCheckpoint,
            continuation: rec.demandedCheckpointContinuation)
        return demanded.count == remaining
    }

    /// Each type of finishing claim performs its own eligibility checks, then
    /// enters this single no-preemption reservation and assignment transaction.
    private func commitFinishingClaim(
        _ rec: CBv2ScheduledRequest, waitingIndex: Int?, chunk: Int, grid: Int? = nil,
        budget: inout Int, totalAssignedTokens: inout Int,
        assignments: inout [(id: CBv2RequestID, numTokens: Int)],
        assignmentIndex: inout [CBv2RequestID: Int]
    ) -> CBv2RequestID? {
        guard assignmentIndex[rec.id] == nil, rec.prefillSlice == nil else { return nil }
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
        rec.plannedPrefillChunkSize =
            rec.prefixReusePlan?.recurrentChunkSize
            ?? max(config.plainPrefillChunkSize(hasBidirectionalBlocks: false), grid ?? 0)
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

    /// Admits a non-fixed-grid warm-hit short-suffix claim whole beside live
    /// decode rows. Nil (row stays waiting) when it no longer qualifies, does
    /// not fit budget/quota beside decode rows, or capacity refuses it.
    private func admitWarmShortSuffixClaim(
        at wIdx: Int, decodeReserve: Int, prefillCap: Int?, stepTokenLimit: Int,
        budget: inout Int, totalAssignedTokens: inout Int,
        assignments: inout [(id: CBv2RequestID, numTokens: Int)],
        assignmentIndex: inout [CBv2RequestID: Int]
    ) -> CBv2RequestID? {
        let rec = waiting[wIdx]
        guard running.count < config.maxConcurrentRequests,
            claimsWarmShortSuffix(rec, prefillCap: prefillCap, stepTokenLimit: stepTokenLimit)
        else { return nil }
        let chunk = rec.remainingTokens
        guard chunk + max(0, decodeReserve) <= budget else { return nil }
        return commitFinishingClaim(
            rec, waitingIndex: wIdx, chunk: chunk,
            budget: &budget, totalAssignedTokens: &totalAssignedTokens,
            assignments: &assignments, assignmentIndex: &assignmentIndex)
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
            decodeReserve <= budget, chunk <= budget - decodeReserve
        else { return nil }
        guard mixedSingleChunkPromptCut(rec, proposed: chunk, gridCell: nil) != nil else {
            return nil
        }
        return commitFinishingClaim(
            rec, waitingIndex: waitingIndex, chunk: chunk,
            budget: &budget, totalAssignedTokens: &totalAssignedTokens,
            assignments: &assignments, assignmentIndex: &assignmentIndex)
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
            config.finishingPromptsClaimUnderFixedGrid
                || claimsWarmShortSuffixOnFixedGrid(rec, grid: grid),
            Self.claimsWholeCell(rec, grid: grid),
            gridCut(rec, proposed: rec.remainingTokens) == nil
        else { return nil }
        let chunk = rec.remainingTokens
        guard chunk + max(0, decodeReserve) <= budget else { return nil }
        return commitFinishingClaim(
            rec, waitingIndex: wIdx, chunk: chunk, grid: grid,
            budget: &budget, totalAssignedTokens: &totalAssignedTokens,
            assignments: &assignments, assignmentIndex: &assignmentIndex)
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
        if let turn = plan.fairTurn {
            guard turn == fairTurn else { return }
            fairTurn &+= 1
        }
        restorePromptFinishState(plan)
        decodeOnlyStepsOwed = plan.decodeOnlyStepsOwedBefore
        if config.prefillDecodeBudget != nil {
            prefillDecodeCredit = plan.prefillDecodeCreditBefore
        }
        if let before = plan.fairShareBefore { fairShareState = before }
        if let before = plan.arrivalOrderPassedTokensBefore { arrivalOrderPassedTokens = before }
        if let undo = plan.arrivalOrderFirstTurnsUndo { byID[undo.id]?.firstTurnsLeft = undo.left }
        if let arrival = plan.gridPrefillFairShareServedArrival {
            let remaining = max(0, (gridPrefillFairShareServed[arrival] ?? 1) - 1)
            if remaining == 0 {
                gridPrefillFairShareServed.removeValue(forKey: arrival)
            } else {
                gridPrefillFairShareServed[arrival] = remaining
            }
        }
        for (id, n) in plan.assignments {
            guard let rec = byID[id] else { continue }
            if let range = plan.fairRanges[id] {
                guard rec.arrivalSeq == range.arrival, rec.preemptionCount == range.preemptions,
                    rec.numComputedTokens - n == range.start
                else { continue }
            }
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
            if rec.prefillSlice != nil { continue }
            capacity?.unreserve(
                id: id, tokens: reservationTokens, bytes: reservationBytes)
        }
        if let undo = plan.fairBatchUndo { restoreFairBatchUndo(undo) }
    }

    // When allocation drops all moving peers, their capacity was already
    // reconciled by requeue or finish. Restore only the postponed rows.
    func restorePromptFinishState(_ plan: CBv2StepPlan) {
        for undo in plan.promptFinishUndo {
            if let row = byID[undo.id], row.arrivalSeq == undo.arrival {
                row.promptFinishState = undo.prior
            }
        }
    }

    /// Called only after rollback of a proven pre-write scratch refusal.
    /// The sole planned mover was not actually the only resident request.
    /// Restore ordinary pressure handling with all three eligible to run.
    func retryPromptGroupAfterScratchRefusal(
        _ plan: CBv2StepPlan, mover: CBv2ScheduledRequest
    ) -> Bool {
        // A one-cell hold can also leave a single mover. Rollback keeps a
        // newly admitted mover running at zero until the ordinary retry.
        let paired = plan.beginsPromptPair || plan.endsPromptPair
        guard config.alignThreePromptFinishes, !paired || config.allowSecondPromptDeferral,
            plan.promptFinishUndo.count == 2, Set(plan.deferredPromptFinishes).count == 2,
            plan.assignments.count == 1, plan.assignments[0].id == mover.id,
            plan.assignments[0].numTokens == 2048, byID[mover.id] === mover,
            running.count == 3, waiting.isEmpty, !admissionHeld,
            running.allSatisfy({
                !$0.isPaused && !$0.cancelRequested && !$0.promptFinishScratchVeto
                    && $0.preemptionCount == 0
                    && ($0.numComputedTokens > 0
                        || (!paired && $0 === mover && $0.numComputedTokens == 0))
            })
        else { return false }
        for undo in plan.promptFinishUndo {
            guard undo.id != mover.id, let row = byID[undo.id], row.status == .running,
                row.arrivalSeq == undo.arrival, row.promptFinishState == undo.prior
            else { return false }
        }
        for undo in plan.promptFinishUndo { byID[undo.id]?.promptFinishScratchVeto = true }
        return true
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
        layerSlicedPrefillPending.remove(id)
        if rec.status == .running { admissionHeld = false }
        running.removeAll { $0 === rec }
        waiting.removeAll { $0 === rec }
        rec.prefillSlice = nil
        if fairBatchPolicy != nil {
            fairPrefillServedTokens.removeValue(forKey: id)
            fairWaitingBypasses.removeValue(forKey: id)
        }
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
        byID[id]?.isBackpressured = true
        if mixedFinishingClaim?.id == id { mixedFinishingClaim = nil }
    }
    public func resume(_ id: CBv2RequestID) { byID[id]?.isBackpressured = false }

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
            if config.chainPastDeferredWaiters, waitingDeferredForPureDecode(ids: ids) {
                return ids
            }
            return nil
        }
        return ids
    }

    /// Whether a pure-decode plan for `ids` admits nothing from `waiting` this
    /// step. Conservative: any uncertain admission returns false so the chain
    /// breaks as it did before the opt-in.
    private func waitingDeferredForPureDecode(ids: [CBv2RequestID]) -> Bool {
        if deferredBlockRequestID != nil || fixedGridFinishingClaimID != nil
            || warmShortSuffixClaimID != nil || mixedFinishingClaim != nil
        {
            return false
        }
        if (running + waiting).contains(where: {
            $0.recurrentChunkWaits >= 3 && $0.pendingSamples == 0
        }) {
            return false
        }
        let hasDecodeRows = running.contains {
            !$0.isPaused && !$0.cancelRequested && $0.isDecodeReady
        }
        if hasDecodeRows, decodeOnlyStepsStillOwed() > 0 { return true }
        if let cap = mixedStepPrefillTokenCap, max(0, cap) == 0 { return true }
        let fixedGrid: Int? =
            prefillChunkAlignment == nil
            ? fixedPrefillChunkGrid.flatMap { $0 > 0 ? $0 : nil }
            : nil
        if fixedGrid == nil,
            ids.count >= max(config.maxBatchedTokensPerStep, prefillChunkAlignment ?? 0)
        {
            return true
        }
        guard let head = waiting.first(where: { !$0.isPaused }) else { return true }
        return head.cancelRequested || head.pendingSamples != 0
    }

    // MARK: Preemption internals

    /// Victim = LOWEST priority; tie → YOUNGEST (largest arrivalSeq).
    private func preemptionVictim() -> CBv2ScheduledRequest? {
        running.lazy.filter { $0.prefillSlice == nil }.min(by: Self.isPreemptedBefore)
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
        precondition(victim.prefillSlice == nil)
        // Refund an assignment the victim received earlier in this same plan
        // (vLLM scheduler.py:550-567).
        if let aIdx = assignmentIndex.removeValue(forKey: victim.id) {
            budget += assignments[aIdx].numTokens
            assignments[aIdx].numTokens = 0  // filtered out on return
        }
        if onPreemptWillRelease?(victim.id) != true {
            capacity?.releaseAll(id: victim.id)
        }
        layerSlicedPrefillPending.remove(victim.id)
        running.removeAll { $0 === victim }
        admissionHeld = false
        // Full restart: keep generated tokens, recompute everything (the
        // prefix cache makes re-prefill cheap once WS-D lands).
        victim.numComputedTokens = 0
        victim.prefixReusePlan = nil
        victim.prefixReplayBoundarySplits = 0
        victim.status = .preempted
        victim.preemptionCount += 1
        if fairBatchPolicy != nil {
            fairPrefillServedTokens.removeValue(forKey: victim.id)
        }
        insertWaiting(victim, preemptedRequeue: true)
    }

    /// Loop-side capacity backstop: a running request whose first KV
    /// allocation threw `capacityExhausted` is demoted back to waiting
    /// (preempted-style full restart — generated tokens kept, capacity
    /// released, front-of-class requeue) instead of error-finishing, so an
    /// ACCEPTED request waits for room rather than failing when several
    /// same-step admissions race for the last bytes (PR#62 review, paged
    /// admission alignment). Suspended cells retain their reservation.
    public func requeueOnCapacity(_ id: CBv2RequestID) -> Bool {
        guard let rec = running.first(where: { $0.id == id }), rec.prefillSlice == nil else {
            return false
        }
        if onPreemptWillRelease?(rec.id) != true {
            capacity?.releaseAll(id: rec.id)
        }
        layerSlicedPrefillPending.remove(rec.id)
        running.removeAll { $0 === rec }
        admissionHeld = false
        rec.numComputedTokens = 0
        rec.prefixReusePlan = nil
        rec.prefixReplayBoundarySplits = 0
        rec.status = .preempted
        rec.preemptionCount += 1
        if fairBatchPolicy != nil {
            fairPrefillServedTokens.removeValue(forKey: rec.id)
        }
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
            // Only a running request waits for a short answer: in the queue
            // nothing would end its wait, and admission passes it over.
            rec.shortAnswersFirst.leavesTheRunning()
            idx = waiting.firstIndex { $0.request.priority <= priority } ?? waiting.count
        } else {
            idx = waiting.firstIndex { $0.request.priority < priority } ?? waiting.count
        }
        waiting.insert(rec, at: idx)
    }
}
