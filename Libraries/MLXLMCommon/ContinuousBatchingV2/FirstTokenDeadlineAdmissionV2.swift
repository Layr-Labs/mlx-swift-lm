// Copyright © 2026 Eigen Labs.
//
// First-token deadline admission for the serialized-prefill scheduler.
//
// The scheduler owns only a deterministic work projection. Deadline policy
// (remaining duration and the caller's conservative service rate) stays in
// EngineV2, where enqueue, prefix adoption, the verdict, and activation are
// serialized against engine steps.

/// Caller-owned policy inputs for first-token deadline admission.
///
/// `deadline` is an absolute `ContinuousClock` instant. The engine reads its
/// own monotonic clock only after the serialized engine-queue closure starts;
/// time spent waiting for that closure therefore consumes the original budget
/// instead of receiving a fresh relative allowance.
///
/// Phase rates are optional conservative lower bounds. A projection that
/// contains work for a phase whose rate is nil fails closed. In particular, a
/// mixed prefill/decode posture needs both rates: the engine never prices
/// decode assignments at prefill throughput.
///
/// `calibration` is optional reviewed caller evidence. The engine matches its
/// cells only after actual queue projection and prefix adoption. Unsupported,
/// expired or invalidated evidence uses these original conservative rates;
/// calibration never restarts or extends `deadline`.
///
/// `decodeRateShape` selects per-batch decode charging. A per-request decode
/// rate prices one row's cadence; all decode rows of one step advance
/// together, so summing every row's tokens overcharges a B-row step about B
/// times. When set, each projected step costs one measured step of the
/// requests that produced the rate, scaled linearly when the step has more
/// decode rows or a wider assignment than they did. nil keeps the legacy
/// per-row charge.
public struct CBv2FirstTokenDeadlineAdmission: Sendable, Equatable {
    public let deadline: ContinuousClock.Instant
    public let conservativePrefillTokensPerSecond: Double?
    public let conservativeDecodeTokensPerSecond: Double?
    public let calibration: CBv2FirstContentCalibration?
    public let nativeTargetPrefill: CBv2NativeTargetPrefillPolicy?
    public let decodeRateShape: CBv2DecodeRateShape?

    public init(
        deadline: ContinuousClock.Instant,
        conservativePrefillTokensPerSecond: Double?,
        conservativeDecodeTokensPerSecond: Double?,
        calibration: CBv2FirstContentCalibration? = nil,
        nativeTargetPrefill: CBv2NativeTargetPrefillPolicy? = nil,
        decodeRateShape: CBv2DecodeRateShape? = nil
    ) {
        self.deadline = deadline
        self.conservativePrefillTokensPerSecond = conservativePrefillTokensPerSecond
        self.conservativeDecodeTokensPerSecond = conservativeDecodeTokensPerSecond
        self.calibration = calibration
        self.nativeTargetPrefill = nativeTargetPrefill
        self.decodeRateShape = decodeRateShape
    }

    /// Per-batch charging is requested with a usable measured shape.
    var chargesDecodePerBatch: Bool {
        decodeRateShape?.isValid == true
    }

    /// Whether the projection may apply the live MTP depth gates. A reviewed
    /// calibration's error envelope was measured against the configured
    /// `1+k` work vector, so supplying one keeps that vector unchanged.
    var mirrorsSpeculationDepth: Bool {
        chargesDecodePerBatch && calibration == nil
    }

    func canFinish(_ duration: Duration, at now: ContinuousClock.Instant) -> Bool {
        now < deadline && duration <= deadline - now
    }
}

/// The decode steps behind a per-request decode rate, averaged over the
/// requests that measured it: token-producing rows per step, confirmed tokens
/// per decode step, and assigned width per decode step (1 for plain decode,
/// `1+k` for an MTP verify round). One measured step therefore takes
/// `tokensPerStep / rate` seconds.
public struct CBv2DecodeRateShape: Sendable, Equatable {
    public let batchRows: Double
    public let tokensPerStep: Double
    public let stepWidth: Double

    public init(batchRows: Double, tokensPerStep: Double = 1, stepWidth: Double = 1) {
        self.batchRows = batchRows
        self.tokensPerStep = tokensPerStep
        self.stepWidth = stepWidth
    }

    /// Every component is finite and at least one.
    public var isValid: Bool {
        [batchRows, tokensPerStep, stepWidth].allSatisfy { $0.isFinite && $0 >= 1 }
    }
}

/// One projected step's decode rows and its widest decode assignment.
public struct CBv2DecodeStepShape: Sendable, Hashable {
    public let rows: Int
    public let width: Int
    // The widest verify and the largest cohort need not coexist.
    fileprivate var peakTokens: Int?

    public init(rows: Int, width: Int) {
        self.rows = rows
        self.width = width
    }
}

/// Scheduler work through the step that can produce the target's first token.
///
/// `mixedSteps` counts steps containing both phases. The service bound charges
/// phase envelopes serially:
///
///     T = prefillTokens / prefillRate + decodeTokens / decodeRate
///
/// This is deliberately conservative for one `asyncEval`: if phase execution
/// overlaps perfectly, the excess is at most the smaller phase envelope for
/// that step. Summed over the projection, false rejection from serialization
/// is therefore bounded by the sum of those smaller envelopes. If either
/// lower-bound phase rate is unavailable, mixed work is unbounded and
/// enforcement fails closed.
///
/// Per-batch charging (`decodeRateShape`) replaces `decodeTokens` in `T` with
/// `batchDecodeTokens(rate:)`.
public struct CBv2FirstTokenScheduledWork: Sendable, Equatable {
    public let prefillTokens: Int
    public let decodeTokens: Int
    public let scheduledSteps: Int
    public let mixedSteps: Int
    /// Projected decode steps by shape, rather than per-row tokens. A plain
    /// decode step has width 1 whatever its row count. nil when the work did
    /// not come from a scheduler projection (callers then keep the per-row
    /// `decodeTokens` charge).
    public let decodeSteps: [CBv2DecodeStepShape: Int]?
    struct TerminalTradeoff: Sendable, Equatable {
        let prompt: Int
        let width: Int?
        let deficit: Int
    }
    fileprivate(set) var terminalTradeoff: TerminalTradeoff?

    public init(
        prefillTokens: Int,
        decodeTokens: Int,
        scheduledSteps: Int,
        mixedSteps: Int,
        decodeSteps: [CBv2DecodeStepShape: Int]? = nil
    ) {
        self.prefillTokens = prefillTokens
        self.decodeTokens = decodeTokens
        self.scheduledSteps = scheduledSteps
        self.mixedSteps = mixedSteps
        self.decodeSteps = decodeSteps
    }

    /// Per-batch decode charge in decode-rate tokens: each step costs the
    /// measured `tokensPerStep`, scaled by `max(1, width / stepWidth)` and
    /// `max(1, rows / batchRows)`. That is a bound when step time never falls
    /// and grows at most linearly as rows or width grow. nil without a
    /// per-step projection or with an invalid shape.
    func batchDecodeTokens(rate shape: CBv2DecodeRateShape) -> Double? {
        guard let decodeSteps, shape.isValid else { return nil }
        var total = 0.0
        for (step, count) in decodeSteps {
            guard step.rows > 0, step.width > 0, count >= 0 else { return nil }
            let width = Double(step.width) / shape.stepWidth
            let rows = Double(step.rows) / shape.batchRows
            if let peak = step.peakTokens {
                // max(1,w) * max(1,b) = max(1,w,b,w*b). Maximize each term
                // over reachable cohorts rather than multiplying unrelated maxima.
                let area = Double(peak) / shape.stepWidth / shape.batchRows
                total += Double(count) * shape.tokensPerStep * max(1, width, rows, area)
            } else {
                total += Double(count) * shape.tokensPerStep * max(1, width) * max(1, rows)
            }
        }
        return total.isFinite ? total : nil
    }

    public var scheduledTokens: Int {
        let discount = terminalTradeoff.map { min($0.prompt, $0.deficit) } ?? 0
        let (total, overflow) = (prefillTokens - discount).addingReportingOverflow(decodeTokens)
        return overflow ? .max : total
    }
}

/// Conservative work through the step that can produce the new request's
/// first token.
public enum CBv2FirstTokenProjectedWork: Sendable, Equatable {
    /// `work` includes the whole target step, not just assignments preceding
    /// the target in plan order: all rows in one asyncEval complete at the
    /// same readback boundary.
    case bounded(
        work: CBv2FirstTokenScheduledWork,
        serviceDuration: Duration
    )
    /// One idle native-media observation under the original absolute deadline.
    /// Work is bounded but time is unknown: do not record zero predicted time.
    case unmeasuredNativeMedia(work: CBv2FirstTokenScheduledWork)
    /// The current scheduler state cannot produce a finite safe projection
    /// (for example, serialized prefill is not configured, all running slots
    /// are paused, the request is multimodal, or the projection complexity
    /// guard is reached). Deadline admission fails closed. The engine supplies
    /// the first failed guard; nil represents unavailable legacy/test evidence.
    case unbounded(reason: CBv2FirstTokenUnboundedReason? = nil)
}

/// Generation-bound acknowledgement that an admitted request no longer owns
/// scheduler, KV-ledger, or backend state. This is intentionally separate
/// from stream termination: a watchdog can deliver a terminal event while a
/// wedged engine step still references the row.
public struct CBv2RequestRetirement: Sendable {
    private let waitUntilRetired: @Sendable () async -> Void

    public init(waitUntilRetired: @escaping @Sendable () async -> Void) {
        self.waitUntilRetired = waitUntilRetired
    }

    init(stream: CBv2OutputStream) {
        self.init {
            await stream.waitUntilEngineOwnershipReleased()
        }
    }

    /// For implementations whose returned stream has no separately retained
    /// engine ownership (immediate results and protocol test doubles).
    public static var acknowledged: Self {
        Self(waitUntilRetired: {})
    }

    public func wait() async {
        await waitUntilRetired()
    }
}

/// Cancellation won after queue-side admission committed. The caller may
/// return promptly only by transferring both values to a cleanup owner that
/// cancels and retains `stream`, and retains external resources until
/// `retirement`.
public struct CBv2FirstTokenAdmissionCancellation: Error, Sendable {
    public let stream: AsyncStream<CBv2Event>
    public let retirement: CBv2RequestRetirement

    public init(
        stream: AsyncStream<CBv2Event>,
        retirement: CBv2RequestRetirement
    ) {
        self.stream = stream
        self.retirement = retirement
    }
}

/// Atomic submit result. A deadline rejection never enters a GPU prompt step.
public enum CBv2FirstTokenDeadlineResult: Sendable {
    case admitted(
        stream: AsyncStream<CBv2Event>,
        projectedWork: CBv2FirstTokenProjectedWork,
        admittedAt: ContinuousClock.Instant,
        retirement: CBv2RequestRetirement
    )
    case deadlineUnreachable(projectedWork: CBv2FirstTokenProjectedWork)
}

/// Scheduler-only projection before conversion through a caller-owned rate.
enum CBv2FirstTokenWorkProjection: Equatable {
    case bounded(
        work: CBv2FirstTokenScheduledWork,
        capacityOperations: [CBv2ProjectedCapacityOperation]
    )
    case unbounded(reason: CBv2FirstTokenUnboundedReason)
}

struct CBv2ProjectedCapacityReservation: Sendable, Equatable {
    let id: CBv2RequestID
    let additionalTokens: Int
    let additionalBytes: Int
}

enum CBv2ProjectedCapacityOperation: Sendable, Equatable {
    // Check a mutually exclusive peak, then restore the complete ledger snapshot.
    case beginAlternative, endAlternative
    case reserve(CBv2ProjectedCapacityReservation)
    /// Runtime's chained-decode fast path executes only when its conservative
    /// headroom probe succeeds. A failed optional reservation skips that
    /// speculative chain; it does not make the target unreachable.
    case reserveIfAvailable(CBv2ProjectedCapacityReservation)
    case unreserve(CBv2ProjectedCapacityReservation)
    case release(CBv2RequestID)
}

private struct CBv2ProjectionRow {
    let id: CBv2RequestID
    let promptTokens: Int
    let maxTokens: Int
    let isMultimodal: Bool
    let requestAllowsCheckpoint: Bool
    let checkpointTargetTokens: Int?
    let isPaused: Bool
    let cancelRequested: Bool
    let prefixReusePlan: CBv2PrefixReusePlan?
    let fullSequenceCapacityTokens: Int?
    var knownTokens: Int
    var computedTokens: Int
    var generatedTokens: Int
    var demandedCheckpointContinuation: CBv2DemandedCheckpointContinuation?

    var remainingKnownTokens: Int {
        knownTokens - computedTokens
    }
}

private struct CBv2ProjectionAssignment {
    let id: CBv2RequestID
    let count: Int
    let startComputedTokens: Int
    let knownTokensBeforeStep: Int
    let prefillCount: Int

    var decodeCount: Int {
        count - prefillCount
    }
}

extension SchedulerV2 {
    /// Engine queue only, before activation. Recheck the original deadline after
    /// each projection, including when native checkpoint preparation spent time.
    func selectDeadlinePrefill(
        for row: CBv2ScheduledRequest, start: Int,
        admission: CBv2FirstTokenDeadlineAdmission, clock: CBv2Clock,
        work: inout CBv2FirstTokenProjectedWork,
        reproject: () -> CBv2FirstTokenProjectedWork
    ) -> Bool {
        switch work {
        case .bounded(_, let duration):
            if admission.canFinish(duration, at: clock.now()) { return true }
        case .unbounded:
            break
        case .unmeasuredNativeMedia:
            return clock.now() < admission.deadline
                && admission.nativeTargetPrefill?.bootstrap?.isValid(
                    request: row.request, clock: clock) == true
        }

        // Reprice only this row. Other requests may still be mid-slice.
        guard config.maxConcurrentRequests > 1, row.prefillSlice == nil,
            canSlicePrefill(
                row, start: start, width: row.request.promptTokens.count - start,
                sharing: true)
        else { return false }
        row.requiresWholePrefill = true
        work = reproject()
        guard case .bounded(_, let duration) = work,
            admission.canFinish(duration, at: clock.now())
        else {
            row.requiresWholePrefill = false
            return false
        }
        row.timing.deadlineWholePrefill = true
        return true
    }

    /// Project scheduler work through `id`'s first sampled token.
    ///
    /// This method is pure: it does not call `plan()`, reserve capacity, read a
    /// clock, or mutate records. `inFlightAssignments` are work already
    /// launched but not finalized. Their optimistic advances are subtracted
    /// to recover confirmed cursors, then the full assignments are charged
    /// once from the admission instant; no elapsed fraction is credited.
    ///
    /// The finite model assumes successful future execution and the current
    /// queue/pause/cancel state. Future arrivals, pause transitions, and
    /// capacity failures are external state changes, not facts available to
    /// an atomic snapshot.
    /// Already-launched packing is reflected in the record's capture veto.
    /// Future ordinary packing is not predicted without model/cache claims;
    /// a later disarm can conservatively remove one priced short boundary.
    ///
    /// `mirrorsSpeculationDepth` applies the live MTP plan's pure depth gates
    /// (`speculationDepthCeiling`) to the initial cohort, then takes the
    /// widest ceiling across possible smaller cohorts after sampling.
    ///
    /// The decode-only interleave (`decodeStepsBetweenPrefillChunks`) is
    /// replayed from the live owed count: every held step is charged as a
    /// decode-only step of the rows decoding then, so prompt work behind the
    /// held steps is priced at their measured decode-step cost. Sliceable
    /// cells instead use the full cohort and configured width for every turn.
    func firstTokenWorkProjection(
        for id: CBv2RequestID,
        inFlightAssignments: [(id: CBv2RequestID, numTokens: Int)] = [],
        inFlightAllowsChainedSuccessor: Bool = true,
        unmaterializedPrefixAdoption: Bool = false,
        mirrorsSpeculationDepth: Bool = false
    ) -> CBv2FirstTokenWorkProjection {
        // The projection does not model the opt-in prompt-row ceiling, so it
        // refuses to forecast under it.
        guard config.maxConcurrentPartialPrefills == 1,
            config.maxConcurrentRequests > 0,
            config.maxBatchedTokensPerStep > 0,
            config.prefillChunkSize > 0,
            (config.maxPrefillRowsPerStep ?? 0) <= 0
        else {
            return .unbounded(reason: .unsupportedScheduler)
        }
        guard record(for: id) != nil else {
            return .unbounded(reason: .targetMissing)
        }
        // A grid cell that did not fit holds a first claim on the next step
        // (`prefillChunkAlignment`); the projection does not model the claim.
        guard prefillChunkAlignment == nil || deferredBlockRequestID == nil else {
            return .unbounded(reason: .prefixGeometryBlocked)
        }

        var inFlightByID: [CBv2RequestID: Int] = [:]
        for assignment in inFlightAssignments {
            guard assignment.numTokens > 0,
                let nextForID = Self.projectionAdd(
                    inFlightByID[assignment.id, default: 0], assignment.numTokens)
            else {
                return .unbounded(reason: .invalidInFlightAssignment)
            }
            inFlightByID[assignment.id] = nextForID
        }
        var projectedPrefillTokens = 0
        var projectedDecodeTokens = 0
        var projectedSteps = 0
        var projectedMixedSteps = 0
        var projectedDecodeSteps: [CBv2DecodeStepShape: Int] = [:]
        var terminalTradeoff: CBv2FirstTokenScheduledWork.TerminalTradeoff?
        // A waiter that fits beside a narrower verify may already be done when
        // the ceiling trace seats it. Keep its minimum decode cost reduction.
        var earlyFinishes: [CBv2RequestID: Int] = [:]
        // A prompt that finishes early can join the following decode batches
        // until the ceiling trace catches up to its prompt assignment.
        var earlyDecoders: [CBv2RequestID: (remaining: Int, deficit: Int)] = [:]
        var projectedCapacityOperations: [CBv2ProjectedCapacityOperation] = []
        // The live count already settles the launched step's plan.
        var projectedDecodeOnlyStepsOwed = decodeOnlyStepsOwed
        let decodeStepsBetweenChunks = max(0, config.decodeStepsBetweenPrefillChunks)

        /// The interleave bookkeeping at the end of `plan()`, for `steps`
        /// identical steps; more than one only for decode-only stretches.
        func settleInterleave(hasDecodeRows: Bool, promptRows: Int, steps: Int = 1) {
            if !hasDecodeRows {
                projectedDecodeOnlyStepsOwed = 0
            } else if promptRows > 0 {
                projectedDecodeOnlyStepsOwed = decodeStepsBetweenChunks
            } else {
                projectedDecodeOnlyStepsOwed = max(0, projectedDecodeOnlyStepsOwed - steps)
            }
        }

        /// One step's decode rows advance together; record its shape once.
        func chargeDecodeSteps(rows: Int, width: Int, steps: Int, peakTokens: Int? = nil) -> Bool {
            var shape = CBv2DecodeStepShape(rows: rows, width: width)
            shape.peakTokens = peakTokens
            guard rows > 0, width > 0, steps > 0,
                let next = Self.projectionAdd(projectedDecodeSteps[shape, default: 0], steps)
            else {
                return false
            }
            projectedDecodeSteps[shape] = next
            return true
        }

        let slicing = mixedPrefillLayers > 0 && config.maxConcurrentRequests > 1
        let snapshot = running + waiting
        let hasPeerPrompt =
            slicing
            && snapshot.contains {
                $0.id != id && !$0.isPaused && !$0.cancelRequested
                    && $0.numComputedTokens < $0.request.promptTokens.count
            }
        let drafts =
            speculationDraftTokenUpperBound
            ?? (speculationPlanner == nil ? 0 : CBv2MTPConfig.testedMaxDraftTokens)
        let verifyWidth = Self.projectionAdd(1, max(0, drafts))
        var launchedDecodeWidth = 0
        // A fixed decoder set with no stop conditions cannot shrink until a
        // row could have exhausted its output, even accepting every draft.
        let fixedDecoders =
            running.allSatisfy {
                $0.generatedTokenCount > 0 && !$0.isPaused && !$0.cancelRequested
                    && $0.request.stopTokens.isEmpty && $0.request.stopStrings.isEmpty
                    && $0.request.tokenConstraint == nil && $0.request.reasoningBudget == nil
            } && waiting.allSatisfy { $0.id == id || $0.request.maxTokens == 1 }
        let outputBudgets =
            fixedDecoders
            ? running.map { max(0, $0.request.maxTokens) - $0.generatedTokenCount } : []
        var possibleProgress = 0
        func minimumSurvivors(_ rows: Int) -> Int {
            guard projectedSteps > 0 else { return rows }
            return min(rows, outputBudgets.reduce(0) { $0 + ($1 > possibleProgress ? 1 : 0) })
        }

        // A sliced step prepays its decode-only spacing. Still simulate those
        // steps for cursor and capacity changes, but charge their time once.
        var prepaidSpacing = 0
        func chargeStep(_ assignments: [CBv2ProjectionAssignment], future: Bool = false) -> Bool {
            var prefillTokens = 0
            var decodeTokens = 0
            var decodeRows = 0
            var widestDecode = 0
            var sliceTurns = 0
            var samplesTarget = false
            for assignment in assignments {
                guard assignment.count > 0,
                    assignment.prefillCount >= 0,
                    assignment.prefillCount <= assignment.count,
                    let nextPrefill = Self.projectionAdd(
                        prefillTokens, assignment.prefillCount),
                    let nextDecode = Self.projectionAdd(
                        decodeTokens, assignment.decodeCount)
                else {
                    return false
                }
                prefillTokens = nextPrefill
                decodeTokens = nextDecode
                if assignment.id == id {
                    samplesTarget =
                        assignment.count >= assignment.knownTokensBeforeStep
                        - assignment.startComputedTokens
                }
                if future, slicing, assignment.prefillCount > 0,
                    let rec = record(for: assignment.id)
                {
                    // Narrower live verifies can separate packed prompts or turn
                    // an earlier waiter into a decoder before a whole cell.
                    let start = assignment.startComputedTokens
                    let width = assignment.prefillCount
                    let grid = max(1, fixedPrefillChunkGrid ?? width)
                    let first = min(width, grid - start % grid)
                    let remaining = width - first
                    let turns = 1 + (CBv2PrefillLayerSlice.a3bLayerCount - 1) / mixedPrefillLayers
                    func cost(_ offset: Int, _ count: Int) -> Int {
                        guard count > 0 else { return 0 }
                        return canSlicePrefill(rec, start: offset, width: count, sharing: true)
                            ? turns : (hasPeerPrompt ? 1 : 0)
                    }
                    // Bound both a grouped assignment and its individual grid cells.
                    guard
                        let middle = Self.projectionMultiply(
                            remaining / grid, cost(start + first, grid)),
                        let edges = Self.projectionAdd(
                            cost(start, first), cost(start + first, remaining % grid)),
                        let split = Self.projectionAdd(middle, edges),
                        let total = Self.projectionAdd(sliceTurns, max(split, cost(start, width)))
                    else { return false }
                    sliceTurns = total
                }
                if assignment.decodeCount > 0 {
                    decodeRows += 1
                    widestDecode = max(widestDecode, assignment.decodeCount)
                }
            }
            var steps = 1
            if !future { launchedDecodeWidth = widestDecode }
            if sliceTurns > 0 {
                // Any turn may share with a full verify cohort, even on an idle
                // slot. Replace this step's predicted decode, don't add it twice.
                decodeRows = config.maxConcurrentRequests - 1
                guard let width = verifyWidth,
                    let holds = Self.projectionMultiply(
                        sliceTurns - (samplesTarget ? 1 : 0), decodeStepsBetweenChunks),
                    let total = Self.projectionAdd(sliceTurns, holds),
                    let perStep = Self.projectionMultiply(decodeRows, width),
                    let tokens = Self.projectionMultiply(perStep, total)
                else { return false }
                widestDecode = width
                steps = total
                decodeTokens = tokens
                prepaidSpacing = samplesTarget ? 0 : decodeStepsBetweenChunks
            } else if future, prepaidSpacing > 0 {
                if projectedDecodeOnlyStepsOwed > 0, prefillTokens == 0,
                    decodeRows < config.maxConcurrentRequests
                {
                    prepaidSpacing -= 1
                    return true
                }
                prepaidSpacing = 0
            }
            var peakTokens: Int?
            if future, sliceTurns == 0, decodeRows > 1,
                mirrorsSpeculationDepth, let ceiling = speculationDepthCeiling,
                speculationPlanner != nil, let width = verifyWidth,
                !snapshot.contains(where: { $0.request.multimodal != nil }),
                assignments.allSatisfy({ $0.decodeCount == 0 || $0.decodeCount == widestDecode }),
                widestDecode > 1, ceiling(decodeRows) < widestDecode - 1
            {
                var peak = 0
                for size in max(1, minimumSurvivors(decodeRows)) ... decodeRows {
                    let reachable = 1 + min(widestDecode - 1, width - 1, max(0, ceiling(size)))
                    guard let area = Self.projectionMultiply(size, reachable) else { return false }
                    peak = max(peak, area)
                }
                decodeTokens = peak
                peakTokens = peak
            }
            if future, !earlyDecoders.isEmpty {
                guard let width = verifyWidth else { return false }
                for (key, early) in earlyDecoders {
                    let remaining = early.remaining
                    let count = min(width, remaining)
                    // Either the row waits or the previous verify surrendered
                    // this much work. Apply that saving only once.
                    let additional = max(0, count - early.deficit)
                    guard let total = Self.projectionAdd(decodeTokens, additional) else {
                        return false
                    }
                    decodeTokens = total
                    widestDecode = max(widestDecode, count)
                    decodeRows += 1
                    peakTokens = nil
                    if assignments.contains(where: { $0.id == key }) || remaining == 1 {
                        earlyDecoders.removeValue(forKey: key)
                    } else {
                        earlyDecoders[key] = (remaining - 1, 0)
                    }
                }
            }
            guard !assignments.isEmpty,
                let nextPrefill = Self.projectionAdd(
                    projectedPrefillTokens, prefillTokens),
                let nextDecode = Self.projectionAdd(
                    projectedDecodeTokens, decodeTokens),
                let nextSteps = Self.projectionAdd(projectedSteps, steps)
            else {
                return false
            }
            if decodeRows > 0 {
                guard
                    chargeDecodeSteps(
                        rows: decodeRows, width: widestDecode, steps: steps, peakTokens: peakTokens)
                else { return false }
            }
            projectedPrefillTokens = nextPrefill
            projectedDecodeTokens = nextDecode
            if steps == 1, decodeRows == running.count, minimumSurvivors(decodeRows) == decodeRows,
                !future
                    || (verifyWidth ?? .max) <= config.maxBatchedTokensPerStep / max(1, decodeRows)
            {
                possibleProgress = Self.projectionAdd(possibleProgress, widestDecode) ?? .max
            } else if let width = verifyWidth,
                let growth = Self.projectionMultiply(steps, max(width, widestDecode))
            {
                possibleProgress = Self.projectionAdd(possibleProgress, growth) ?? .max
            } else {
                possibleProgress = .max
            }
            projectedSteps = nextSteps
            if prefillTokens > 0, decodeTokens > 0 {
                guard let nextMixed = Self.projectionAdd(projectedMixedSteps, max(1, sliceTurns))
                else {
                    return false
                }
                projectedMixedSteps = nextMixed
            }
            return true
        }

        /// `steps` plain-decode steps, each advancing every one of `rows`.
        func chargeDecodeStretch(rows: Int, steps: Int) -> Bool {
            possibleProgress = .max
            guard rows > 0, steps > 0,
                let tokens = Self.projectionMultiply(rows, steps),
                let nextDecode = Self.projectionAdd(projectedDecodeTokens, tokens),
                let nextSteps = Self.projectionAdd(projectedSteps, steps),
                chargeDecodeSteps(rows: rows, width: 1, steps: steps)
            else {
                return false
            }
            projectedDecodeTokens = nextDecode
            projectedSteps = nextSteps
            return true
        }

        var rows: [CBv2RequestID: CBv2ProjectionRow] = [:]
        func boundedProjection() -> CBv2FirstTokenWorkProjection {
            // A smaller live draft can also seat a peer the ceiling plan never
            // visits. Price its remaining cells without predicting queue order.
            if hasPeerPrompt {
                for rec in snapshot where rec.id != id && !rec.isPaused && !rec.cancelRequested {
                    guard let peer = rows[rec.id], peer.computedTokens < peer.promptTokens else {
                        continue
                    }
                    let count = peer.promptTokens - peer.computedTokens
                    let held =
                        peer.computedTokens == rec.numComputedTokens
                        ? rec.prefillSlice?.width ?? 0 : 0
                    guard
                        let assignment = projectionAssignment(id: rec.id, count: count, row: peer),
                        chargeStep([assignment], future: true),
                        held <= count,
                        held == count
                            || appendCapacityReservation(
                                id: rec.id, start: peer.computedTokens + held, count: count - held)
                    else { return .unbounded(reason: .projectionArithmetic) }
                }
            }
            if slicing {
                // A slow row can hold a slot while a survivor accepts every draft.
                // Include launched work, slot waits and holds even on whole fallback.
                guard let ceiling = verifyWidth,
                    let futureGrowth = Self.projectionMultiply(projectedSteps, ceiling),
                    let growth = Self.projectionAdd(
                        futureGrowth, max(0, launchedDecodeWidth - ceiling))
                else { return .unbounded(reason: .projectionArithmetic) }
                let width = max(ceiling, launchedDecodeWidth)
                // With a full decode cohort the sole cold waiter cannot own KV
                // until at least one decoder retires. Any decoder could go first.
                let waitsForSlot =
                    running.count == config.maxConcurrentRequests
                    && waiting.count == 1 && waiting.first?.id == id
                    && !unmaterializedPrefixAdoption && waiting.first?.prefixReusePlan == nil
                    && running.allSatisfy {
                        !$0.isPaused && !$0.cancelRequested && $0.generatedTokenCount > 0
                    }
                let serial =
                    running.isEmpty && inFlightAssignments.isEmpty
                    && waiting.allSatisfy { $0.id == id || $0.request.maxTokens == 1 }
                var targetPeak: [CBv2ProjectedCapacityOperation] = []
                if !serial {
                    projectedCapacityOperations.removeAll {
                        if case .release = $0 { return true }
                        if waitsForSlot, case .reserve(let r) = $0, r.id == id {
                            targetPeak.append($0)
                            return true
                        }
                        return false
                    }
                }
                for rec in snapshot where rec.id != id && !rec.isPaused && !rec.cancelRequested {
                    let generated = max(1, rec.generatedTokenCount)
                    guard rec.request.maxTokens > generated else { continue }
                    let remaining = rec.request.maxTokens - generated
                    let peak = min(growth, Self.projectionAdd(remaining, width - 1) ?? Int.max)
                    // The trace already retains one position per confirmed decode.
                    // Retired rows reached their output cap; their release was withheld.
                    let final = rows[rec.id]?.generatedTokens ?? rec.request.maxTokens
                    let count = peak - max(0, final - generated)
                    guard count > 0 else { continue }
                    let start = rec.request.promptTokens.count
                    let tokens = rec.capacityTokensForChunk(start: start, count: count)
                    let bytes =
                        rec.prefixReusePlan?.capacityBytesForChunk(start: start, count: count) ?? 0
                    if tokens > 0 || bytes > 0 {
                        projectedCapacityOperations.append(
                            .reserve(
                                .init(
                                    id: rec.id, additionalTokens: tokens, additionalBytes: bytes)))
                    }
                }
                if waitsForSlot {
                    for decoder in running {
                        projectedCapacityOperations.append(.beginAlternative)
                        projectedCapacityOperations.append(.release(decoder.id))
                        projectedCapacityOperations += targetPeak
                        projectedCapacityOperations.append(.endAlternative)
                    }
                }
            }
            var work = CBv2FirstTokenScheduledWork(
                prefillTokens: projectedPrefillTokens,
                decodeTokens: projectedDecodeTokens,
                scheduledSteps: projectedSteps,
                mixedSteps: projectedMixedSteps,
                decodeSteps: projectedDecodeSteps)
            work.terminalTradeoff = terminalTradeoff
            return .bounded(work: work, capacityOperations: projectedCapacityOperations)
        }

        for rec in snapshot {
            let assigned = inFlightByID[rec.id, default: 0]
            guard rec.numComputedTokens >= assigned else {
                return .unbounded(reason: .inconsistentTokenCursor)
            }
            let confirmedComputed = rec.numComputedTokens - assigned
            guard confirmedComputed >= 0, confirmedComputed <= rec.tokens.count else {
                return .unbounded(reason: .inconsistentTokenCursor)
            }
            // A pending sample without the launched assignment that owns it
            // cannot be placed on this projection's timeline.
            guard rec.pendingSamples == 0 || assigned > 0 else {
                return .unbounded(reason: .unownedPendingSample)
            }
            // Multimodal token counts are not a safe service-work proxy: image
            // spans can carry model-specific superlinear work, and block rows
            // chunk differently. Once such a row has sampled from its whole
            // prompt and is decode-ready, its work is ordinary decode.
            guard
                rec.cancelRequested || rec.multimodalBlocks.isEmpty
                    || confirmedComputed
                        >= max(rec.request.promptTokens.count, rec.tokens.count - 1)
            else {
                return .unbounded(reason: .multimodalWork)
            }
            rows[rec.id] = CBv2ProjectionRow(
                id: rec.id,
                promptTokens: rec.request.promptTokens.count,
                maxTokens: max(0, rec.request.maxTokens),
                isMultimodal: rec.request.multimodal != nil,
                requestAllowsCheckpoint: rec.canScheduleDemandedShortCheckpoint,
                checkpointTargetTokens: rec.request.prefixCheckpointTargetTokens,
                isPaused: rec.isPaused,
                cancelRequested: rec.cancelRequested,
                prefixReusePlan: rec.prefixReusePlan,
                fullSequenceCapacityTokens: rec.fullSequenceCapacityTokens,
                knownTokens: rec.tokens.count,
                computedTokens: confirmedComputed,
                generatedTokens: rec.generatedTokenCount,
                demandedCheckpointContinuation: rec.demandedCheckpointContinuation)
        }

        /// The live MTP plan's depth ceiling for a step with `decodeRows`
        /// decode-ready rows. Media rows can leave the planner's batch count,
        /// so any media row keeps the conservative configured `1+k` charge.
        func speculationDepthLimit(decodeRows: Int) -> Int? {
            guard mirrorsSpeculationDepth, speculationPlanner != nil,
                let ceiling = speculationDepthCeiling,
                !rows.values.contains(where: \.isMultimodal)
            else {
                return nil
            }
            guard decodeRows > 0 else { return 0 }
            let minimum = max(1, minimumSurvivors(decodeRows))
            return (minimum ... decodeRows).reduce(0) { max($0, ceiling($1)) }
        }

        if unmaterializedPrefixAdoption {
            guard let plan = rows[id]?.prefixReusePlan,
                plan.capacityReservationTokens >= 0,
                plan.initialAdditionalCapacityBytes >= 0
            else {
                return .unbounded(reason: .invalidPrefixReservation)
            }
            projectedCapacityOperations.append(
                .reserve(
                    CBv2ProjectedCapacityReservation(
                        id: id,
                        additionalTokens: plan.capacityReservationTokens,
                        additionalBytes: plan.initialAdditionalCapacityBytes)))
        }

        var runningIDs = running.map(\.id)
        var waitingIDs = waiting.map(\.id)
        let claimGrid =
            (config.finishingPromptsClaimUnderFixedGrid || projectsCheckpointGrid
                || mixedPrefillLayers > 0)
                && disarmsSoloStripe
                && prefillChunkAlignment == nil
            ? fixedPrefillChunkGrid.flatMap { $0 > 0 ? $0 : nil } : nil
        var claim = claimGrid == nil ? nil : fixedGridFinishingClaimID
        var passes: [CBv2RequestID: Int] = claimGrid == nil ? [:] : finishingClaimsPassed
        func supportsGridPreview(_ rec: CBv2ScheduledRequest) -> Bool {
            guard let plan = rec.prefixReusePlan else { return true }
            // Both recurrent tiers resume at the confirmed cursor. No forced
            // stride or replay boundary can cut the next projected cell.
            return plan.strategy == .direct && plan.recurrentChunkSize == nil
                && plan.replayStart == plan.matchedBoundary
                && plan.matchedBoundary <= rec.numComputedTokens - inFlightByID[rec.id, default: 0]
        }
        if claimGrid != nil {
            // A deferred block owns first priority. Do not spend a pending
            // claim or predict a release from external admission backpressure.
            guard deferredBlockRequestID == nil, !admissionHeld,
                inFlightByID.count == inFlightAssignments.count,
                inFlightByID.keys.allSatisfy({ runningIDs.contains($0) }),
                (running + waiting).allSatisfy({
                    supportsGridPreview($0) && $0.request.multimodal == nil
                        && $0.multimodalBlocks.isEmpty && $0.recurrentChunkWaits < 3
                        && $0.tokens.count >= $0.request.promptTokens.count
                        && ($0.tokens.count == $0.request.promptTokens.count
                            || $0.numComputedTokens >= $0.request.promptTokens.count)
                }), waiting.allSatisfy({ $0.pendingSamples == 0 && $0.generatedTokenCount == 0 })
            else { return .unbounded(reason: .unsupportedScheduler) }
        }

        func wholeCell(_ row: CBv2ProjectionRow, grid: Int) -> Bool {
            // Warm rows may run normally but cannot take a finishing claim.
            row.prefixReusePlan == nil
                && Self.fitsFixedGridCell(
                    start: row.computedTokens, end: row.promptTokens,
                    remaining: row.knownTokens - row.computedTokens, grid: grid)
        }

        func midPrompt(_ key: CBv2RequestID) -> Bool {
            guard let row = rows[key] else { return false }
            return !row.isPaused && !row.cancelRequested && row.computedTokens > 0
                && row.remainingKnownTokens != 1
        }

        func capacityReservation(
            id reservationID: CBv2RequestID,
            start: Int,
            count: Int
        ) -> CBv2ProjectedCapacityReservation? {
            guard let row = rows[reservationID], start >= 0, count > 0 else {
                return nil
            }
            let tokens = CBv2ScheduledRequest.capacityTokensForChunk(
                start: start, count: count, plan: row.prefixReusePlan,
                fullSequenceTokens: row.fullSequenceCapacityTokens)
            let bytes =
                row.prefixReusePlan?.capacityBytesForChunk(start: start, count: count)
                ?? 0
            guard tokens >= 0, bytes >= 0 else { return nil }
            return CBv2ProjectedCapacityReservation(
                id: reservationID,
                additionalTokens: tokens,
                additionalBytes: bytes)
        }

        func appendCapacityReservation(
            id reservationID: CBv2RequestID,
            start: Int,
            count: Int
        ) -> Bool {
            guard
                let reservation = capacityReservation(
                    id: reservationID, start: start, count: count)
            else {
                return false
            }
            if reservation.additionalTokens > 0 || reservation.additionalBytes > 0 {
                projectedCapacityOperations.append(.reserve(reservation))
            }
            return true
        }

        func appendOptionalCapacityReservation(
            id reservationID: CBv2RequestID,
            start: Int,
            count: Int
        ) -> Bool {
            guard
                let reservation = capacityReservation(
                    id: reservationID, start: start, count: count)
            else {
                return false
            }
            if reservation.additionalTokens > 0 || reservation.additionalBytes > 0 {
                projectedCapacityOperations.append(.reserveIfAvailable(reservation))
            }
            return true
        }

        func appendCapacityUnreservation(
            id reservationID: CBv2RequestID,
            start: Int,
            count: Int
        ) -> Bool {
            guard
                let reservation = capacityReservation(
                    id: reservationID, start: start, count: count)
            else {
                return false
            }
            if reservation.additionalTokens > 0 || reservation.additionalBytes > 0 {
                projectedCapacityOperations.append(.unreserve(reservation))
            }
            return true
        }

        func projectionAssignment(
            id assignmentID: CBv2RequestID,
            count: Int,
            row: CBv2ProjectionRow
        ) -> CBv2ProjectionAssignment? {
            guard count > 0,
                row.computedTokens >= 0,
                row.promptTokens >= 0
            else {
                return nil
            }
            // A replay assignment can cross the prompt/decode boundary.
            // Split its token charge at that exact cursor even though it is
            // one rectangular engine assignment and one scheduler step.
            let remainingPrompt = max(
                0, row.promptTokens - row.computedTokens)
            return CBv2ProjectionAssignment(
                id: assignmentID,
                count: count,
                startComputedTokens: row.computedTokens,
                knownTokensBeforeStep: row.knownTokens,
                prefillCount: min(count, remainingPrompt))
        }

        func removeTerminatedRows() {
            let terminated = Set(
                rows.values.compactMap { row -> CBv2RequestID? in
                    row.cancelRequested || row.generatedTokens >= row.maxTokens ? row.id : nil
                })
            guard !terminated.isEmpty else { return }
            runningIDs.removeAll { terminated.contains($0) }
            waitingIDs.removeAll { terminated.contains($0) }
            for terminatedID in terminated {
                rows.removeValue(forKey: terminatedID)
                projectedCapacityOperations.append(.release(terminatedID))
            }
        }

        /// The engine may launch one pure-decode successor before finalizing
        /// the current samples. When a full running set keeps the target in
        /// waiting, that successor cannot include the target and still runs
        /// even if current finalization retires one of its rows. Charge the
        /// whole one-step-late batch; leaving surviving rows unadvanced is
        /// conservative and avoids depending on speculative acceptance.
        func chargeTerminalChainedStepIfNeeded(
            sampledIDs: [CBv2RequestID],
            allowsChainedSuccessor: Bool
        ) -> Bool {
            guard waitingIDs.contains(id),
                runningIDs.count >= config.maxConcurrentRequests,
                allowsChainedSuccessor
            else {
                return true
            }
            let activeDecodeIDs = runningIDs.compactMap { runningID -> CBv2RequestID? in
                guard let row = rows[runningID],
                    !row.isPaused,
                    !row.cancelRequested,
                    row.remainingKnownTokens == 1
                else {
                    return nil
                }
                return runningID
            }
            guard !activeDecodeIDs.isEmpty,
                runningIDs.allSatisfy({ runningID in
                    guard let row = rows[runningID] else { return false }
                    return row.isPaused
                        || (!row.cancelRequested && row.remainingKnownTokens == 1)
                }),
                claimGrid == nil
                    ? activeDecodeIDs == sampledIDs
                    : activeDecodeIDs.count == sampledIDs.count
                        && Set(activeDecodeIDs) == Set(sampledIDs),
                activeDecodeIDs.contains(where: { runningID in
                    guard let row = rows[runningID] else { return false }
                    return row.generatedTokens >= row.maxTokens
                })
            else {
                return true
            }
            // The optional successor can be skipped. Its cost allowance
            // cannot discharge mandatory decode spacing in a claim forecast.
            if claimGrid != nil && config.finishingPromptsClaimUnderFixedGrid
                && projectedDecodeOnlyStepsOwed > 0
            {
                return false
            }

            for runningID in activeDecodeIDs {
                guard let row = rows[runningID],
                    appendOptionalCapacityReservation(
                        id: runningID,
                        start: row.computedTokens,
                        count: 1)
                else {
                    return false
                }
            }
            guard chargeDecodeStretch(rows: activeDecodeIDs.count, steps: 1) else {
                return false
            }
            if claimGrid == nil { settleInterleave(hasDecodeRows: true, promptRows: 0) }
            return true
        }

        /// Apply one executed assignment. Speculative decode may assign more
        /// slots than known inputs; only one output is credited, the minimum
        /// target-authoritative progress, while all assigned work is charged.
        func applyExecutedAssignment(
            id assignedID: CBv2RequestID,
            count: Int,
            startComputedTokens: Int,
            knownTokensBeforeStep: Int
        ) -> Bool? {
            guard var row = rows[assignedID] else { return false }
            guard startComputedTokens >= 0,
                knownTokensBeforeStep >= startComputedTokens,
                count > 0
            else {
                return nil
            }
            let remaining = knownTokensBeforeStep - startComputedTokens
            if count < remaining {
                guard let computed = Self.projectionAdd(startComputedTokens, count) else {
                    return nil
                }
                row.computedTokens = computed
                rows[assignedID] = row
                return false
            }
            guard remaining > 0 else { return nil }
            // A 1+k speculative assignment reserves every target-write slot,
            // but this conservative service path credits only the guaranteed
            // first target token. Mirror finalize-time rollback for the
            // rejected suffix so repeated rounds do not accumulate impossible
            // live KV. The full width remains charged at the step peak because
            // its reserve operation precedes this temporal unreserve.
            let rejectedSpeculativeSuffix = count - remaining
            if rejectedSpeculativeSuffix > 0 {
                guard
                    appendCapacityUnreservation(
                        id: assignedID,
                        start: startComputedTokens + remaining,
                        count: rejectedSpeculativeSuffix)
                else {
                    return nil
                }
            }
            row.computedTokens = knownTokensBeforeStep
            if !row.cancelRequested {
                guard let generated = Self.projectionAdd(row.generatedTokens, 1),
                    let known = Self.projectionAdd(row.knownTokens, 1)
                else {
                    return nil
                }
                row.generatedTokens = generated
                row.knownTokens = known
            }
            rows[assignedID] = row
            return assignedID == id && !row.cancelRequested
        }

        // Place the currently launched step first. Scheduler records already
        // contain its optimistic advances; reconstructing from the confirmed
        // cursor prevents those assignments from being treated as free.
        if !inFlightAssignments.isEmpty {
            var targetSampled = false
            var sampledIDs: [CBv2RequestID] = []
            var projectedAssignments: [CBv2ProjectionAssignment] = []
            projectedAssignments.reserveCapacity(inFlightAssignments.count)
            for assignment in inFlightAssignments {
                guard let row = rows[assignment.id], row.remainingKnownTokens > 0 else {
                    return .unbounded(reason: .invalidInFlightAssignment)
                }
                guard
                    let projectedAssignment = projectionAssignment(
                        id: assignment.id,
                        count: assignment.numTokens,
                        row: row)
                else {
                    return .unbounded(reason: .invalidProjectionAssignment)
                }
                projectedAssignments.append(projectedAssignment)
                if assignment.numTokens >= row.remainingKnownTokens {
                    sampledIDs.append(assignment.id)
                }
                guard
                    let sampled = applyExecutedAssignment(
                        id: assignment.id,
                        count: assignment.numTokens,
                        startComputedTokens: row.computedTokens,
                        knownTokensBeforeStep: row.knownTokens)
                else {
                    return .unbounded(reason: .invalidProjectionTransition)
                }
                targetSampled = targetSampled || sampled
            }
            guard chargeStep(projectedAssignments) else {
                return .unbounded(reason: .projectionArithmetic)
            }
            if targetSampled {
                return boundedProjection()
            }
            guard
                chargeTerminalChainedStepIfNeeded(
                    sampledIDs: sampledIDs,
                    allowsChainedSuccessor: inFlightAllowsChainedSuccessor)
            else {
                return .unbounded(reason: .chainedStepUnprojectable)
            }
            removeTerminatedRows()
        } else {
            removeTerminatedRows()
        }

        // A request can carry very large output budgets. Decode-only full-slot
        // stretches are jumped exactly below; this guard bounds adversarial
        // prompt/chunk shapes so projection itself cannot monopolize the
        // engine queue. Failing closed is safer than returning a partial sum.
        let maxProjectionIterations = 32_768
        var iterations = 0

        while rows[id] != nil {
            iterations += 1
            guard iterations <= maxProjectionIterations else {
                return .unbounded(reason: .iterationLimit)
            }

            if claimGrid != nil {
                passes = passes.filter { key, _ in
                    runningIDs.contains(key) && rows[key]?.remainingKnownTokens != 1
                }
                if let key = claim, !waitingIDs.contains(key) { claim = nil }
                guard runningIDs.allSatisfy({ (rows[$0]?.remainingKnownTokens ?? 0) > 0 }) else {
                    return .unbounded(reason: .invalidProjectionTransition)
                }
            }
            // Exact acceleration for the common "all slots are decode/paused,
            // target waits" stretch. Every active plain-decode row gets one
            // token per step when the step budget can seat all of them.
            // A zero-depth gate holds across the jump only if the cohort cannot
            // shrink early or every smaller cohort is also plain decode.
            if claim == nil, waitingIDs.contains(id),
                runningIDs.count >= config.maxConcurrentRequests
            {
                let activeDecodeIDs = runningIDs.filter { runningID in
                    guard let row = rows[runningID], !row.isPaused else { return false }
                    return row.remainingKnownTokens == 1
                }
                let allRunningDecodeOrPaused = runningIDs.allSatisfy { runningID in
                    guard let row = rows[runningID] else { return false }
                    return row.isPaused || row.remainingKnownTokens == 1
                }
                let stable = fixedDecoders && projectedSteps == 0
                if !activeDecodeIDs.isEmpty,
                    speculationPlanner == nil
                        || (speculationDepthLimit(decodeRows: activeDecodeIDs.count) == 0
                            && (stable
                                || (1 ..< activeDecodeIDs.count).allSatisfy {
                                    speculationDepthCeiling?($0) == 0
                                })),
                    allRunningDecodeOrPaused,
                    activeDecodeIDs.count <= config.maxBatchedTokensPerStep
                {
                    let jump =
                        activeDecodeIDs.compactMap { runningID -> Int? in
                            guard let row = rows[runningID] else { return nil }
                            return row.maxTokens - row.generatedTokens
                        }.min() ?? 0
                    guard jump > 0 else {
                        return .unbounded(reason: .projectionArithmetic)
                    }
                    for runningID in activeDecodeIDs {
                        guard var row = rows[runningID],
                            appendCapacityReservation(
                                id: runningID,
                                start: row.computedTokens,
                                count: jump),
                            let generated = Self.projectionAdd(row.generatedTokens, jump),
                            let known = Self.projectionAdd(row.knownTokens, jump),
                            let computed = Self.projectionAdd(row.computedTokens, jump)
                        else {
                            return .unbounded(reason: .invalidProjectionTransition)
                        }
                        row.generatedTokens = generated
                        row.knownTokens = known
                        row.computedTokens = computed
                        rows[runningID] = row
                    }
                    guard chargeDecodeStretch(rows: activeDecodeIDs.count, steps: jump) else {
                        return .unbounded(reason: .projectionArithmetic)
                    }
                    settleInterleave(hasDecodeRows: true, promptRows: 0, steps: jump)
                    guard
                        chargeTerminalChainedStepIfNeeded(
                            sampledIDs: activeDecodeIDs,
                            allowsChainedSuccessor: true)
                    else {
                        return .unbounded(reason: .chainedStepUnprojectable)
                    }
                    removeTerminatedRows()
                    continue
                }
            }

            let baseBudget = max(config.maxBatchedTokensPerStep, prefillChunkAlignment ?? 0)
            let liveRunningIDs = runningIDs.filter { runningID in
                guard let row = rows[runningID] else { return false }
                return !row.cancelRequested && row.remainingKnownTokens > 0
            }
            let soloStripe: (id: CBv2RequestID, tokens: Int)? = {
                guard claimGrid == nil, let stripe = config.soloPrefillStripeTokens,
                    stripe > config.prefillChunkSize
                else {
                    return nil
                }
                let candidateID: CBv2RequestID?
                if liveRunningIDs.count + waitingIDs.count == 1 {
                    candidateID = liveRunningIDs.first ?? waitingIDs.first
                } else if liveRunningIDs.count <= 1,
                    !liveRunningIDs.contains(where: { runningID in
                        guard let row = rows[runningID] else { return false }
                        return !row.isPaused && row.remainingKnownTokens == 1
                    })
                {
                    candidateID = liveRunningIDs.first ?? waitingIDs.first
                } else {
                    candidateID = nil
                }
                guard let candidateID, let candidate = rows[candidateID],
                    !candidate.isPaused,
                    !candidate.cancelRequested,
                    candidate.remainingKnownTokens > 1
                else {
                    return nil
                }
                guard
                    let selectedStripe = config.resolvedSoloPrefillStripeTokens(
                        isMultimodal: candidate.isMultimodal)
                else { return nil }
                return (candidateID, selectedStripe)
            }()

            var budget = max(baseBudget, soloStripe?.tokens ?? 0)
            var totalAssignedTokens = 0
            var prefillTokensAssigned = 0
            var midPrefillAssigned = 0
            var assignments: [CBv2ProjectionAssignment] = []

            let decodeReadyIDs = runningIDs.filter { runningID in
                guard let row = rows[runningID] else { return false }
                return !row.isPaused && !row.cancelRequested
                    && row.remainingKnownTokens == 1
            }
            let decodeReadyRows = decodeReadyIDs.count
            let hasDecodeWork = decodeReadyRows > 0
            // A held plan runs its decode rows and no prompt work.
            let promptWorkHeld = hasDecodeWork && projectedDecodeOnlyStepsOwed > 0
            var promptRowsAssigned = 0
            let speculationLimit = speculationDepthLimit(decodeRows: decodeReadyRows)
            let prefillCap = hasDecodeWork ? mixedStepPrefillTokenCap.map { max(0, $0) } : nil

            func prefillHeadroom() -> Int {
                guard let prefillCap else { return .max }
                return max(0, prefillCap - prefillTokensAssigned)
            }

            /// `plan()`'s grid cell. A row with multimodal blocks reaches
            /// planning only decode-ready (`multimodalWork` above), where no
            /// cell exists.
            func gridCell(for row: CBv2ProjectionRow) -> Int? {
                Self.prefillGridCell(
                    alignment: prefillChunkAlignment, start: row.computedTokens,
                    promptTokens: row.promptTokens, end: row.knownTokens,
                    plan: row.prefixReusePlan, hasBlocks: false)
            }

            func chunkCap(for rowID: CBv2RequestID) -> Int {
                if let row = rows[rowID], let cell = gridCell(for: row) { return cell }
                if let grid = claimGrid {
                    return max(grid, config.plainPrefillChunkSize(hasBidirectionalBlocks: false))
                }
                return rows[rowID]?.prefixReusePlan?.recurrentChunkSize
                    ?? (soloStripe?.id == rowID ? soloStripe!.tokens : config.prefillChunkSize)
            }

            func prefixClamp(
                row: inout CBv2ProjectionRow,
                proposed: Int
            ) -> Int {
                let range = config.demandedCheckpointRange(
                    promptTokens: row.promptTokens, hintTokens: row.checkpointTargetTokens,
                    computedTokens: row.computedTokens, proposed: proposed,
                    armedSoloStripeTokens: soloStripe?.id == row.id ? soloStripe?.tokens : nil,
                    hasPrefixReuse: row.prefixReusePlan != nil,
                    requestAllowsCheckpoint: row.requestAllowsCheckpoint,
                    continuation: row.demandedCheckpointContinuation)
                let count =
                    row.prefixReusePlan?.clampedChunk(
                        start: row.computedTokens,
                        proposed: range.count) ?? range.count
                row.demandedCheckpointContinuation = count == range.count ? range.continuation : nil
                return count
            }

            var gridUsed = false
            var claimedID: CBv2RequestID?
            // The first grid row may exceed residual budget. Later rows
            // must fit a boundary or the entire prompt tail.
            func gridCount(_ row: CBv2ProjectionRow, proposed: Int, grid: Int) -> Int {
                Self.fixedGridCount(
                    start: row.computedTokens, end: row.promptTokens, proposed: proposed,
                    grid: grid, assigned: &gridUsed)
            }

            func armHead(_ key: CBv2RequestID) {
                guard config.finishingPromptsClaimUnderFixedGrid,
                    let grid = claimGrid, claimedID == nil, claim == nil,
                    let head = rows[key], !head.isPaused, !head.cancelRequested,
                    wholeCell(head, grid: grid),
                    runningIDs.filter(midPrompt).allSatisfy({
                        passes[$0, default: 0] < Self.maxFinishingClaimsPerPartialPrefill
                    })
                else { return }
                claim = key
            }

            if let grid = claimGrid, claim != nil {
                // A speculative width can change which rows fit after the
                // reserve. Never forecast that order from an upper bound.
                guard !hasDecodeWork || speculationPlanner == nil || speculationLimit == 0 else {
                    return .unbounded(reason: .unsupportedScheduler)
                }
                if let key = claim, !promptWorkHeld {
                    claim = nil
                    if let index = waitingIDs.firstIndex(of: key), var row = rows[key],
                        !row.isPaused, !row.cancelRequested,
                        runningIDs.count < config.maxConcurrentRequests,
                        wholeCell(row, grid: grid),
                        row.remainingKnownTokens <= budget - decodeReadyRows
                    {
                        let passed = runningIDs.filter(midPrompt)
                        let count = row.remainingKnownTokens
                        guard
                            passed.allSatisfy({
                                passes[$0, default: 0] < Self.maxFinishingClaimsPerPartialPrefill
                            }),
                            let assignment = projectionAssignment(id: key, count: count, row: row)
                        else { return .unbounded(reason: .invalidProjectionTransition) }
                        // First mandatory reservation in the common capacity
                        // trace; a refusal invalidates this whole forecast.
                        assignments.append(assignment)
                        row.computedTokens = row.promptTokens
                        rows[key] = row
                        waitingIDs.remove(at: index)
                        runningIDs.append(key)
                        budget -= count
                        totalAssignedTokens = count
                        prefillTokensAssigned = count
                        promptRowsAssigned = 1
                        gridUsed = true
                        claimedID = key
                        for displaced in passed { passes[displaced, default: 0] += 1 }
                    }
                }
            }

            // RUNNING first, preserving authoritative scheduler order; a
            // grid plan takes decode rows before prompt rows.
            let visitOrder =
                prefillChunkAlignment == nil
                ? runningIDs
                : runningIDs.filter { rows[$0]?.remainingKnownTokens == 1 }
                    + runningIDs.filter { rows[$0]?.remainingKnownTokens != 1 }
            for runningID in visitOrder {
                if budget <= 0 && (claimGrid == nil || gridUsed) { break }
                if runningID == claimedID { continue }
                guard var row = rows[runningID],
                    !row.isPaused,
                    !row.cancelRequested
                else {
                    continue
                }
                let remaining = row.remainingKnownTokens
                guard remaining > 0 else { continue }
                let isPrefill = remaining > 1
                if budget <= 0 && !isPrefill { continue }
                if isPrefill, midPrefillAssigned >= 1 || promptWorkHeld {
                    continue
                }

                var count: Int
                if isPrefill, let cell = gridCell(for: row) {
                    // `plan()` runs the cell whole or defers it to a first
                    // claim, which this projection does not model.
                    guard cell <= budget, cell <= prefillHeadroom() else {
                        return .unbounded(reason: .prefixGeometryBlocked)
                    }
                    count = cell
                } else if isPrefill, let grid = claimGrid {
                    guard prefillHeadroom() > 0 else { continue }
                    guard row.knownTokens == row.promptTokens else {
                        return .unbounded(reason: .unsupportedScheduler)
                    }
                    let proposed = min(
                        remaining, chunkCap(for: runningID), budget, prefillHeadroom())
                    count = gridCount(row, proposed: proposed, grid: grid)
                    if count > 0, let rec = record(for: runningID),
                        rec.numComputedTokens == row.computedTokens, let slice = rec.prefillSlice
                    {
                        count = slice.width
                    }
                } else if isPrefill {
                    count = min(remaining, chunkCap(for: runningID), budget)
                    if prefillCap != nil {
                        let headroom = prefillHeadroom()
                        guard headroom > 0 else { continue }
                        count = min(count, headroom)
                    }
                    count = prefixClamp(row: &row, proposed: count)
                    if count == 0, row.prefixReusePlan?.recurrentChunkSize != nil {
                        // The live scheduler may cold-restart after bounded
                        // geometry waits. A prefix-only bound would underprice
                        // that fallback, so this projection must fail closed.
                        return .unbounded(reason: .prefixGeometryBlocked)
                    }
                } else {
                    // The live MTP planner mutates controller/round state and
                    // cannot be called from this pure projection. Charge its
                    // configured 1+k ceiling (at most the tested width), with
                    // the scheduler's exact plain-decode fallback when that
                    // width does not fit the remaining step budget. A mirrored
                    // depth gate can only lower the ceiling, to zero at most.
                    if speculationPlanner != nil, speculationLimit != 0 {
                        guard let upperBound = speculationDraftTokenUpperBound else {
                            return .unbounded(reason: .speculationBoundMissing)
                        }
                        guard
                            let speculativeWidth = Self.projectionAdd(
                                1, min(max(0, upperBound), speculationLimit ?? .max))
                        else {
                            return .unbounded(reason: .projectionArithmetic)
                        }
                        // Custom planners without the MTP gates can offer the full width.
                        // A short ineligible row cannot constrain eligible peers.
                        let width =
                            speculationDepthCeiling == nil
                            ? speculativeWidth
                            : min(speculativeWidth, max(1, row.maxTokens - row.generatedTokens))
                        count = width <= budget ? width : 1
                    } else {
                        count = 1
                    }
                }
                guard count > 0 else { continue }

                guard
                    let assignment = projectionAssignment(
                        id: runningID,
                        count: count,
                        row: row)
                else {
                    return .unbounded(reason: .invalidProjectionAssignment)
                }
                assignments.append(assignment)
                guard let computed = Self.projectionAdd(row.computedTokens, count),
                    let assigned = Self.projectionAdd(totalAssignedTokens, count)
                else {
                    return .unbounded(reason: .projectionArithmetic)
                }
                row.computedTokens = computed
                rows[runningID] = row
                budget -= count
                totalAssignedTokens = assigned
                if isPrefill {
                    guard
                        let prefillAssigned = Self.projectionAdd(
                            prefillTokensAssigned, count)
                    else {
                        return .unbounded(reason: .projectionArithmetic)
                    }
                    prefillTokensAssigned = prefillAssigned
                    promptRowsAssigned += 1
                    if row.knownTokens - row.computedTokens > 1 {
                        midPrefillAssigned += 1
                    }
                }
            }

            // A running partial can consume the entire budget or final slot.
            // The scheduler still examines the first unpaused waiter here.
            if claimGrid != nil, midPrefillAssigned >= 1,
                let head = waitingIDs.first(where: { rows[$0]?.isPaused == false })
            {
                armHead(head)
            }
            // WAITING admission. Cancel-pending rows are absent from this
            // projection because the engine processes cancellation before its
            // next plan. Paused waiters are skipped but retain queue position.
            var waitingIndex = 0
            while budget > 0 || (claimGrid != nil && !gridUsed),
                runningIDs.count < config.maxConcurrentRequests,
                waitingIndex < waitingIDs.count
            {
                let waitingID = waitingIDs[waitingIndex]
                guard var row = rows[waitingID] else {
                    waitingIDs.remove(at: waitingIndex)
                    continue
                }
                if row.isPaused {
                    waitingIndex += 1
                    continue
                }
                guard !promptWorkHeld else { break }
                // As `plan()`: past the one partial slot, only a text prompt
                // this step finishes is admitted.
                let partialCapFull = midPrefillAssigned >= 1
                if partialCapFull, !finishingPromptsMayPassPartialCap || row.isMultimodal {
                    if claimGrid != nil { armHead(waitingID) }
                    break
                }
                let admissionHeadroom = prefillHeadroom()
                guard admissionHeadroom > 0 else { break }

                let normalHeadroom =
                    soloStripe?.id == waitingID
                    ? budget
                    : max(0, baseBudget - totalAssignedTokens)
                var count = min(
                    row.remainingKnownTokens,
                    chunkCap(for: waitingID),
                    budget,
                    normalHeadroom,
                    admissionHeadroom)
                if let cell = gridCell(for: row) {
                    // A cell that does not fit is deferred to a first claim.
                    guard count >= cell else { return .unbounded(reason: .prefixGeometryBlocked) }
                    count = cell
                } else if let grid = claimGrid {
                    guard row.computedTokens < row.promptTokens, row.knownTokens == row.promptTokens
                    else {
                        return .unbounded(reason: .unsupportedScheduler)
                    }
                    count = gridCount(row, proposed: count, grid: grid)
                } else {
                    count = prefixClamp(row: &row, proposed: count)
                }
                if count == 0, row.prefixReusePlan?.recurrentChunkSize != nil {
                    return .unbounded(reason: .prefixGeometryBlocked)
                }
                guard count > 0 else { break }
                if partialCapFull, row.remainingKnownTokens - count > 1 {
                    waitingIndex += 1
                    continue
                }

                guard
                    let assignment = projectionAssignment(
                        id: waitingID,
                        count: count,
                        row: row)
                else {
                    return .unbounded(reason: .invalidProjectionAssignment)
                }
                assignments.append(assignment)
                guard let computed = Self.projectionAdd(row.computedTokens, count),
                    let assigned = Self.projectionAdd(totalAssignedTokens, count),
                    let prefillAssigned = Self.projectionAdd(prefillTokensAssigned, count)
                else {
                    return .unbounded(reason: .projectionArithmetic)
                }
                row.computedTokens = computed
                rows[waitingID] = row
                budget -= count
                totalAssignedTokens = assigned
                prefillTokensAssigned = prefillAssigned
                promptRowsAssigned += 1
                waitingIDs.remove(at: waitingIndex)
                runningIDs.append(waitingID)
                if row.knownTokens - row.computedTokens > 1 {
                    midPrefillAssigned += 1
                }
            }

            guard !assignments.isEmpty else {
                return .unbounded(reason: .noSchedulingProgress)
            }
            if claimedID != nil {
                // A preceding prompt tail can spend the apparent reserve.
                let decoded = Set(
                    assignments.compactMap { assignment in
                        assignment.decodeCount > 0 ? assignment.id : nil
                    })
                guard decodeReadyIDs.allSatisfy({ decoded.contains($0) }) else {
                    return .unbounded(reason: .invalidProjectionAssignment)
                }
            }
            for assignment in assignments {
                // A suspended cell owns its full width until it completes.
                if let rec = record(for: assignment.id), rec.prefillSlice != nil,
                    rec.numComputedTokens == assignment.startComputedTokens
                {
                    continue
                }
                guard
                    appendCapacityReservation(
                        id: assignment.id,
                        start: assignment.startComputedTokens,
                        count: assignment.count)
                else {
                    return .unbounded(reason: .invalidPrefixReservation)
                }
            }
            let survivors = minimumSurvivors(decodeReadyRows)
            guard chargeStep(assignments, future: true) else {
                return .unbounded(reason: .projectionArithmetic)
            }
            // Revisit the entire hidden queue prefix, even at zero residual.
            // Narrow verifies can expose several finishing prompts at once.
            if let grid = claimGrid, !slicing, !promptWorkHeld,
                hasDecodeWork || !earlyFinishes.isEmpty,
                midPrefillAssigned == 0 || finishingPromptsMayPassPartialCap
            {
                let decodes = assignments.filter { $0.decodeCount > 0 }
                let retired = min(decodes.count, decodeReadyRows - survivors)
                let slack = decodes.reduce(retired) { $0 + $1.decodeCount - 1 }
                let finalStep = assignments.contains {
                    $0.id == id && $0.count >= $0.knownTokensBeforeStep - $0.startComputedTokens
                }
                let shifted = assignments.filter {
                    $0.prefillCount > 0 && earlyFinishes[$0.id] != nil
                }
                let freed = shifted.reduce(0) { $0 + $1.prefillCount }
                let headroom =
                    prefillCap.map { max(0, $0 - (prefillTokensAssigned - freed)) } ?? .max
                let shiftedCost = shifted.compactMap { earlyFinishes.removeValue(forKey: $0.id) }
                    .min()
                var extra = 0
                var slots =
                    config.maxConcurrentRequests - runningIDs.count
                    + retired + shifted.count
                var hidden: [(CBv2ProjectionRow, Int)] = []
                var used = gridUsed && prefillTokensAssigned > freed
                for key in waitingIDs[waitingIndex...] {
                    guard slots > 0 else { break }
                    guard let peer = rows[key], !peer.isPaused else { continue }
                    // Retiring the last decoder also removes the mixed-step quota.
                    let room =
                        min(budget + freed + slack, survivors == 0 ? .max : headroom) - extra
                    guard room > 0 else { break }
                    let count = Self.fixedGridCount(
                        start: peer.computedTokens, end: peer.promptTokens,
                        proposed: min(room, chunkCap(for: key), peer.remainingKnownTokens),
                        grid: grid, assigned: &used)
                    guard count > 0 else { break }
                    extra += count
                    slots -= 1
                    hidden.append((peer, count))
                    if !finalStep, peer.id != id, count == peer.remainingKnownTokens {
                        // Only a later grid cell must fit the residual budget.
                        let cost = gridUsed ? min(shiftedCost ?? .max, max(0, extra - budget)) : 0
                        earlyFinishes[key] = min(earlyFinishes[key] ?? .max, cost)
                    }
                    if finalStep {
                        guard let total = Self.projectionAdd(projectedPrefillTokens, count) else {
                            return .unbounded(reason: .projectionArithmetic)
                        }
                        projectedPrefillTokens = total
                    }
                    if count < peer.remainingKnownTokens { break }
                }
                if !hidden.isEmpty {
                    projectedCapacityOperations.append(.beginAlternative)
                    if finalStep, let shiftedCost, shiftedCost > 0, hidden.count == 1,
                        extra > budget, wholeCell(hidden[0].0, grid: grid),
                        hidden[0].1 == hidden[0].0.remainingKnownTokens, waitingIDs.count == 1,
                        shifted.allSatisfy({ rows[$0.id]?.maxTokens == 1 })
                    {
                        // The peer needs room either now or on a previous step.
                        // A narrower batch need not save any shaped service.
                        let required = extra - budget
                        let stillNeeded = max(0, required - freed)
                        terminalTradeoff = .init(
                            prompt: extra, width: nil,
                            deficit: stillNeeded + min(shiftedCost, required - stillNeeded))
                    }
                    // With one decoder the entire deficit must come from it.
                    if shifted.isEmpty, decodes.count == 1, let decoder = decodes.first,
                        extra > budget,
                        extra <= prefillHeadroom()
                    {
                        let deficit = extra - budget
                        if finalStep, hidden.count == 1, assignments.count == 2,
                            projectedSteps == 1 || fixedDecoders,
                            running.contains(where: { $0.id == decoder.id }),
                            hidden[0].1 == hidden[0].0.remainingKnownTokens,
                            wholeCell(hidden[0].0, grid: grid), waitingIDs.count == 1,
                            deficit < decoder.decodeCount
                        {
                            terminalTradeoff = .init(
                                prompt: extra, width: decoder.decodeCount,
                                deficit: deficit)
                        }
                        guard
                            appendCapacityUnreservation(
                                id: decoder.id,
                                start: decoder.startComputedTokens + decoder.count - deficit,
                                count: deficit)
                        else { return .unbounded(reason: .invalidPrefixReservation) }
                    }
                    var mixedRoom = headroom
                    var prefix = 0
                    var unshiftedSlots = config.maxConcurrentRequests - runningIDs.count + retired
                    var releasedEarlier = false
                    for (peer, count) in hidden {
                        prefix += count
                        unshiftedSlots -= 1
                        if !releasedEarlier, shifted.count == 1, let earlier = shifted.first,
                            rows[earlier.id]?.maxTokens == 1,
                            prefix > budget + slack || unshiftedSlots < 0
                        {
                            projectedCapacityOperations.append(.release(earlier.id))
                            releasedEarlier = true
                        }
                        // Check the mixed prefix before releasing the decoders for
                        // the first cell that fits only in a prompt-only plan.
                        if count > mixedRoom {
                            for decoder in decodes {
                                projectedCapacityOperations.append(.release(decoder.id))
                            }
                            mixedRoom = .max
                        }
                        mixedRoom -= count
                        guard
                            appendCapacityReservation(
                                id: peer.id, start: peer.computedTokens, count: count)
                        else { return .unbounded(reason: .invalidPrefixReservation) }
                    }
                    projectedCapacityOperations.append(.endAlternative)
                }
                for (peer, count) in hidden
                where !finalStep && peer.id != id && peer.maxTokens > 1
                    && count == peer.remainingKnownTokens
                {
                    // An early sample can arm the hold here and after each
                    // intervening waiter, even if the ceiling plan packs them.
                    let gaps = waitingIDs[waitingIndex...].drop { $0 != peer.id }.prefix {
                        $0 != id
                    }.count
                    // If the next prompt turn is guaranteed to seat both the
                    // waiter and the target, its early decode shares the holds.
                    if gaps == 1, waitingIDs[waitingIndex] == peer.id, let target = rows[id],
                        wholeCell(target, grid: grid),
                        let throughHolds = Self.projectionAdd(
                            projectedSteps, decodeStepsBetweenChunks),
                        prefillCap == nil, promptRowsAssigned > 0,
                        runningIDs.count + 2 <= config.maxConcurrentRequests,
                        let width = verifyWidth,
                        width <= (baseBudget - count - target.remainingKnownTokens)
                            / max(1, runningIDs.count),
                        assignments.allSatisfy({
                            $0.decodeCount > 0
                                || $0.count >= $0.knownTokensBeforeStep - $0.startComputedTokens
                        }),
                        decodes.contains(where: { decoder in
                            guard let rec = record(for: decoder.id) else { return false }
                            return rec.request.stopTokens.isEmpty && rec.request.stopStrings.isEmpty
                                && rec.request.tokenConstraint == nil
                                && rec.request.reasoningBudget == nil
                                && (rec.request.maxTokens - rec.generatedTokenCount) / width
                                    > throughHolds
                        })
                    {
                        let deficit =
                            projectedSteps == 1 && hidden.count == 1
                            ? earlyFinishes[peer.id] ?? 0 : 0
                        earlyDecoders[peer.id] = (peer.maxTokens - 1, deficit)
                        guard
                            let growth = Self.projectionMultiply(
                                width, 1 + decodeStepsBetweenChunks),
                            appendCapacityReservation(
                                id: peer.id, start: peer.promptTokens,
                                count: min(growth, peer.maxTokens - 1))
                        else { return .unbounded(reason: .projectionArithmetic) }
                        continue
                    }
                    guard let width = verifyWidth,
                        let holds = Self.projectionMultiply(gaps, decodeStepsBetweenChunks),
                        let steps = Self.projectionAdd(1, holds),
                        let tokens = Self.projectionMultiply(width, steps),
                        let total = Self.projectionAdd(projectedDecodeTokens, tokens),
                        let elapsed = Self.projectionAdd(projectedSteps, steps),
                        chargeDecodeSteps(rows: 1, width: width, steps: steps),
                        appendCapacityReservation(
                            id: peer.id, start: peer.promptTokens, count: tokens)
                    else { return .unbounded(reason: .projectionArithmetic) }
                    projectedDecodeTokens = total
                    projectedSteps = elapsed
                }
            }
            settleInterleave(hasDecodeRows: hasDecodeWork, promptRows: promptRowsAssigned)

            // Finalize the whole projected step before testing the target.
            // Later queue rows admitted beside the target's final chunk are
            // already included in `totalAssignedTokens` above.
            var targetSampled = false
            var sampledIDs: [CBv2RequestID] = []
            for assignment in assignments {
                if assignment.count
                    >= assignment.knownTokensBeforeStep - assignment.startComputedTokens
                {
                    sampledIDs.append(assignment.id)
                }
                guard
                    let sampled = applyExecutedAssignment(
                        id: assignment.id,
                        count: assignment.count,
                        startComputedTokens: assignment.startComputedTokens,
                        knownTokensBeforeStep: assignment.knownTokensBeforeStep)
                else {
                    return .unbounded(reason: .invalidProjectionTransition)
                }
                targetSampled = targetSampled || sampled
            }
            if targetSampled {
                return boundedProjection()
            }
            // Future MTP decisions are intentionally not invoked from this
            // pure projection. A projected terminal step may therefore be a
            // plain fallback that chains; charging one successor is safe.
            // When live MTP suppresses it, false rejection is bounded by one
            // decode batch at the slot-release boundary.
            guard
                chargeTerminalChainedStepIfNeeded(
                    sampledIDs: sampledIDs,
                    allowsChainedSuccessor: true)
            else {
                return .unbounded(reason: .chainedStepUnprojectable)
            }
            removeTerminatedRows()
        }

        return .unbounded(reason: .targetNotSampled)
    }

    private static func projectionAdd(_ lhs: Int, _ rhs: Int) -> Int? {
        let (value, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? nil : value
    }

    private static func projectionMultiply(_ lhs: Int, _ rhs: Int) -> Int? {
        let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        return overflow ? nil : value
    }
}
